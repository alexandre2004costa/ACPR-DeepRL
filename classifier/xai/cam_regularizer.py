"""
Differentiable CAM Face Alignment Regularizer.

When training on face-cropped images (wiki_facezoom, text2img_facezoom, …),
the face fills the whole image. A single fixed center-ellipse mask is enough:
no per-image YuNet detection needed during training.

    L_total = L_BCE  +  λ * L_cam
    L_cam   = 1 − mean_batch( Σ cam_inside_ellipse / Σ cam )

CAM is computed as  ReLU(W_fc ⊙ F)  — fc weights times trunk feature maps —
fully differentiable, no second backward pass.

Recommended λ warm-up:
    epochs 0–4   → λ = 0      (let BCE stabilise)
    epochs 5–14  → λ = 0→0.5  (linear ramp)
    epochs 15+   → λ = 0.5
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Fixed center-ellipse mask ─────────────────────────────────────────────────
def center_ellipse_mask(
    height: int = 128,
    width:  int = 128,
    y_coverage: float = 0.85,
    x_coverage: float = 0.75,
) -> torch.Tensor:
    """
    Binary ellipse mask centred on the image, covering `x/y_coverage`
    fraction of each axis. For face-cropped images the face roughly fills
    this region; the uncovered border is where edge artifacts live.

    Returns a (H, W) float tensor with values in {0, 1}.
    """
    mask = np.zeros((height, width), dtype=np.float32)
    cx, cy = width // 2, height // 2
    rx = int(width  * x_coverage / 2)
    ry = int(height * y_coverage / 2)
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, cv2.FILLED)
    return torch.from_numpy(mask)


# ── λ warm-up schedule ────────────────────────────────────────────────────────
def warmup_lambda(
    epoch:        int,
    start_epoch:  int   = 5,
    end_epoch:    int   = 15,
    lambda_max:   float = 0.5,
) -> float:
    """
    Linear warm-up: 0 until `start_epoch`, ramp to `lambda_max` by
    `end_epoch`, constant afterwards.
    """
    if epoch < start_epoch:
        return 0.0
    if epoch >= end_epoch:
        return lambda_max
    t = (epoch - start_epoch) / (end_epoch - start_epoch)
    return round(lambda_max * t, 4)


# ── Loss module ───────────────────────────────────────────────────────────────
class CAMFaceLoss(nn.Module):
    """
    Drop-in regularization loss for RegNet (or any GAP + Linear classifier).

    Usage
    -----
    cam_loss = CAMFaceLoss(model, image_size=128, lambda_reg=0.0)

    for epoch in range(epochs):
        cam_loss.set_lambda(warmup_lambda(epoch))
        for imgs, labels in loader:            # ← loader unchanged
            imgs, labels = imgs.to(dev), labels.to(dev)
            logits = model(imgs)
            loss   = criterion(logits, labels) + cam_loss(batch_size=imgs.size(0))
            loss.backward()
            ...
    """

    def __init__(
        self,
        model:       nn.Module,
        image_size:  int   = 128,
        lambda_reg:  float = 0.5,
        y_coverage:  float = 0.85,
        x_coverage:  float = 0.75,
    ):
        super().__init__()
        self.lambda_reg = lambda_reg
        self._model     = model
        self._features: Optional[torch.Tensor] = None

        # Fixed mask — registered as a buffer so it moves with .to(device)
        mask = center_ellipse_mask(image_size, image_size, y_coverage, x_coverage)
        self.register_buffer("_mask", mask)   # (H, W)

        model.trunk_output.register_forward_hook(self._capture)

    # ── internals ─────────────────────────────────────────────────────────────
    def _capture(self, _m, _i, output: torch.Tensor):
        self._features = output               # (B, C, H_cam, W_cam), grad-connected

    def _fc_weight(self) -> torch.Tensor:
        """Direction-in-feature-space that increases the fake-class score.

        Single-output BCE head: return the lone weight row (shape (1, C)).
        Two-class softmax head: return w_fake - w_real, which is the gradient
        of (logit_fake - logit_real) and therefore the direction the softmax
        decision boundary actually cares about.
        """
        fc = self._model.fc
        linear = next((m for m in fc if isinstance(m, nn.Linear)), fc) \
            if isinstance(fc, nn.Sequential) else fc
        w = linear.weight
        if w.shape[0] == 1:
            return w                          # (1, C)  legacy
        return w[1:2] - w[0:1]                # (1, C)  fake direction for 2-class

    # ── public API ────────────────────────────────────────────────────────────
    def set_lambda(self, lam: float):
        self.lambda_reg = lam

    def forward(self, face_masks: torch.Tensor | None = None,
                batch_size: int | None = None,
                labels:     torch.Tensor | None = None) -> torch.Tensor:
        """
        Call after model(imgs) in the training loop.

        Parameters
        ----------
        face_masks : (B, H, W) per-image binary masks in [0, 1], on any device.
            When provided, each image uses its own detected face region.
            When None, the fixed center-ellipse is broadcast over the batch
            (pass batch_size in that case).
        batch_size : required only when face_masks is None.
        labels     : (B,) or (B, 1) tensor of labels (0=real, 1=fake). When
            provided, the penalty is only applied to fake images — there is
            no meaningful "real-evidence" CAM to localise, so penalising
            reals just biases the model toward predicting fake.

        Returns
        -------
        Scalar regularization loss (exactly 0.0 when lambda_reg == 0).
        """
        if self._features is None or self.lambda_reg == 0.0:
            return torch.tensor(0.0, device=self._mask.device)

        feats = self._features                # (B, C, H_cam, W_cam)
        B, C, H_cam, W_cam = feats.shape
        dev = feats.device

        # Differentiable CAM
        fc_w = self._fc_weight().view(1, C, 1, 1)
        cam  = F.relu((fc_w * feats).sum(dim=1))           # (B, H_cam, W_cam)

        cam_flat = cam.view(B, -1)
        cam_norm = cam_flat / (cam_flat.sum(1, keepdim=True) + 1e-8)
        cam_norm = cam_norm.view(B, H_cam, W_cam)

        if face_masks is not None:
            # Per-image masks: (B, H_img, W_img) → downsample to CAM resolution
            mask_cam = F.interpolate(
                face_masks.to(dev).unsqueeze(1).float(),
                size=(H_cam, W_cam),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1).clamp(0.0, 1.0)                  # (B, H_cam, W_cam)
        else:
            # Fixed center-ellipse broadcast over batch
            mask_cam = F.interpolate(
                self._mask.to(dev).unsqueeze(0).unsqueeze(0),
                size=(H_cam, W_cam),
                mode="bilinear",
                align_corners=False,
            ).squeeze().clamp(0.0, 1.0)
            mask_cam = mask_cam.unsqueeze(0).expand(B, -1, -1)

        face_score = (cam_norm * mask_cam).sum(dim=(1, 2))  # (B,)
        per_image  = 1.0 - face_score                       # (B,)

        if labels is not None:
            fake_mask = (labels.view(-1).to(dev).float() > 0.5).float()
            n_fake    = fake_mask.sum()
            loss      = (per_image * fake_mask).sum() / (n_fake + 1e-8)
        else:
            loss = per_image.mean()

        return self.lambda_reg * loss


# ── Dataset wrapper with per-image face masks ─────────────────────────────────
class FaceMaskDataset(torch.utils.data.Dataset):
    """
    Wraps a dataset that returns (image_tensor, label) and appends a face mask.

    Masks come from .face_bboxes.json files produced by precompute_face_masks.py.
    Each entry is either:
      [x1_rel, y1_rel, x2_rel, y2_rel]  — relative coords in [0, 1]
      null                               — no face found; uses centre ellipse

    Parameters
    ----------
    base_dataset : dataset returning (image_tensor, label)
    image_paths  : list[str | Path] parallel to base_dataset (absolute paths)
    bbox_files   : list of .face_bboxes.json paths to load
    mask_size    : (H, W) spatial size of the returned mask tensor
    """

    def __init__(
        self,
        base_dataset: torch.utils.data.Dataset,
        image_paths: list,
        bbox_files: list,
        mask_size: tuple[int, int] = (128, 128),
    ):
        self.base      = base_dataset
        self.paths     = [str(p) for p in image_paths]
        self.mask_size = mask_size

        self.bboxes: dict[str, list[float] | None] = {}
        for bf in bbox_files:
            bf = Path(bf)
            if bf.exists():
                self.bboxes.update(json.loads(bf.read_text()))

        self._fallback = self._make_mask(0.2, 0.1, 0.8, 0.9)

    def _make_mask(self, x1r: float, y1r: float,
                   x2r: float, y2r: float) -> torch.Tensor:
        H, W = self.mask_size
        mask = np.zeros((H, W), dtype=np.float32)
        cx = int((x1r + x2r) / 2 * W)
        cy = int((y1r + y2r) / 2 * H)
        rx = max(1, int((x2r - x1r) / 2 * W))
        ry = max(1, int((y2r - y1r) / 2 * H))
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, cv2.FILLED)
        return torch.from_numpy(mask)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        img, label = self.base[idx]
        bbox = self.bboxes.get(self.paths[idx])
        mask = self._make_mask(*bbox) if bbox is not None else self._fallback
        return img, label, mask
