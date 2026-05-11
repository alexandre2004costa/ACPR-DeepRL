"""
Grad-CAM Face Alignment Score (GCFAS).

Measures what fraction of a Grad-CAM heatmap's energy falls inside the
detected face region. A model that looks at the face → score near 1.
A model exploiting background/edge artifacts → score near 0.

  score = Σ(cam * face_mask) / Σ(cam)

Face detection uses YuNet (same model as prepare_face_zoom_dataset.py).
Falls back to a centred ellipse when no face is found.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# ── YuNet setup ───────────────────────────────────────────────────────────────
_SCRIPT_DIR   = Path(__file__).resolve().parent
_PROJECT_ROOT = next(
    (p for p in (_SCRIPT_DIR, *_SCRIPT_DIR.parents) if (p / "utils.py").exists()),
    _SCRIPT_DIR.parent,
)
DEFAULT_MODEL_PATH = _PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"


def build_yunet(model_path: Path = DEFAULT_MODEL_PATH,
                score_threshold: float = 0.75) -> cv2.FaceDetectorYN:
    if not model_path.exists():
        raise FileNotFoundError(
            f"YuNet model not found at {model_path}. "
            "Run prepare_face_zoom_dataset.py once to download it."
        )
    return cv2.FaceDetectorYN.create(
        str(model_path), "", (320, 320), score_threshold, 0.30, 5000
    )


def detect_face_yunet(
    detector: cv2.FaceDetectorYN, image_rgb: np.ndarray
) -> tuple[int, int, int, int] | None:
    """Return (x1, y1, x2, y2) of the highest-confidence face, or None."""
    h, w = image_rgb.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if faces is None or len(faces) == 0:
        return None
    # Pick face with highest area × confidence score
    best = faces[int(np.argmax(faces[:, 2] * faces[:, 3] * faces[:, -1]))]
    x, y, fw, fh = (int(round(float(v))) for v in best[:4])
    return x, y, x + fw, y + fh


def _ellipse_mask(h: int, w: int, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.float32)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    rx, ry = (x2 - x1) // 2, (y2 - y1) // 2
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
    return mask


def _fallback_ellipse(h: int, w: int) -> np.ndarray:
    """Centre ellipse covering ~40% of the image — used when no face is found."""
    return _ellipse_mask(h, w, int(w * 0.2), int(h * 0.1), int(w * 0.8), int(h * 0.9))


# ── Core metric ───────────────────────────────────────────────────────────────
@dataclass
class FaceAlignmentResult:
    score: float           # [0, 1] — fraction of cam energy inside face
    face_detected: bool
    face_bbox: tuple[int, int, int, int] | None   # (x1,y1,x2,y2) in image coords
    face_mask: np.ndarray  # binary (H, W) at image resolution


def grad_cam_face_score(
    cam: np.ndarray,
    image_pil: Image.Image,
    detector: cv2.FaceDetectorYN,
) -> FaceAlignmentResult:
    """
    Args:
        cam:       Grad-CAM heatmap, shape (H_cam, W_cam), values in [0, 1].
        image_pil: Original PIL image (any resolution — detection runs here).
        detector:  Pre-built YuNet detector (reuse across calls for performance).

    Returns:
        FaceAlignmentResult with .score, .face_detected, .face_bbox, .face_mask.
    """
    img_np = np.array(image_pil.convert("RGB"))
    h, w   = img_np.shape[:2]

    bbox = detect_face_yunet(detector, img_np)
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        mask = _ellipse_mask(h, w, x1, y1, x2, y2)
        detected = True
    else:
        mask     = _fallback_ellipse(h, w)
        detected = False
        bbox     = None

    # Resize cam to image resolution for overlap computation
    cam_full = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)
    ) / 255.0

    total = cam_full.sum()
    score = float((cam_full * mask).sum() / (total + 1e-8))

    return FaceAlignmentResult(
        score=score,
        face_detected=detected,
        face_bbox=bbox,
        face_mask=mask,
    )
