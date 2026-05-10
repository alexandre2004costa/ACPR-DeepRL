"""
Training script with CAM face-alignment regularization.

Mirrors the CNN.ipynb setup but adds the CAM regularizer.
Designed to run locally or on Colab (set LOAD_FROM_DRIVE = True).

Usage:
  python train_cam_reg.py
  python train_cam_reg.py --run-name cam_reg_v1 --lambda-max 0.5 --epochs 30
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import regnet_y_800mf, RegNet_Y_800MF_Weights

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "utils.py").exists()),
    SCRIPT_DIR.parent,
)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

import numpy as np
from sklearn.metrics import (roc_auc_score, precision_score,
                             recall_score, f1_score, confusion_matrix)

from utils import collect_image_paths, DeepFakeDataset      # existing project utils
from cam_regularizer import CAMFaceLoss, warmup_lambda, FaceMaskDataset


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run-name",     default="cam_reg_v1")
    p.add_argument("--epochs",       type=int,   default=30)
    p.add_argument("--batch-size",   type=int,   default=128)
    p.add_argument("--lr-head",      type=float, default=1e-3)
    p.add_argument("--lr-backbone",  type=float, default=9e-4)
    p.add_argument("--lambda-max",   type=float, default=0.5,
                   help="Peak CAM regularization weight.")
    p.add_argument("--lambda-start", type=int,   default=5,
                   help="Epoch at which λ warm-up begins.")
    p.add_argument("--lambda-end",   type=int,   default=15,
                   help="Epoch at which λ reaches lambda-max.")
    p.add_argument("--image-size",   type=int,   default=128)
    p.add_argument("--dropout",      type=float, default=0.3)
    p.add_argument("--drive-path",   default="/content/drive/MyDrive/ACPR/",
                   help="Google Drive root (only used when --colab is set).")
    p.add_argument("--colab",        action="store_true",
                   help="Load data from Google Drive instead of local data/.")
    p.add_argument("--workers",      type=int,   default=4)
    p.add_argument("--seed",         type=int,   default=42)
    return p.parse_args()


# ── data sources (facezoom versions) ─────────────────────────────────────────
def get_data_root(args) -> Path:
    if args.colab:
        from google.colab import drive          # type: ignore
        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
        return Path(args.drive_path) / "data"
    return PROJECT_ROOT / "data"


def build_loaders(args, data_root: Path):
    """
    Splits each source independently (70/15/15 train/val/test) so the test
    set is always balanced across Real, SD15, Inpaint and Insight.
    Always trains on the ORIGINAL folders (full images with background).
    Per-image face masks are loaded from precomputed .face_bboxes.json files
    (produced by precompute_face_masks.py). Falls back to a fixed center
    ellipse for any image whose bbox was not found.

    Returns
    -------
    train_loader, val_loader, test_loaders_per_source, counts
        test_loaders_per_source : dict {source_name: DataLoader}
        counts                  : dict with n_train, n_val, n_test
    """
    import random as _rng
    _rng.seed(args.seed)

    # Always use the original (full-background) folders for training
    sources = {
        "Real":    (data_root / "wiki",        0),
        "SD15":    (data_root / "text2img",    1),
        "Inpaint": (data_root / "inpainting",  1),
        "Insight": (data_root / "insight",     1),
    }
    for _, (folder, _label) in sources.items():
        if not folder.exists():
            raise FileNotFoundError(f"Source folder not found: {folder}")

    S = args.image_size
    train_tf = transforms.Compose([
        transforms.Resize(S + 8),
        transforms.RandomCrop(S),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(S),
        transforms.CenterCrop(S),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_samples, val_samples, test_samples_per_src = [], [], {}

    for src_name, (folder, label) in sources.items():
        samples = collect_image_paths(str(folder), label=label)
        _rng.shuffle(samples)

        n       = len(samples)
        n_test  = max(1, int(n * 0.15))
        n_val   = max(1, int(n * 0.15))

        test_samples_per_src[src_name] = samples[:n_test]
        val_samples  += samples[n_test: n_test + n_val]
        train_samples += samples[n_test + n_val:]

    _rng.shuffle(train_samples)
    _rng.shuffle(val_samples)

    def make_loader(samples, tf, shuffle, drop_last=False, with_masks=False):
        base_ds = DeepFakeDataset(samples, transform=tf)
        if with_masks:
            # Load precomputed bbox JSONs from each source folder
            bbox_files = [folder / ".face_bboxes.json"
                          for folder, _ in sources.values()]
            missing = [str(f) for f in bbox_files if not f.exists()]
            if missing:
                print(f"  [warn] No face bbox JSON found for:\n"
                      f"    {chr(10).join(missing)}\n"
                      f"  Run: python classifier/precompute_face_masks.py\n"
                      f"  Falling back to fixed center-ellipse masks.")
            image_paths = [path for path, _ in samples]
            ds = FaceMaskDataset(base_ds, image_paths, bbox_files,
                                 mask_size=(args.image_size, args.image_size))
        else:
            ds = base_ds
        return DataLoader(
            ds, batch_size=args.batch_size, shuffle=shuffle,
            drop_last=drop_last, num_workers=args.workers,
            pin_memory=torch.cuda.is_available(),
        )

    train_loader = make_loader(train_samples, train_tf, shuffle=True,
                               drop_last=True, with_masks=True)
    val_loader   = make_loader(val_samples,   eval_tf,  shuffle=False)

    test_loaders = {
        name: make_loader(smp, eval_tf, shuffle=False)
        for name, smp in test_samples_per_src.items()
    }
    # Combined test loader (all sources together)
    all_test = sum(test_samples_per_src.values(), [])
    test_loaders["Overall"] = make_loader(all_test, eval_tf, shuffle=False)

    counts = dict(n_train=len(train_samples), n_val=len(val_samples),
                  n_test=len(all_test))
    return train_loader, val_loader, test_loaders, counts


# ── model ─────────────────────────────────────────────────────────────────────
def build_model(dropout: float, device: torch.device) -> nn.Module:
    model = regnet_y_800mf(weights=RegNet_Y_800MF_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = (
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
        if dropout > 0 else nn.Linear(in_features, 1)
    )
    return model.to(device)


# ── evaluation ────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Fast loss+accuracy check used during training (val loop)."""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device).float().unsqueeze(1)
        logits = model(imgs)
        total_loss += criterion(logits, labels).item() * imgs.size(0)
        preds   = (logits.sigmoid() >= 0.5).long()
        correct += (preds == labels.long()).sum().item()
        n       += imgs.size(0)
    model.train()
    return {"loss": total_loss / n, "acc": correct / n}


@torch.no_grad()
def evaluate_full(model: nn.Module, loader: DataLoader,
                  device: torch.device) -> dict:
    """Full metrics: accuracy, AUC, precision, recall, F1, confusion matrix."""
    model.eval()
    all_probs, all_preds, all_labels = [], [], []
    for imgs, labels in loader:
        imgs = imgs.to(device)
        probs = model(imgs).sigmoid().squeeze(1).cpu()
        preds = (probs >= 0.5).long()
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.long().tolist())
    model.train()

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)

    acc  = float((y_true == y_pred).mean())
    auc  = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    f1   = f1_score(y_true, y_pred, zero_division=0)
    cm   = confusion_matrix(y_true, y_pred).tolist()
    return dict(acc=acc, auc=auc, precision=prec, recall=rec, f1=f1, confusion=cm)


def print_test_results(test_loaders: dict, model: nn.Module, device: torch.device):
    """Run evaluate_full on every test loader and print a formatted table."""
    col = max(len(k) for k in test_loaders) + 2
    print(f"\n{'─'*70}")
    print("TEST RESULTS")
    print(f"{'─'*70}")
    print(f"  {'Source':<{col}}  {'Acc':>6}  {'AUC':>6}  "
          f"{'Prec':>6}  {'Rec':>6}  {'F1':>6}")
    print(f"  {'─'*col}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}  {'─'*6}")

    results = {}
    for name, loader in test_loaders.items():
        m = evaluate_full(model, loader, device)
        results[name] = m
        sep = "  ←" if name == "Overall" else ""
        print(f"  {name:<{col}}  {m['acc']*100:>5.1f}%  {m['auc']:>6.4f}  "
              f"{m['precision']:>6.4f}  {m['recall']:>6.4f}  {m['f1']:>6.4f}{sep}")

    # Confusion matrix for the overall test set
    cm = results.get("Overall", {}).get("confusion")
    if cm:
        print(f"\n  Confusion matrix (Overall):")
        print(f"                 Pred Real   Pred Fake")
        print(f"    True Real :   {cm[0][0]:>7}     {cm[0][1]:>7}")
        print(f"    True Fake :   {cm[1][0]:>7}     {cm[1][1]:>7}")
    print(f"{'─'*70}")
    return results


# ── training loop ─────────────────────────────────────────────────────────────
def train(args):
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    data_root = get_data_root(args)
    print(f"Data   : {data_root}")
    train_loader, val_loader, test_loaders, counts = build_loaders(args, data_root)
    print(f"Samples: train={counts['n_train']}  val={counts['n_val']}  test={counts['n_test']}")

    model     = build_model(args.dropout, device)
    criterion = nn.BCEWithLogitsLoss()
    cam_loss  = CAMFaceLoss(model, image_size=args.image_size, lambda_reg=0.0)

    optimizer = torch.optim.Adam([
        {"params": model.trunk_output.parameters(), "lr": args.lr_backbone},
        {"params": model.stem.parameters(),          "lr": args.lr_backbone},
        {"params": model.fc.parameters(),            "lr": args.lr_head},
    ], weight_decay=1e-4)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=3, factor=0.5)

    out_dir  = PROJECT_ROOT / "results" / "cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{args.run_name}.pth"

    best_val_loss = float("inf")
    patience_count = 0
    EARLY_STOP = 5

    history = {"train_loss": [], "val_loss": [], "val_acc": [],
               "bce_loss": [], "cam_loss": [], "lambda": []}

    print(f"\n{'Epoch':>5}  {'λ':>5}  {'BCE':>7}  {'CAM':>7}  "
          f"{'Train':>7}  {'Val':>7}  {'Acc':>6}")
    print("─" * 55)

    for epoch in range(args.epochs):
        model.train()
        lam = warmup_lambda(epoch, args.lambda_start, args.lambda_end, args.lambda_max)
        cam_loss.set_lambda(lam)

        ep_bce, ep_cam, ep_total, n_batches = 0.0, 0.0, 0.0, 0

        for imgs, labels, masks in train_loader:
            imgs   = imgs.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            logits   = model(imgs)
            loss_bce = criterion(logits, labels)
            loss_cam = cam_loss(face_masks=masks)
            loss     = loss_bce + loss_cam

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            ep_bce   += loss_bce.item()
            ep_cam   += loss_cam.item()
            ep_total += loss.item()
            n_batches += 1

        ep_bce   /= n_batches
        ep_cam   /= n_batches
        ep_total /= n_batches

        val_m = evaluate(model, val_loader, device)
        scheduler.step(val_m["loss"])

        history["train_loss"].append(ep_total)
        history["bce_loss"].append(ep_bce)
        history["cam_loss"].append(ep_cam)
        history["val_loss"].append(val_m["loss"])
        history["val_acc"].append(val_m["acc"])
        history["lambda"].append(lam)

        print(f"{epoch+1:>5}  {lam:>5.3f}  {ep_bce:>7.4f}  {ep_cam:>7.4f}  "
              f"{ep_total:>7.4f}  {val_m['loss']:>7.4f}  {val_m['acc']*100:>5.1f}%")

        # Save best
        if val_m["loss"] < best_val_loss:
            best_val_loss  = val_m["loss"]
            patience_count = 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"         ↳ saved {ckpt_path.name}")
        else:
            patience_count += 1
            if patience_count >= EARLY_STOP:
                print(f"\nEarly stop at epoch {epoch+1}.")
                break

    # ── Load best checkpoint and run test evaluation ──────────────────────────
    print(f"\nLoading best checkpoint: {ckpt_path.name}")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False))
    test_results = print_test_results(test_loaders, model, device)

    # ── Save history + test results ───────────────────────────────────────────
    import json
    history["test"] = test_results
    hist_path = out_dir / f"{args.run_name}_history.json"
    hist_path.write_text(json.dumps(history, indent=2))
    print(f"\nHistory → {hist_path}")
    print(f"Checkpoint → {ckpt_path}")


if __name__ == "__main__":
    train(parse_args())
