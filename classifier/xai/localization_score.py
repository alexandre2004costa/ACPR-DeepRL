"""
Batch Grad-CAM Face Alignment Score — compare CNN checkpoints.

Computes the fraction of Grad-CAM energy that falls inside the detected face
for a sample of images from each data source. Higher score = model looks at
the face. Lower score = model exploits edge/background shortcuts.

Usage:
  # Compare specific checkpoints
  python localization_score.py --checkpoints best_cnn_13th.pth best_cnn_24th.pth

  # All checkpoints in results/cnn/models/, 50 images per source
  python localization_score.py --n 50

  # Save CSV
  python localization_score.py --n 100 --csv results/localization.csv
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# ── path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "utils.py").exists()),
    SCRIPT_DIR.parent,
)
sys.path.insert(0, str(SCRIPT_DIR))

from cnn_ui import (
    load_model, predict, compute_gradcam,
    INFER_TRANSFORM, IMG_EXTS, CNN_DIR, DATA_DIR,
    discover_sources, CLASSES,
)
from face_localization import build_yunet, grad_cam_face_score


# ── helpers ───────────────────────────────────────────────────────────────────
def sample_images(folder: Path, n: int, seed: int = 0) -> list[Path]:
    all_imgs = [f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS]
    if not all_imgs:
        return []
    rng = random.Random(seed)
    return rng.sample(all_imgs, min(n, len(all_imgs)))


def evaluate_model_source(
    model: nn.Module,
    device: torch.device,
    detector,
    images: list[Path],
) -> dict:
    scores, detected = [], 0
    for img_path in images:
        try:
            pil    = Image.open(img_path).convert("RGB")
            tensor = INFER_TRANSFORM(pil).unsqueeze(0)
            pred, _, _ = predict(model, tensor, device)
            cam    = compute_gradcam(model, tensor, device, pred)
            result = grad_cam_face_score(cam, pil, detector)
            scores.append(result.score)
            if result.face_detected:
                detected += 1
        except Exception:
            continue

    if not scores:
        return {"mean": float("nan"), "std": float("nan"),
                "median": float("nan"), "det_rate": 0.0, "n": 0}
    arr = np.array(scores)
    return {
        "mean":     float(arr.mean()),
        "std":      float(arr.std()),
        "median":   float(np.median(arr)),
        "det_rate": detected / len(scores),
        "n":        len(scores),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Grad-CAM Face Alignment Score — batch model comparison.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--checkpoints", "-c", nargs="+", type=Path, default=None,
                   help="Checkpoint file names (in results/cnn/models/) or full paths. "
                        "Default: all .pth in results/cnn/models/.")
    p.add_argument("--sources", "-s", nargs="+", default=None,
                   help="Data source folder names to evaluate. Default: all discovered.")
    p.add_argument("--n", type=int, default=50,
                   help="Images to sample per (checkpoint × source) pair. Default: 50.")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed for reproducible sampling. Default: 42.")
    p.add_argument("--csv", type=Path, default=None,
                   help="Save results to this CSV file.")
    p.add_argument("--device", default=None,
                   help="'cuda' or 'cpu'. Auto-detected if omitted.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    # Resolve checkpoints
    if args.checkpoints:
        ckpt_paths = [
            p if p.exists() else CNN_DIR / p for p in args.checkpoints
        ]
    else:
        ckpt_paths = sorted(CNN_DIR.glob("*.pth")) + sorted(CNN_DIR.glob("*.pt"))
    ckpt_paths = [p for p in ckpt_paths if p.exists()]

    if not ckpt_paths:
        sys.exit("No checkpoints found.")

    # Resolve sources — always exclude facezoom folders
    all_sources = {
        k: v for k, v in discover_sources(DATA_DIR).items()
        if "facezoom" not in k.lower()
    }
    if args.sources:
        sources = {k: all_sources[k] for k in args.sources if k in all_sources}
    else:
        sources = all_sources

    if not sources:
        sys.exit(f"No data sources found in {DATA_DIR}.")

    print(f"Checkpoints : {[p.name for p in ckpt_paths]}")
    print(f"Sources     : {list(sources.keys())}")
    print(f"Images/pair : {args.n}  |  seed={args.seed}\n")

    # Pre-sample image lists (same images across all models for fair comparison)
    source_images = {
        name: sample_images(folder, args.n, args.seed)
        for name, (folder, _) in sources.items()
    }

    detector = build_yunet()

    rows = []
    col_w = max(len(p.name) for p in ckpt_paths)

    header = (f"{'Checkpoint':<{col_w}}  {'Source':<14}  "
              f"{'N':>4}  {'Det%':>5}  {'Mean':>6}  {'Median':>7}  {'Std':>5}")
    print(header)
    print("─" * len(header))

    for ckpt_path in ckpt_paths:
        print(f"Loading {ckpt_path.name}…", flush=True)
        try:
            model = load_model(ckpt_path, device)
        except Exception as exc:
            print(f"  ✗ Failed to load: {exc}")
            continue

        for src_name, imgs in source_images.items():
            _, auto_label = sources[src_name]
            label_str = CLASSES[auto_label] if auto_label is not None else "?"
            m = evaluate_model_source(model, device, detector, imgs)

            row = dict(checkpoint=ckpt_path.name, source=src_name,
                       label=label_str, **m)
            rows.append(row)

            print(
                f"  {ckpt_path.name:<{col_w}}  {src_name:<14}  "
                f"{m['n']:>4}  {m['det_rate']*100:>4.0f}%  "
                f"{m['mean']:>6.3f}  {m['median']:>7.3f}  {m['std']:>5.3f}"
            )

        print()

    # Per-checkpoint summary (mean across all sources)
    print("─" * len(header))
    print("Summary (mean GCFAS across all sources):")
    ckpt_means = {}
    for ckpt_path in ckpt_paths:
        ckpt_rows = [r for r in rows if r["checkpoint"] == ckpt_path.name]
        if ckpt_rows:
            avg = np.mean([r["mean"] for r in ckpt_rows if not np.isnan(r["mean"])])
            ckpt_means[ckpt_path.name] = avg
            print(f"  {ckpt_path.name:<{col_w}}  {avg:.3f}")

    if ckpt_means:
        best = max(ckpt_means, key=ckpt_means.get)
        print(f"\n  Best face localization: {best}  ({ckpt_means[best]:.3f})")

    # CSV export
    if args.csv and rows:
        import csv
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["checkpoint", "source", "label", "n", "det_rate", "mean", "median", "std"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved → {args.csv}")


if __name__ == "__main__":
    main()
