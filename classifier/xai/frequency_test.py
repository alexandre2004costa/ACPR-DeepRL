"""
Frequency-Domain Robustness Test — does the model rely on high-freq artifacts?

Applies Gaussian blur at increasing σ to each image and measures how the
model's confidence in the *true class* changes.

Hypothesis: deepfake generators leave HIGH-FREQUENCY signatures (per-pixel
noise patterns, sub-block edges, JPEG-like residuals). Real semantic features
(eye shape, skin shading, hair structure) live at LOWER frequencies.

Interpretation:
  conf collapses with mild blur (σ ≤ 2)     → relies on HF artifacts (shortcut)
  conf holds with strong blur (σ ≥ 4)       → uses semantic / low-freq features

The summary reports mean confidence drop at the largest tested σ.

Usage:
  python frequency_test.py                                              # all checkpoints
  python frequency_test.py -c best_cnn_24th.pth best_cam_reg_5th.pth
  python frequency_test.py --sigmas 0 0.5 1 2 4 8 --n 100
  python frequency_test.py --csv results/frequency.csv
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image

# ── path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from cnn_ui import (
    load_model, predict, INFER_TRANSFORM, IMG_EXTS, CNN_DIR, DATA_DIR,
    discover_sources, CLASSES, IMAGE_SIZE,
)
# from vt_ui import (
#     load_model, predict, INFER_TRANSFORM, IMG_EXTS, VT_DIR, DATA_DIR,
#     discover_sources, CLASSES, IMAGE_SIZE,
# )

# ── blur application ─────────────────────────────────────────────────────────
def _odd_kernel(sigma: float) -> int:
    """Kernel size for a given σ — odd, at least 3, ~6σ wide."""
    k = max(3, int(round(sigma * 6)) | 1)   # |1 forces odd
    return k


def apply_blur(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply Gaussian blur to a (1, C, H, W) normalized tensor. σ=0 → unchanged."""
    if sigma <= 0:
        return tensor
    k = _odd_kernel(sigma)
    return TF.gaussian_blur(tensor, kernel_size=[k, k], sigma=[sigma, sigma])


# ── helpers ──────────────────────────────────────────────────────────────────
def sample_images(folder: Path, n: int, seed: int) -> list[Path]:
    imgs = [f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS]
    if not imgs:
        return []
    return random.Random(seed).sample(imgs, min(n, len(imgs)))


def evaluate_source(
    model:      nn.Module,
    device:     torch.device,
    images:     list[Path],
    true_label: int,
    sigmas:     list[float],
) -> dict[float, dict]:
    buckets = {s: {"confs": [], "correct": []} for s in sigmas}

    for img_path in images:
        try:
            pil    = Image.open(img_path).convert("RGB")
            tensor = INFER_TRANSFORM(pil).unsqueeze(0)
        except Exception:
            continue

        for sigma in sigmas:
            t = apply_blur(tensor, sigma)
            pred, _, prob = predict(model, t, device)
            conf = prob if true_label == 1 else (1.0 - prob)
            buckets[sigma]["confs"].append(conf)
            buckets[sigma]["correct"].append(int(pred == true_label))

    out = {}
    for s, d in buckets.items():
        if d["confs"]:
            out[s] = {
                "acc":  float(np.mean(d["correct"])),
                "conf": float(np.mean(d["confs"])),
                "n":    len(d["confs"]),
            }
        else:
            out[s] = {"acc": float("nan"), "conf": float("nan"), "n": 0}
    return out


# ── printing ─────────────────────────────────────────────────────────────────
def print_table(rows: list[dict], sigmas: list[float], col_w: int) -> None:
    sigma_hdr = "  ".join(f"σ={s:<4.1f}" for s in sigmas)
    max_s     = sigmas[-1]
    header = (f"  {'Checkpoint':<{col_w}}  {'Source':<14}  {'N':>4}  "
              f"{sigma_hdr}  {'Δ@σ='+f'{max_s:g}':>9}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in rows:
        confs = "  ".join(
            f"{r['confs'].get(s, float('nan')):>5.3f}"
            if not np.isnan(r['confs'].get(s, float('nan')))
            else f"{'nan':>5}"
            for s in sigmas
        )
        drop = r["confs"].get(max_s, float("nan")) - r["confs"].get(sigmas[0], float("nan"))
        drop_s = f"{drop:>+9.3f}" if not np.isnan(drop) else f"{'nan':>9}"
        print(f"  {r['checkpoint']:<{col_w}}  {r['source']:<14}  "
              f"{r['n']:>4}  {confs}  {drop_s}")


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Frequency-domain (Gaussian blur) robustness test.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--checkpoints", "-c", nargs="+", type=Path, default=None,
                   help="Checkpoint names (in results/cnn/models/) or full paths. "
                        "Default: all .pth in results/cnn/models/.")
    p.add_argument("--sources", "-s", nargs="+", default=None,
                   help="Source folder names to evaluate. Default: all non-facezoom.")
    p.add_argument("--sigmas", nargs="+", type=float, default=[0, 1, 2, 4, 8],
                   help="Blur σ values (in pixels). Default: 0 1 2 4 8.")
    p.add_argument("--n", type=int, default=100,
                   help="Images per (checkpoint × source). Default: 100.")
    p.add_argument("--seed", type=int, default=42,
                   help="Sampling seed. Default: 42.")
    p.add_argument("--csv", type=Path, default=None,
                   help="Save flat results to this CSV file.")
    p.add_argument("--device", default=None,
                   help="'cuda' or 'cpu'. Auto-detected if omitted.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    sigmas = sorted(set(args.sigmas))
    if 0 not in sigmas:
        sigmas = [0.0] + sigmas

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device     : {device}")
    print(f"Image size : {IMAGE_SIZE}")

    # Resolve checkpoints
    if args.checkpoints:
        ckpt_paths = [p if p.exists() else CNN_DIR / p for p in args.checkpoints]
    else:
        ckpt_paths = sorted(CNN_DIR.glob("*.pth")) + sorted(CNN_DIR.glob("*.pt"))
    # if args.checkpoints:
    #     ckpt_paths = [p if p.exists() else VT_DIR / p for p in args.checkpoints]
    # else:
    #     ckpt_paths = sorted(VT_DIR.glob("*.pth")) + sorted(VT_DIR.glob("*.pt"))
    ckpt_paths = [p for p in ckpt_paths if p.exists()]
    if not ckpt_paths:
        sys.exit("No checkpoints found.")

    # Resolve sources
    all_sources = {
        k: v for k, v in discover_sources(DATA_DIR).items()
        if "facezoom" not in k.lower()
    }
    if args.sources:
        sources = {k: all_sources[k] for k in args.sources if k in all_sources}
    else:
        sources = all_sources
    if not sources:
        sys.exit(f"No data sources in {DATA_DIR}.")

    print(f"Checkpoints : {[p.name for p in ckpt_paths]}")
    print(f"Sources     : {list(sources.keys())}")
    print(f"Images/pair : {args.n}  |  seed={args.seed}")
    print(f"σ values    : {sigmas}\n")

    # Pre-sample once so every model sees identical images
    source_images = {
        name: sample_images(folder, args.n, args.seed)
        for name, (folder, _) in sources.items()
    }

    col_w = max(len(p.name) for p in ckpt_paths)
    rows: list[dict] = []

    for ckpt_path in ckpt_paths:
        print(f"Loading {ckpt_path.name}…", flush=True)
        try:
            model = load_model(ckpt_path, device)
        except Exception as exc:
            print(f"  ✗ Failed: {exc}")
            continue
        model.eval()

        ckpt_rows = []
        for src_name, imgs in source_images.items():
            _, auto_label = sources[src_name]
            if auto_label is None:
                auto_label = 0
            per_sigma = evaluate_source(model, device, imgs, auto_label, sigmas)
            row = dict(
                checkpoint = ckpt_path.name,
                source     = src_name,
                label      = CLASSES[auto_label],
                n          = per_sigma[sigmas[0]]["n"],
                confs      = {s: per_sigma[s]["conf"] for s in sigmas},
                accs       = {s: per_sigma[s]["acc"]  for s in sigmas},
            )
            rows.append(row)
            ckpt_rows.append(row)

        print_table(ckpt_rows, sigmas, col_w)
        print()

    # ── Summary: mean confidence drop at max σ ───────────────────────────────
    max_s = sigmas[-1]
    print("─" * 70)
    print(f"Summary — mean confidence drop at σ={max_s:g}:")
    print("         (closer to 0 = more robust to blur = less reliant on HF artifacts)")
    ckpt_drops: dict[str, list[float]] = {}
    for r in rows:
        drop = r["confs"].get(max_s, float("nan")) - r["confs"].get(sigmas[0], float("nan"))
        if not np.isnan(drop):
            ckpt_drops.setdefault(r["checkpoint"], []).append(drop)

    ckpt_mean = {n: float(np.mean(ds)) for n, ds in ckpt_drops.items()}
    for name, drop in sorted(ckpt_mean.items(), key=lambda x: x[1]):
        bar = "█" * max(0, int(abs(drop) * 30))
        print(f"  {name:<{col_w}}  {drop:>+7.3f}  {bar}")

    if ckpt_mean:
        most_robust = min(ckpt_mean, key=lambda k: abs(ckpt_mean[k]))
        print(f"\n  Most robust to blur: {most_robust}  "
              f"(Δ = {ckpt_mean[most_robust]:+.3f})")

    # ── CSV export ────────────────────────────────────────────────────────────
    if args.csv and rows:
        import csv
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = (["checkpoint", "source", "label", "n"] +
                  [f"conf_sigma_{s:g}" for s in sigmas] +
                  [f"acc_sigma_{s:g}"  for s in sigmas] +
                  [f"conf_drop_sigma_{max_s:g}"])
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                flat = {
                    "checkpoint": r["checkpoint"], "source": r["source"],
                    "label": r["label"], "n": r["n"],
                }
                for s in sigmas:
                    flat[f"conf_sigma_{s:g}"] = round(r["confs"][s], 4)
                    flat[f"acc_sigma_{s:g}"]  = round(r["accs"][s],  4)
                drop = r["confs"].get(max_s, float("nan")) - r["confs"].get(sigmas[0], float("nan"))
                flat[f"conf_drop_sigma_{max_s:g}"] = round(drop, 4) if not np.isnan(drop) else ""
                w.writerow(flat)
        print(f"\nSaved → {args.csv}")


if __name__ == "__main__":
    main()
