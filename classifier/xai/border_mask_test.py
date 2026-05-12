"""
Border-Mask Robustness Test — compare CNN checkpoints.

Zeroes out the outer N% of pixels on all 4 sides (after normalization, so
0.0 = ImageNet mean, i.e. neutral grey). A model that exploits edge/crop
artifacts will lose confidence sharply as the border is removed. A model
that uses face features stays accurate regardless.

Usage:
  python border_mask_test.py                                        # all checkpoints
  python border_mask_test.py -c best_cnn_24th.pth cam_reg_v1.pth
  python border_mask_test.py --masks 0 5 10 15 20 --n 100
  python border_mask_test.py --csv results/border_mask.csv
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
    load_model, predict, INFER_TRANSFORM, IMG_EXTS, CNN_DIR, DATA_DIR,
    discover_sources, CLASSES,
)


# ── border masking ────────────────────────────────────────────────────────────
def apply_border_mask(tensor: torch.Tensor, pct: float) -> torch.Tensor:
    """
    Zero out the outer `pct`% of pixels on each of the 4 sides.
    tensor : (1, C, H, W) normalized — 0.0 equals the ImageNet mean (neutral).
    """
    if pct == 0:
        return tensor
    t = tensor.clone()
    _, _, H, W = t.shape
    bh = max(1, int(H * pct / 100))
    bw = max(1, int(W * pct / 100))
    t[:, :, :bh,  :]  = 0.0   # top
    t[:, :, -bh:, :]  = 0.0   # bottom
    t[:, :, :,  :bw]  = 0.0   # left
    t[:, :, :, -bw:]  = 0.0   # right
    return t


# ── helpers ───────────────────────────────────────────────────────────────────
def sample_images(folder: Path, n: int, seed: int) -> list[Path]:
    imgs = [f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS]
    if not imgs:
        return []
    return random.Random(seed).sample(imgs, min(n, len(imgs)))


def evaluate_source(
    model:       nn.Module,
    device:      torch.device,
    images:      list[Path],
    true_label:  int,          # 0=Real, 1=Fake
    mask_pcts:   list[int],
) -> dict[int, dict]:
    """
    For each mask percentage compute accuracy and mean confidence toward the
    true class.  confidence = P(fake) for fake images, P(real) for real images.
    """
    buckets: dict[int, dict] = {p: {"confs": [], "correct": []} for p in mask_pcts}

    for img_path in images:
        try:
            pil    = Image.open(img_path).convert("RGB")
            tensor = INFER_TRANSFORM(pil).unsqueeze(0)
        except Exception:
            continue

        for pct in mask_pcts:
            t = apply_border_mask(tensor, pct)
            # predict() handles both legacy 1-output (sigmoid) and 2-class
            # softmax heads, returning P(fake) as the third value.
            pred, _, prob = predict(model, t, device)
            conf = prob if true_label == 1 else (1.0 - prob)
            buckets[pct]["confs"].append(conf)
            buckets[pct]["correct"].append(int(pred == true_label))

    out: dict[int, dict] = {}
    for pct, d in buckets.items():
        if d["confs"]:
            out[pct] = {
                "acc":  float(np.mean(d["correct"])),
                "conf": float(np.mean(d["confs"])),
                "n":    len(d["confs"]),
            }
        else:
            out[pct] = {"acc": float("nan"), "conf": float("nan"), "n": 0}
    return out


# ── printing ──────────────────────────────────────────────────────────────────
def print_table(rows: list[dict], mask_pcts: list[int], col_w: int) -> None:
    pct_hdr  = "  ".join(f"{p:>4}%" for p in mask_pcts)
    max_drop = mask_pcts[-1]
    header = (f"  {'Checkpoint':<{col_w}}  {'Source':<14}  {'N':>4}  "
              f"{pct_hdr}  {'Δ@' + str(max_drop) + '%':>7}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in rows:
        confs = "  ".join(
            f"{r['confs'][p]:>5.3f}" if not np.isnan(r["confs"].get(p, float("nan")))
            else f"{'nan':>5}"
            for p in mask_pcts
        )
        drop = r["confs"].get(max_drop, float("nan")) - r["confs"].get(0, float("nan"))
        drop_s = f"{drop:>+7.3f}" if not np.isnan(drop) else f"{'nan':>7}"
        print(f"  {r['checkpoint']:<{col_w}}  {r['source']:<14}  "
              f"{r['n']:>4}  {confs}  {drop_s}")


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Border-mask robustness test for CNN checkpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--checkpoints", "-c", nargs="+", type=Path, default=None,
                   help="Checkpoint names (in results/cnn/models/) or full paths. "
                        "Default: all .pth in results/cnn/models/.")
    p.add_argument("--sources", "-s", nargs="+", default=None,
                   help="Source folder names to evaluate. Default: all discovered.")
    p.add_argument("--masks", nargs="+", type=int, default=[0, 5, 10, 20],
                   help="Border mask percentages to test. Default: 0 5 10 20.")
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
    mask_pcts = sorted(set(args.masks))
    if 0 not in mask_pcts:
        mask_pcts = [0] + mask_pcts

    device = torch.device(
        args.device if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device : {device}")

    # Resolve checkpoints
    if args.checkpoints:
        ckpt_paths = [p if p.exists() else CNN_DIR / p for p in args.checkpoints]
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
    print(f"Images/pair : {args.n}  |  seed={args.seed}")
    print(f"Mask pcts   : {mask_pcts}\n")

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
                auto_label = 0   # treat unknown as Real for confidence direction
            label_str = CLASSES[auto_label]

            per_pct = evaluate_source(model, device, imgs, auto_label, mask_pcts)
            n       = per_pct[0]["n"]

            row = dict(
                checkpoint=ckpt_path.name,
                source=src_name,
                label=label_str,
                n=n,
                confs={pct: per_pct[pct]["conf"] for pct in mask_pcts},
                accs= {pct: per_pct[pct]["acc"]  for pct in mask_pcts},
            )
            rows.append(row)
            ckpt_rows.append(row)

        print_table(ckpt_rows, mask_pcts, col_w)
        print()

    # ── Summary: mean confidence drop across all sources ──────────────────────
    max_pct = mask_pcts[-1]
    print("─" * 70)
    print(f"Summary — mean confidence drop at {max_pct}% border mask:")
    ckpt_drops: dict[str, list[float]] = {}
    for r in rows:
        drop = r["confs"].get(max_pct, float("nan")) - r["confs"].get(0, float("nan"))
        if not np.isnan(drop):
            ckpt_drops.setdefault(r["checkpoint"], []).append(drop)

    ckpt_mean_drops = {
        name: float(np.mean(drops)) for name, drops in ckpt_drops.items()
    }
    for name, drop in sorted(ckpt_mean_drops.items(), key=lambda x: x[1]):
        bar = "█" * max(0, int(abs(drop) * 30))
        print(f"  {name:<{col_w}}  {drop:>+7.3f}  {bar}")

    if ckpt_mean_drops:
        most_robust = min(ckpt_mean_drops, key=lambda k: abs(ckpt_mean_drops[k]))
        print(f"\n  Most robust to border masking: {most_robust}  "
              f"(Δ = {ckpt_mean_drops[most_robust]:+.3f})")

    # ── CSV export ────────────────────────────────────────────────────────────
    if args.csv and rows:
        import csv
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = (["checkpoint", "source", "label", "n"] +
                  [f"conf_{p}pct" for p in mask_pcts] +
                  [f"acc_{p}pct"  for p in mask_pcts] +
                  [f"conf_drop_{max_pct}pct"])
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                flat = {
                    "checkpoint": r["checkpoint"],
                    "source":     r["source"],
                    "label":      r["label"],
                    "n":          r["n"],
                }
                for p in mask_pcts:
                    flat[f"conf_{p}pct"] = round(r["confs"][p], 4)
                    flat[f"acc_{p}pct"]  = round(r["accs"][p],  4)
                drop = r["confs"].get(max_pct, float("nan")) - r["confs"].get(0, float("nan"))
                flat[f"conf_drop_{max_pct}pct"] = round(drop, 4) if not np.isnan(drop) else ""
                w.writerow(flat)
        print(f"\nSaved → {args.csv}")


if __name__ == "__main__":
    main()
