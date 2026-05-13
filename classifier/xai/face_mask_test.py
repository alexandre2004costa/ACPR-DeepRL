"""
Face-vs-Background Mask Test — does the model use face content or backgrounds?

For each image we evaluate the model THREE times:
  1. baseline    — unmodified input
  2. face_off    — face region zeroed (replaced with ImageNet-mean grey)
  3. bg_off      — everything OUTSIDE the face zeroed

Interpretation:
  drop_face = conf(baseline) - conf(face_off)   → how much it needs the face
  drop_bg   = conf(baseline) - conf(bg_off)     → how much it needs the rest
  ratio = drop_face / (drop_face + drop_bg)
          0.0 → pure background-relying    (likely shortcut on generation marks)
          0.5 → uses both equally
          1.0 → pure face-relying          (what a face-focused detector should look like)

Requires .face_bboxes.json next to the source folders
(run xai/precompute_face_masks.py first).

Usage:
  python face_mask_test.py                                              # all checkpoints
  python face_mask_test.py -c best_cnn_24th.pth best_cam_reg_5th.pth
  python face_mask_test.py --n 100 --csv results/face_mask.csv
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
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

BBOX_FILENAME = ".face_bboxes.json"
FALLBACK_BBOX = (0.2, 0.1, 0.8, 0.9)   # used when YuNet didn't find a face


# ── mask construction & application ──────────────────────────────────────────
def _ellipse_mask(bbox: tuple[float, float, float, float], size: int) -> np.ndarray:
    """Return a (size, size) float32 mask in [0, 1] for the given relative bbox."""
    x1r, y1r, x2r, y2r = bbox
    mask = np.zeros((size, size), dtype=np.float32)
    cx = int((x1r + x2r) / 2 * size)
    cy = int((y1r + y2r) / 2 * size)
    rx = max(1, int((x2r - x1r) / 2 * size))
    ry = max(1, int((y2r - y1r) / 2 * size))
    cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, cv2.FILLED)
    return mask


def apply_region_mask(tensor: torch.Tensor, mask_np: np.ndarray, mode: str) -> torch.Tensor:
    """Zero out a region of the (1, C, H, W) normalized tensor.

    mode == 'face'  → zero pixels where mask > 0.5    (kill the face)
    mode == 'bg'    → zero pixels where mask < 0.5    (kill everything else)
    """
    if mode == "baseline":
        return tensor
    t = tensor.clone()
    m = torch.from_numpy(mask_np).to(t.dtype)
    if mode == "face":
        keep = (m < 0.5).float()                # 1 outside face, 0 inside
    elif mode == "bg":
        keep = (m >= 0.5).float()               # 1 inside face, 0 outside
    else:
        raise ValueError(f"Unknown mode: {mode}")
    t = t * keep.view(1, 1, *keep.shape)        # zeroed pixels = ImageNet mean
    return t


# ── bbox loading ─────────────────────────────────────────────────────────────
def load_bbox_index(folder: Path) -> dict[str, list[float] | None]:
    """Load .face_bboxes.json sitting next to the source folder."""
    bf = folder / BBOX_FILENAME
    if not bf.exists():
        return {}
    return json.loads(bf.read_text())


def lookup_bbox(index: dict, img_path: Path) -> tuple[float, float, float, float]:
    """Find the bbox for this image; fall back to centre-ellipse if missing."""
    # Try common path forms — precompute might have stored absolute or relative.
    for key in (str(img_path), str(img_path.resolve()), img_path.name):
        if key in index:
            bbox = index[key]
            if bbox is not None:
                return tuple(bbox)
            break
    return FALLBACK_BBOX


# ── evaluation ───────────────────────────────────────────────────────────────
def sample_images(folder: Path, n: int, seed: int) -> list[Path]:
    imgs = [f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS]
    if not imgs:
        return []
    return random.Random(seed).sample(imgs, min(n, len(imgs)))


def evaluate_source(
    model:      nn.Module,
    device:     torch.device,
    images:     list[Path],
    bbox_idx:   dict,
    true_label: int,
) -> dict[str, dict]:
    """Return per-mode {acc, conf, n} dictionaries."""
    modes   = ["baseline", "face", "bg"]
    buckets = {m: {"confs": [], "correct": []} for m in modes}

    for img_path in images:
        try:
            pil    = Image.open(img_path).convert("RGB")
            tensor = INFER_TRANSFORM(pil).unsqueeze(0)
        except Exception:
            continue

        bbox    = lookup_bbox(bbox_idx, img_path)
        mask_np = _ellipse_mask(bbox, IMAGE_SIZE)

        for mode in modes:
            t = apply_region_mask(tensor, mask_np, mode)
            pred, _, prob = predict(model, t, device)
            conf = prob if true_label == 1 else (1.0 - prob)
            buckets[mode]["confs"].append(conf)
            buckets[mode]["correct"].append(int(pred == true_label))

    out = {}
    for m, d in buckets.items():
        if d["confs"]:
            out[m] = {
                "acc":  float(np.mean(d["correct"])),
                "conf": float(np.mean(d["confs"])),
                "n":    len(d["confs"]),
            }
        else:
            out[m] = {"acc": float("nan"), "conf": float("nan"), "n": 0}
    return out


# ── printing ─────────────────────────────────────────────────────────────────
def print_table(rows: list[dict], col_w: int) -> None:
    header = (f"  {'Checkpoint':<{col_w}}  {'Source':<14}  {'N':>4}  "
              f"{'base':>6}  {'face_off':>8}  {'bg_off':>7}  "
              f"{'Δface':>7}  {'Δbg':>7}  {'ratio':>6}")
    print(header)
    print("  " + "─" * (len(header) - 2))

    for r in rows:
        b  = r["confs"]["baseline"]
        f  = r["confs"]["face"]
        g  = r["confs"]["bg"]
        df = b - f                              # drop when face is off
        dg = b - g                              # drop when bg is off
        denom = df + dg
        ratio = df / denom if abs(denom) > 1e-6 else float("nan")
        ratio_s = f"{ratio:>6.2f}" if not np.isnan(ratio) else f"{'nan':>6}"
        print(f"  {r['checkpoint']:<{col_w}}  {r['source']:<14}  {r['n']:>4}  "
              f"{b:>6.3f}  {f:>8.3f}  {g:>7.3f}  "
              f"{df:>+7.3f}  {dg:>+7.3f}  {ratio_s}")


# ── CLI ──────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Face-vs-Background mask test for CNN checkpoints.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--checkpoints", "-c", nargs="+", type=Path, default=None,
                   help="Checkpoint names (in results/cnn/models/) or full paths. "
                        "Default: all .pth in results/cnn/models/.")
    p.add_argument("--sources", "-s", nargs="+", default=None,
                   help="Source folder names to evaluate. Default: all non-facezoom.")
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

    # Resolve sources — facezoom folders make zero sense here (face fills frame)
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

    # Pre-load bbox indices for each source
    bbox_indices = {name: load_bbox_index(folder) for name, (folder, _) in sources.items()}
    missing = [name for name, idx in bbox_indices.items() if not idx]
    if missing:
        print(f"  [warn] No .face_bboxes.json for: {missing} (using fallback ellipse)")
        print(f"         Run: python classifier/xai/precompute_face_masks.py")

    print(f"Checkpoints : {[p.name for p in ckpt_paths]}")
    print(f"Sources     : {list(sources.keys())}")
    print(f"Images/pair : {args.n}  |  seed={args.seed}\n")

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
            per_mode = evaluate_source(model, device, imgs,
                                        bbox_indices[src_name], auto_label)
            row = dict(
                checkpoint = ckpt_path.name,
                source     = src_name,
                label      = CLASSES[auto_label],
                n          = per_mode["baseline"]["n"],
                confs      = {m: per_mode[m]["conf"] for m in per_mode},
                accs       = {m: per_mode[m]["acc"]  for m in per_mode},
            )
            rows.append(row)
            ckpt_rows.append(row)

        print_table(ckpt_rows, col_w)
        print()

    # ── Summary: mean face-reliance ratio per checkpoint ──────────────────────
    print("─" * 74)
    print("Summary — mean face-reliance ratio (1.0 = pure face, 0.0 = pure background):")
    ckpt_ratios: dict[str, list[float]] = {}
    for r in rows:
        b, f, g = r["confs"]["baseline"], r["confs"]["face"], r["confs"]["bg"]
        df, dg  = b - f, b - g
        denom   = df + dg
        if abs(denom) > 1e-6:
            ratio = df / denom
            if not np.isnan(ratio):
                ckpt_ratios.setdefault(r["checkpoint"], []).append(ratio)

    ckpt_mean = {n: float(np.mean(rs)) for n, rs in ckpt_ratios.items()}
    for name, ratio in sorted(ckpt_mean.items(), key=lambda x: -x[1]):
        bar = "█" * max(0, int(ratio * 30))
        print(f"  {name:<{col_w}}  {ratio:>6.3f}  {bar}")

    if ckpt_mean:
        most_face   = max(ckpt_mean, key=ckpt_mean.get)
        most_bg     = min(ckpt_mean, key=ckpt_mean.get)
        print(f"\n  Most face-focused : {most_face}   (ratio = {ckpt_mean[most_face]:.3f})")
        print(f"  Most bg-reliant   : {most_bg}   (ratio = {ckpt_mean[most_bg]:.3f})")

    # ── CSV export ────────────────────────────────────────────────────────────
    if args.csv and rows:
        import csv
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["checkpoint", "source", "label", "n",
                  "conf_baseline", "conf_face_off", "conf_bg_off",
                  "acc_baseline", "acc_face_off", "acc_bg_off",
                  "drop_face", "drop_bg", "face_reliance_ratio"]
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                b, fo, g = r["confs"]["baseline"], r["confs"]["face"], r["confs"]["bg"]
                df, dg   = b - fo, b - g
                denom    = df + dg
                ratio    = df / denom if abs(denom) > 1e-6 else float("nan")
                w.writerow({
                    "checkpoint": r["checkpoint"], "source": r["source"],
                    "label": r["label"], "n": r["n"],
                    "conf_baseline": round(b, 4),
                    "conf_face_off": round(fo, 4),
                    "conf_bg_off":   round(g, 4),
                    "acc_baseline":  round(r["accs"]["baseline"], 4),
                    "acc_face_off":  round(r["accs"]["face"],     4),
                    "acc_bg_off":    round(r["accs"]["bg"],       4),
                    "drop_face":     round(df, 4),
                    "drop_bg":       round(dg, 4),
                    "face_reliance_ratio": round(ratio, 4) if not np.isnan(ratio) else "",
                })
        print(f"\nSaved → {args.csv}")


if __name__ == "__main__":
    main()
