"""
Pre-compute face bounding boxes for all training images.

Runs YuNet (same model as prepare_face_zoom_dataset.py) on every image in
each source folder and saves relative bounding boxes to a JSON file at
  data/<source>/.face_bboxes.json

Relative coords (x1/W, y1/H, x2/W, y2/H) are resolution-independent, so
the same file works regardless of how the image is later resized.

Run once before training:
  python classifier/precompute_face_masks.py
  python classifier/precompute_face_masks.py --sources wiki text2img   # specific sources
  python classifier/precompute_face_masks.py --overwrite               # redo existing
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **kw): return it   # type: ignore

# ── paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "utils.py").exists()),
    SCRIPT_DIR.parent,
)
DEFAULT_MODEL = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
DATA_DIR      = PROJECT_ROOT / "data"
IMG_EXTS      = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_SOURCES = ["wiki", "text2img", "inpainting", "insight"]
BBOX_FILENAME   = ".face_bboxes.json"


# ── YuNet ─────────────────────────────────────────────────────────────────────
def build_detector(model_path: Path) -> cv2.FaceDetectorYN:
    if not model_path.exists():
        sys.exit(
            f"YuNet model not found at {model_path}.\n"
            "Run prepare_face_zoom_dataset.py once to download it automatically."
        )
    return cv2.FaceDetectorYN.create(str(model_path), "", (320, 320), 0.75, 0.30, 5000)


def detect_relative_bbox(
    detector: cv2.FaceDetectorYN, img_path: Path
) -> list[float] | None:
    """
    Returns [x1_rel, y1_rel, x2_rel, y2_rel] normalised to [0,1],
    or None when no face is detected.
    """
    try:
        img = np.array(Image.open(img_path).convert("RGB"))
    except Exception:
        return None

    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    if faces is None or len(faces) == 0:
        return None

    # Best face = highest area × confidence
    best = faces[int(np.argmax(faces[:, 2] * faces[:, 3] * faces[:, -1]))]
    x, y, fw, fh = (float(v) for v in best[:4])
    return [
        max(0.0, x / w),
        max(0.0, y / h),
        min(1.0, (x + fw) / w),
        min(1.0, (y + fh) / h),
    ]


# ── per-folder processing ─────────────────────────────────────────────────────
def process_folder(
    folder: Path,
    detector: cv2.FaceDetectorYN,
    overwrite: bool,
) -> dict:
    bbox_file = folder / BBOX_FILENAME

    existing: dict = {}
    if bbox_file.exists() and not overwrite:
        existing = json.loads(bbox_file.read_text())
        print(f"  {folder.name}: {len(existing)} entries already cached.")

    images = [f for f in folder.rglob("*") if f.suffix.lower() in IMG_EXTS]
    pending = [p for p in images if str(p) not in existing]

    if not pending:
        print(f"  {folder.name}: all {len(images)} images cached, skipping.")
        return existing

    print(f"  {folder.name}: processing {len(pending)} / {len(images)} images…")
    results = dict(existing)
    found = 0

    for img_path in tqdm(pending, desc=f"  {folder.name}", unit="img", leave=False):
        bbox = detect_relative_bbox(detector, img_path)
        results[str(img_path)] = bbox
        if bbox is not None:
            found += 1

    det_rate = found / len(pending) * 100 if pending else 0
    print(f"  {folder.name}: done  det_rate={det_rate:.1f}%  "
          f"({found}/{len(pending)} faces found)")

    bbox_file.write_text(json.dumps(results))
    print(f"  Saved → {bbox_file}")
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Pre-compute YuNet face bboxes for all training images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--sources", nargs="+", default=DEFAULT_SOURCES,
                   help=f"Source folder names inside data/. Default: {DEFAULT_SOURCES}")
    p.add_argument("--model",   type=Path, default=DEFAULT_MODEL,
                   help="Path to YuNet ONNX model.")
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute even if .face_bboxes.json already exists.")
    return p.parse_args()


def main():
    args    = parse_args()
    detector = build_detector(args.model)
    print(f"YuNet model: {args.model.name}\n")

    total_imgs, total_found = 0, 0
    for src in args.sources:
        folder = DATA_DIR / src
        if not folder.exists():
            print(f"  [skip] {folder} not found.")
            continue
        r = process_folder(folder, detector, overwrite=args.overwrite)
        found = sum(1 for v in r.values() if v is not None)
        total_imgs  += len(r)
        total_found += found

    print(f"\nDone. Total: {total_found}/{total_imgs} faces detected "
          f"({total_found/total_imgs*100:.1f}%).")


if __name__ == "__main__":
    main()
