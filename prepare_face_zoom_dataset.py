#!/usr/bin/env python
from __future__ import annotations

import argparse
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFile
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = PROJECT_ROOT / "data" / "text2img"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "text2img_facezoom"
DEFAULT_PREVIEW_DIR = PROJECT_ROOT / "results" / "face_zoom_preview"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "face_detection_yunet_2023mar.onnx"
DEFAULT_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class DetectorConfig:
    score_threshold: float
    nms_threshold: float
    top_k: int


@dataclass(frozen=True)
class ProcessResult:
    original_image: Image.Image
    output_image: Image.Image
    has_face: bool
    face_box: tuple[int, int, int, int] | None
    crop_box: tuple[int, int, int, int] | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect the strongest face in each image, crop to that face box by "
            "default, and save the zoomed result into a new folder."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help=f"Folder to scan recursively. Default: {DEFAULT_INPUT_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder where processed images are written. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path for the YuNet ONNX model. Default: {DEFAULT_MODEL_PATH}",
    )
    parser.add_argument(
        "--crop-mode",
        choices=("face-box", "expanded"),
        default="face-box",
        help=(
            "How to crop around the detected face. "
            "'face-box' uses the red rectangle exactly, while 'expanded' uses the old wider crop."
        ),
    )
    parser.add_argument(
        "--crop-scale",
        type=float,
        default=2.15,
        help="Only used with --crop-mode expanded. Larger values zoom out more.",
    )
    parser.add_argument(
        "--center-y-bias",
        type=float,
        default=-0.08,
        help="Only used with --crop-mode expanded. Negative values move the crop upward.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.80,
        help="Minimum face confidence used by YuNet.",
    )
    parser.add_argument(
        "--nms-threshold",
        type=float,
        default=0.30,
        help="Non-max suppression threshold used by YuNet.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5000,
        help="Maximum number of face proposals retained by YuNet before NMS.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit for quick tests.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite files that already exist in the output folder.",
    )
    parser.add_argument(
        "--skip-no-face",
        action="store_true",
        help="Skip images with no detected face instead of copying the original over.",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=DEFAULT_PREVIEW_DIR,
        help=(
            "Folder for debug preview images. "
            f"Default: {DEFAULT_PREVIEW_DIR}"
        ),
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=1,
        help=(
            "How many detected examples should generate a preview pair: "
            "annotated original + zoomed result."
        ),
    )
    return parser.parse_args()


def ensure_model(model_path: Path) -> None:
    if model_path.exists():
        return

    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading YuNet model to {model_path} ...")
    urllib.request.urlretrieve(DEFAULT_MODEL_URL, model_path)


def build_detector(model_path: Path, config: DetectorConfig) -> cv2.FaceDetectorYN:
    return cv2.FaceDetectorYN.create(
        str(model_path),
        "",
        (320, 320),
        config.score_threshold,
        config.nms_threshold,
        config.top_k,
    )


def iter_image_paths(input_dir: Path):
    paths = (
        path for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    yield from sorted(paths)


def pick_primary_face(faces: np.ndarray | None) -> np.ndarray | None:
    if faces is None or len(faces) == 0:
        return None

    weights = faces[:, 2] * faces[:, 3] * faces[:, -1]
    return faces[int(np.argmax(weights))]


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(value, upper))


def compute_expanded_crop_box(
    face: np.ndarray,
    image_size: tuple[int, int],
    crop_scale: float,
    center_y_bias: float,
) -> tuple[int, int, int, int]:
    image_w, image_h = image_size
    aspect_ratio = image_w / image_h

    x, y, face_w, face_h = [float(v) for v in face[:4]]
    crop_w = face_w * crop_scale
    crop_h = face_h * crop_scale

    if crop_w / crop_h < aspect_ratio:
        crop_w = crop_h * aspect_ratio
    else:
        crop_h = crop_w / aspect_ratio

    if crop_w >= image_w or crop_h >= image_h:
        return 0, 0, image_w, image_h

    center_x = x + face_w / 2.0
    center_y = y + face_h * (0.5 + center_y_bias)

    left = clamp(center_x - crop_w / 2.0, 0.0, image_w - crop_w)
    top = clamp(center_y - crop_h / 2.0, 0.0, image_h - crop_h)
    right = left + crop_w
    bottom = top + crop_h

    return (
        int(round(left)),
        int(round(top)),
        int(round(right)),
        int(round(bottom)),
    )


def detect_face(detector: cv2.FaceDetectorYN, image_bgr: np.ndarray) -> np.ndarray | None:
    height, width = image_bgr.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(image_bgr)
    return pick_primary_face(faces)


def as_box(face: np.ndarray) -> tuple[int, int, int, int]:
    x, y, w, h = [int(round(float(v))) for v in face[:4]]
    return x, y, x + w, y + h


def build_zoomed_image(
    image_path: Path,
    detector: cv2.FaceDetectorYN,
    crop_mode: str,
    crop_scale: float,
    center_y_bias: float,
) -> ProcessResult:
    with Image.open(image_path) as pil_image:
        pil_image = pil_image.convert("RGB")
        original_size = pil_image.size
        original_image = pil_image.copy()
        image_rgb = np.array(original_image)

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    face = detect_face(detector, image_bgr)
    if face is None:
        return ProcessResult(
            original_image=original_image,
            output_image=original_image.copy(),
            has_face=False,
            face_box=None,
            crop_box=None,
        )

    face_box = as_box(face)
    if crop_mode == "face-box":
        crop_box = face_box
    else:
        crop_box = compute_expanded_crop_box(face, original_size, crop_scale, center_y_bias)

    cropped = original_image.crop(crop_box)
    zoomed = cropped.resize(original_size, Image.Resampling.LANCZOS)
    return ProcessResult(
        original_image=original_image,
        output_image=zoomed,
        has_face=True,
        face_box=face_box,
        crop_box=crop_box,
    )


def build_annotated_preview(
    image: Image.Image,
    face_box: tuple[int, int, int, int] | None,
    crop_box: tuple[int, int, int, int] | None,
) -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(2, round(min(image.size) * 0.006))

    if crop_box is not None and crop_box != face_box:
        draw.rectangle(crop_box, outline=(0, 180, 255), width=line_width)
    if face_box is not None:
        draw.rectangle(face_box, outline=(255, 80, 80), width=line_width)

    return annotated


def save_preview_pair(
    process_result: ProcessResult,
    source_path: Path,
    preview_dir: Path,
    preview_index: int,
) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    stem = source_path.stem
    prefix = f"{preview_index:02d}_{stem}"

    annotated = build_annotated_preview(
        image=process_result.original_image,
        face_box=process_result.face_box,
        crop_box=process_result.crop_box,
    )
    save_image(annotated, preview_dir / f"{prefix}_original_detected.jpg")
    save_image(process_result.output_image, preview_dir / f"{prefix}_zoomed_result.jpg")


def save_image(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()

    if suffix in {".jpg", ".jpeg"}:
        image.save(output_path, quality=95, subsampling=0)
        return
    if suffix == ".png":
        image.save(output_path, compress_level=6)
        return
    if suffix == ".webp":
        image.save(output_path, quality=95, method=6)
        return

    image.save(output_path)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input folder does not exist: {input_dir}")

    ensure_model(args.model_path.resolve())
    detector = build_detector(
        args.model_path.resolve(),
        DetectorConfig(
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
            top_k=args.top_k,
        ),
    )

    image_paths = list(iter_image_paths(input_dir))
    if args.max_images is not None:
        image_paths = image_paths[: args.max_images]

    processed = 0
    detected = 0
    copied_without_face = 0
    skipped_existing = 0
    skipped_no_face = 0
    errors = 0
    preview_pairs_written = 0

    for image_path in tqdm(image_paths, desc="Face zoom", unit="img"):
        relative_path = image_path.relative_to(input_dir)
        output_path = output_dir / relative_path

        if output_path.exists() and not args.overwrite:
            skipped_existing += 1
            continue

        try:
            process_result = build_zoomed_image(
                image_path=image_path,
                detector=detector,
                crop_mode=args.crop_mode,
                crop_scale=args.crop_scale,
                center_y_bias=args.center_y_bias,
            )

            if process_result.has_face:
                save_image(process_result.output_image, output_path)
                detected += 1
                if preview_pairs_written < args.preview_count:
                    preview_pairs_written += 1
                    save_preview_pair(
                        process_result=process_result,
                        source_path=image_path,
                        preview_dir=args.preview_dir.resolve(),
                        preview_index=preview_pairs_written,
                    )
            elif args.skip_no_face:
                skipped_no_face += 1
                continue
            else:
                output_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(image_path, output_path)
                copied_without_face += 1

            processed += 1
        except Exception as exc:  # pragma: no cover - defensive path for messy datasets
            errors += 1
            print(f"Failed to process {image_path}: {exc}")

    print("\nFinished.")
    print(f"Input folder: {input_dir}")
    print(f"Output folder: {output_dir}")
    print(f"Images considered: {len(image_paths)}")
    print(f"Written: {processed}")
    print(f"Face-detected crops: {detected}")
    print(f"Copied without face: {copied_without_face}")
    print(f"Preview pairs written: {preview_pairs_written}")
    print(f"Skipped existing: {skipped_existing}")
    print(f"Skipped no-face: {skipped_no_face}")
    print(f"Errors: {errors}")


if __name__ == "__main__":
    main()
