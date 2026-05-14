"""
Batch Grad-CAM Face Alignment Score — compare ViT checkpoints.

Computes the fraction of Grad-CAM energy that falls inside the detected face
for a sample of images from each data source. 
Higher score = model looks at the face structure. 
Lower score = model exploits edge/background shortcuts.

Usage:
  # Compare specific checkpoints
  python vit_localization_score.py --checkpoints best_vt.pth best_vt_early.pth

  # 50 images per source
  python vit_localization_score.py --n 50

  # Save CSV
  python vit_localization_score.py --n 100 --csv results/vit_localization.csv
"""

from __future__ import annotations

import argparse
import random
import sys
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import vit_b_16

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# ── path setup ────────────────────────────────────────────────────────────────
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = next(
    (p for p in (SCRIPT_DIR, *SCRIPT_DIR.parents) if (p / "utils.py").exists()),
    SCRIPT_DIR.parent,
)
sys.path.insert(0, str(SCRIPT_DIR))

# Import your face detector and dataset discovery tools
from face_localization import build_yunet
from cnn_ui import discover_sources, CLASSES, DATA_DIR

# ── ViT Specific Setup ────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ViT Validation Transform (Crucial for correct ViT input)
imagenet_mean = [0.485, 0.456, 0.406]
imagenet_std  = [0.229, 0.224, 0.225]
VIT_TRANSFORM = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=imagenet_mean, std=imagenet_std)
])

# ViT Token Reshaper for Grad-CAM
def reshape_transform(tensor, height=14, width=14):
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def load_vit_model(weights_path: Path) -> nn.Module:
    """Initializes ViT-B/16, modifies head to 2 classes, and loads weights."""
    model = vit_b_16()
    num_ftrs = model.heads.head.in_features
    model.heads.head = nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

# ── helpers ───────────────────────────────────────────────────────────────────
def sample_images(folder: Path, n: int, seed: int = 42) -> list[Path]:
    random.seed(seed)
    exts = {".jpg", ".jpeg", ".png"}
    all_imgs = [p for p in folder.rglob("*") if p.suffix.lower() in exts]
    return random.sample(all_imgs, min(n, len(all_imgs)))

def calculate_localization_score(cam_grayscale: np.ndarray, face_box: list[int]) -> float:
    """Calculates what percentage of the heatmap energy is inside the face bounding box."""
    x, y, w, h = face_box
    
    # Ensure box is within image bounds
    img_h, img_w = cam_grayscale.shape
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(img_w, x + w), min(img_h, y + h)
    
    total_energy = np.sum(cam_grayscale)
    if total_energy == 0:
        return 0.0
        
    face_energy = np.sum(cam_grayscale[y1:y2, x1:x2])
    return float(face_energy / total_energy)

# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="ViT Face Localization Score")
    parser.add_argument("--checkpoints", nargs="+", type=Path, default=[Path("best_vt.pth")],
                        help="Paths to ViT checkpoint files")
    parser.add_argument("--n", type=int, default=30, help="Images per source")
    parser.add_argument("--csv", type=Path, help="Export results to CSV")
    args = parser.parse_args()

    # 1. Initialize Face Detector
    print("Loading YuNet face detector...")
    face_detector = build_yunet()
    
    # 2. Find Data Sources
    sources = discover_sources(DATA_DIR)
        
    # Remove facezoom from the dictionary without editing the function!
    sources = {k: v for k, v in sources.items() if "facezoom" not in k.lower()}    

    rows = []
    col_w = max((len(p.name) for p in args.checkpoints), default=20)
    header = f"  {'Checkpoint':<{col_w}}  {'Source':<14}  {'N':>4}  {'Face Det':>8}  {'Mean':>6}  {'Median':>7}  {'Std':>5}"

    # 3. Evaluate Each Checkpoint
    for ckpt_path in args.checkpoints:
        print(f"\nEvaluating ViT checkpoint: {ckpt_path.name}")
        if not ckpt_path.exists():
            print(f"  [!] Not found: {ckpt_path}")
            continue

        model = load_vit_model(ckpt_path)
        target_layers = [model.encoder.layers[-1].ln_1]
        cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_transform)

        print(header)
        print("─" * len(header))

        for src_name, src_data in sources.items():
            # Safely unpack whatever format discover_sources returns
            folders_to_process = []
            
            if isinstance(src_data, dict):
                folders_to_process = [(k, Path(v)) for k, v in src_data.items()]
            elif isinstance(src_data, (tuple, list)):
                for i, item in enumerate(src_data):
                    # ONLY process if the item is a path (ignore integer labels!)
                    if isinstance(item, (Path, str)):
                        label = CLASSES[i] if 'CLASSES' in globals() and i < len(CLASSES) else f"Class_{i}"
                        folders_to_process.append((label, Path(item)))
            
            for label_str, folder in folders_to_process:
                imgs = sample_images(folder, args.n)
                if not imgs:
                    continue

                scores = []
                faces_detected = 0

                for img_path in imgs:
                    # Load image for ViT
                    pil_img = Image.open(img_path).convert("RGB")
                    input_tensor = VIT_TRANSFORM(pil_img).unsqueeze(0).to(device)
                    
                    # Also need a standard CV2 image for YuNet to find the face
                    # We must resize/crop exactly like the ViT so coordinates match!
                    cv_img = np.array(pil_img)
                    # Resize short edge to 256, then center crop 224x224
                    h, w = cv_img.shape[:2]
                    scale = 256.0 / min(h, w)
                    cv_img = cv2.resize(cv_img, (int(w * scale), int(h * scale)))
                    h, w = cv_img.shape[:2]
                    y1, x1 = (h - 224) // 2, (w - 224) // 2
                    cv_img = cv_img[y1:y1+224, x1:x1+224]
                    
                    # Detect Face
                    face_detector.setInputSize((224, 224))
                    _, faces = face_detector.detect(cv_img)
                    
                    if faces is not None and len(faces) > 0:
                        faces_detected += 1
                        # Get biggest face box: [x, y, w, h]
                        box = list(map(int, faces[0][:4]))
                        
                        # Generate GradCAM Heatmap
                        with torch.no_grad():
                            preds = model(input_tensor)
                            pred_class = int(torch.argmax(preds, dim=1).item())
                        
                        targets = [ClassifierOutputTarget(pred_class)]
                        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]
                        
                        # Calculate Localization Score
                        score = calculate_localization_score(grayscale_cam, box)
                        scores.append(score)

                if scores:
                    m = {
                        "n": len(imgs),
                        "det_rate": faces_detected / len(imgs),
                        "mean": np.mean(scores),
                        "median": np.median(scores),
                        "std": np.std(scores)
                    }
                else:
                    m = {"n": len(imgs), "det_rate": 0.0, "mean": float('nan'), "median": float('nan'), "std": float('nan')}

                rows.append({"checkpoint": ckpt_path.name, "source": src_name, "label": label_str, **m})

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
    for ckpt_path in args.checkpoints:
        ckpt_rows = [r for r in rows if r["checkpoint"] == ckpt_path.name]
        if ckpt_rows:
            avg = np.mean([r["mean"] for r in ckpt_rows if not np.isnan(r["mean"])])
            ckpt_means[ckpt_path.name] = avg
            print(f"  {ckpt_path.name:<{col_w}}  {avg:.3f}")

    if ckpt_means:
        best = max(ckpt_means, key=ckpt_means.get)
        print(f"\n  Best ViT face localization: {best}  ({ckpt_means[best]:.3f})")

    # CSV export
    if args.csv and rows:
        with open(args.csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"\\nSaved results to {args.csv}")

if __name__ == "__main__":
    main()