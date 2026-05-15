import torch
import numpy as np
from torch.utils.data import DataLoader
from torchvision.models import inception_v3, Inception_V3_Weights
import torch.nn.functional as F

# Evaluation libraries
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.kid import KernelInceptionDistance
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from prdc import compute_prdc
import ot  # POT library for Wasserstein distance
from tqdm.auto import tqdm

# --- 1. Import from your existing script ---
# This ensures we use the exact same architecture and transforms
from diff5 import (
    HighCapacityUNet, 
    sample, 
    build_real_sample, 
    ImageDataset, 
    transform, 
    IMAGE_SIZE, 
    DEVICE,
)

# --- Configuration ---
MODEL_PATH = "diff_models/diff_v5.pth" # CHANGE THIS to your actual .pth file name
NUM_EVAL_SAMPLES = 3500       # How many images to compare (lower = faster, 10k+ = accurate)
BATCH_SIZE = 64

print(f"Using device: {DEVICE}")

# --- 2. Load the trained model ---
#model = HighCapacityUNet(in_channels=4, out_channels=4).to(DEVICE)
model = HighCapacityUNet().to(DEVICE)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
clean_state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}
model.load_state_dict(clean_state_dict)
model.eval()

# --- 3. Setup Metrics and Feature Extractors ---
fid = FrechetInceptionDistance(feature=2048).to(DEVICE)
inception = InceptionScore().to(DEVICE)
# subset_size=50 is standard for small evaluations
kid = KernelInceptionDistance(subset_size=50).to(DEVICE)
# LPIPS uses a VGG network to mimic human visual perception
lpips = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(DEVICE)

# We need a raw InceptionV3 model to extract features for MMD, Wasserstein, Precision & Recall
inception_extractor = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1).to(DEVICE)
inception_extractor.fc = torch.nn.Identity() # Remove classification head to get raw 2048-d features
inception_extractor.eval()

# --- 4. Prepare Real Data (Contaminated or not, we just need samples) ---
print("Loading real data...")
train_samples, _, _ = build_real_sample(SAMPLES_PER_CLASS=5000)
real_dataset = ImageDataset(train_samples, transform=transform)
real_loader = DataLoader(real_dataset, batch_size=BATCH_SIZE, shuffle=True)

# Arrays to hold extracted raw features
real_features_list = []
fake_features_list = []

print("Extracting features from REAL images...")
with torch.no_grad():
    for i, batch in enumerate(tqdm(real_loader)):
        if i * BATCH_SIZE >= NUM_EVAL_SAMPLES:
            break

        # Depending on your utils, batch might be (images, labels) or just images
        real_images = batch[0] if isinstance(batch, (list, tuple)) else batch
        real_images = real_images.to(DEVICE)

        # Update TorchMetrics (expects uint8 [0, 255])
        real_images_uint8 = ((real_images + 1) / 2 * 255).byte()
        fid.update(real_images_uint8, real=True)
        kid.update(real_images_uint8, real=True)

        # Extract raw features for MMD, Wasserstein, PRDC
        # Inception expects 3 channels, at least 299x299 (it automatically resizes if needed via F.interpolate, but let's be safe)
        resized_real = F.interpolate((real_images + 1) / 2, size=(299, 299), mode='bilinear', align_corners=False)
        real_features_list.append(inception_extractor(resized_real).cpu().numpy())

print("Generating FAKE images and extracting features...")
lpips_scores = []

with torch.no_grad():
    for _ in tqdm(range(0, NUM_EVAL_SAMPLES, BATCH_SIZE)):

        # 1. Generate images (and move them to the GPU)
        fake_images = sample(model, n_samples=BATCH_SIZE).to(DEVICE)

        # 2. Calculate LPIPS Diversity (requires [-1, 1] range)
        lpips_input = (fake_images * 2.0) - 1.0
        half = lpips_input.shape[0] // 2
        if half > 0:
            score = lpips(lpips_input[:half], lpips_input[half:half*2])
            lpips_scores.append(score.mean().item())

        # 3. Calculate TorchMetrics (requires uint8 [0, 255] range)
        fake_images_uint8 = (fake_images * 255).byte()
        fid.update(fake_images_uint8, real=False)
        inception.update(fake_images_uint8)
        kid.update(fake_images_uint8, real=False)

        # 4. Extract Inception features for MMD and SWD
        resized_fake = F.interpolate(fake_images, size=(299, 299), mode='bilinear', align_corners=False)
        fake_features_list.append(inception_extractor(resized_fake).cpu().numpy())

# --- 5. Format Features ---
real_features = np.concatenate(real_features_list, axis=0)[:NUM_EVAL_SAMPLES]
fake_features = np.concatenate(fake_features_list, axis=0)[:NUM_EVAL_SAMPLES]


# --- 6. Calculate Custom Metrics (MMD & Wasserstein) ---
def compute_mmd(x, y, alpha=1.0):
    """Computes Maximum Mean Discrepancy with an RBF kernel."""
    xx, yy, zz = torch.tensor(x).matmul(torch.tensor(x).T), torch.tensor(y).matmul(torch.tensor(y).T), torch.tensor(x).matmul(torch.tensor(y).T)
    rx = (xx.diag().unsqueeze(0).expand_as(xx))
    ry = (yy.diag().unsqueeze(0).expand_as(yy))

    K = torch.exp(- alpha * (rx.T + rx - 2*xx))
    L = torch.exp(- alpha * (ry.T + ry - 2*yy))
    P = torch.exp(- alpha * (rx.T + ry - 2*zz))
    return (K.mean() + L.mean() - 2*P.mean()).item()

print("\nCalculating MMD...")
mmd_score = compute_mmd(real_features, fake_features)

print("Calculating Sliced Wasserstein Distance...")
# We use Sliced Wasserstein because exact Wasserstein on 2048 dimensions is computationally prohibitive
wasserstein_dist = ot.sliced_wasserstein_distance(real_features, fake_features)

print("Calculating Precision and Recall...")
# prdc requires features to be numpy arrays
nearest_neighbors = 5
metrics = compute_prdc(real_features=real_features, fake_features=fake_features, nearest_k=nearest_neighbors)

print("Computing FID, KID and Inception Score...")
fid_score = fid.compute().item()
is_mean, is_std = inception.compute()
kid_mean, kid_std = kid.compute()

print("Calculating Final LPIPS Average...")
# We already calculated this inside the loop, now we just average it!
final_lpips = sum(lpips_scores) / len(lpips_scores) if lpips_scores else 0.0

# --- 7. Final Results ---
print("\n" + "="*40)
print("             EVALUATION METRICS             ")
print("="*40)
print(f"Generated vs Real Samples Evaluated: {NUM_EVAL_SAMPLES}")
print(f"Fréchet Inception Distance (FID):    {fid_score:.4f}")
print(f"Kernel Inception Distance (KID):     {kid_mean.item():.4f} ± {kid_std.item():.4f}")
print(f"Inception Score (IS):                {is_mean.item():.4f} ± {is_std.item():.4f}")
print(f"Maximum Mean Discrepancy (MMD):      {mmd_score:.6f}")
print(f"Sliced Wasserstein Distance:         {wasserstein_dist:.4f}")
print(f"Precision (Quality/Fidelity):        {metrics['precision']:.4f}")
print(f"Recall (Diversity/Coverage):         {metrics['recall']:.4f}")
print(f"LPIPS Diversity Score:               {final_lpips:.4f}")
print("="*40)