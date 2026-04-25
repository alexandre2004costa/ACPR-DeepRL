#!/usr/bin/env python
# coding: utf-8

# In[23]:

import torch
import os
import sys
import random
import numpy as np
from pathlib import Path

running_amd = False
if running_amd:
    os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0" # para placas amd

    import torch
    # Turn off MIOpen completely for convolutions
    torch.backends.cudnn.enabled = False 

    # Keep these just in case any other layer tries to benchmark
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


# In[24]:


def find_project_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "utils.py").exists():
            return candidate
    raise FileNotFoundError(f"Could not locate project root from: {start}")


try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd()

PROJECT_ROOT = find_project_root(SCRIPT_DIR)
if SCRIPT_DIR == PROJECT_ROOT:
    SCRIPT_DIR = PROJECT_ROOT / "generative"

sys.path.append(str(PROJECT_ROOT))
import utils as utils_module
from utils import *
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.nn.utils import spectral_norm


def get_env_int(name, default=None):
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default
    return int(raw_value)


def get_env_float(name, default=None):
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default
    return float(raw_value)

# --- Config ---
torch.backends.cudnn.benchmark = True  # Enable for faster training

IMAGE_SIZE = 64  # Smaller = faster
BATCH_SIZE = get_env_int("GAN_BATCH_SIZE", 64)
LATENT_DIM = 100
# Defaults below mirror the facezoom_finaltest200style comparison run.
EPOCHS = get_env_int("GAN_EPOCHS", 50)
SAVE_EVERY = get_env_int("GAN_SAVE_EVERY", 2)   # Save images every N epochs
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_REAL_TRAIN_SAMPLES = get_env_int("GAN_MAX_REAL_TRAIN_SAMPLES")
EVAL_NUM_SAMPLES = get_env_int("GAN_EVAL_SAMPLES", 30000)
EVAL_SPLIT = get_env_float("GAN_EVAL_SPLIT", 0.0)
DEFAULT_NUM_WORKERS = 0 if os.name == "nt" else 4
NUM_WORKERS = get_env_int("GAN_NUM_WORKERS", DEFAULT_NUM_WORKERS)
SEED = get_env_int("GAN_SEED", 42)
RUN_NAME = os.getenv("GAN_RUN_NAME", "facezoom_newPersonalTest_50").strip()
USE_HORIZONTAL_FLIP = os.getenv("GAN_USE_HORIZONTAL_FLIP", "0") == "1"
SKIP_EVAL = os.getenv("GAN_SKIP_EVAL", "1") == "1"
TRAIN_CROP_MODE = os.getenv("GAN_TRAIN_CROP_MODE", "random").strip().lower()
TRAIN_RESIZE_DEFAULT = IMAGE_SIZE if TRAIN_CROP_MODE == "center" else IMAGE_SIZE + 8
TRAIN_RESIZE = get_env_int("GAN_TRAIN_RESIZE", TRAIN_RESIZE_DEFAULT)
GEN_VARIANT = os.getenv("GAN_GEN_VARIANT", "wide").strip().lower()
LR_G = float(os.getenv("GAN_LR_G", "0.0001"))
LR_D = float(os.getenv("GAN_LR_D", "0.0001"))
LAMBDA_GP = get_env_int("GAN_LAMBDA_GP", 10)
N_CRITIC = get_env_int("GAN_N_CRITIC", 3)
DISC_SPECTRAL_NORM = os.getenv("GAN_DISC_SPECTRAL_NORM", "0") == "1"
INSTANCE_NOISE_STD = float(os.getenv("GAN_INSTANCE_NOISE_STD", "0.02"))
INSTANCE_NOISE_FINAL_STD = get_env_float("GAN_INSTANCE_NOISE_FINAL_STD", 0.0)
INSTANCE_NOISE_DECAY_EPOCHS = get_env_int("GAN_INSTANCE_NOISE_DECAY_EPOCHS", min(100, EPOCHS))
INSTANCE_NOISE_ON_G = os.getenv("GAN_INSTANCE_NOISE_ON_G", "0") == "1"
FIXED_PREVIEW = os.getenv("GAN_FIXED_PREVIEW", "1") == "1"
PREVIEW_SEED = get_env_int("GAN_PREVIEW_SEED", 123)
PREVIEW_NUM_IMAGES = get_env_int("GAN_PREVIEW_NUM_IMAGES", 16)
REAL_DATA_SUBDIR = os.getenv("GAN_REAL_DATA_SUBDIR", "wiki_facezoom").strip()
REAL_DATA_DIR = PROJECT_ROOT / "data" / REAL_DATA_SUBDIR
OUTPUT_DIR = SCRIPT_DIR / "outputs" / RUN_NAME
CHECKPOINT_PATH = SCRIPT_DIR / "checkpoints" / f"{RUN_NAME}.pt"

if not REAL_DATA_DIR.exists():
    raise FileNotFoundError(f"Real image directory does not exist: {REAL_DATA_DIR}")

utils_module.REAL_DIR = str(REAL_DATA_DIR)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print(
    f"Real data -> dir={REAL_DATA_SUBDIR} | "
    f"Run config -> samples={MAX_REAL_TRAIN_SAMPLES or 'all'} | "
    f"epochs={EPOCHS} | batch={BATCH_SIZE} | eval_samples={EVAL_NUM_SAMPLES} | "
    f"hflip={USE_HORIZONTAL_FLIP} | crop={TRAIN_CROP_MODE} | "
    f"n_critic={N_CRITIC} | gen={GEN_VARIANT} | "
    f"lr_g={LR_G} | lr_d={LR_D} | sn={DISC_SPECTRAL_NORM} | "
    f"noise_std={INSTANCE_NOISE_STD}->{INSTANCE_NOISE_FINAL_STD} | "
    f"noise_decay_epochs={INSTANCE_NOISE_DECAY_EPOCHS} | "
    f"noise_on_g={INSTANCE_NOISE_ON_G} | train_resize={TRAIN_RESIZE} | "
    f"eval_split={EVAL_SPLIT} | fixed_preview={FIXED_PREVIEW} | "
    f"skip_eval={SKIP_EVAL} | run={RUN_NAME}"
)

# --- Data Loading ---
resize_interpolation = transforms.InterpolationMode.BICUBIC
if TRAIN_CROP_MODE == "random":
    train_crop_transform = transforms.RandomCrop(IMAGE_SIZE)
elif TRAIN_CROP_MODE == "center":
    train_crop_transform = transforms.CenterCrop(IMAGE_SIZE)
else:
    raise ValueError("GAN_TRAIN_CROP_MODE must be either 'center' or 'random'.")

train_transform_steps = [
    transforms.Resize(TRAIN_RESIZE, interpolation=resize_interpolation),
    train_crop_transform,
]
if USE_HORIZONTAL_FLIP:
    train_transform_steps.append(transforms.RandomHorizontalFlip())
train_transform_steps.extend([
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

train_transform = transforms.Compose(train_transform_steps)
eval_transform = transforms.Compose([
    transforms.Resize(TRAIN_RESIZE, interpolation=resize_interpolation),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

def split_real_samples(samples, eval_split):
    if not 0 <= eval_split < 1:
        raise ValueError("GAN_EVAL_SPLIT must be in the range [0, 1).")
    if len(samples) < 2 or eval_split == 0:
        return samples, samples

    eval_count = max(1, int(len(samples) * eval_split))
    eval_count = min(eval_count, len(samples) - 1)
    eval_samples = samples[:eval_count]
    train_samples = samples[eval_count:]
    return train_samples, eval_samples


all_real_samples = build_real_training_sample(
    MAX_SAMPLES=MAX_REAL_TRAIN_SAMPLES,
    SHUFFLE=True,
)
train_samples, eval_samples = split_real_samples(all_real_samples, EVAL_SPLIT)
eval_num_samples = min(EVAL_NUM_SAMPLES, len(eval_samples))

print(
    f"GAN split -> Train: {len(train_samples)} | Eval: {len(eval_samples)} | "
    f"metric_samples={eval_num_samples}"
)

train_dataset = ImageDataset(train_samples, transform=train_transform)
real_eval_dataset = ImageDataset(eval_samples, transform=eval_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)
real_eval_loader = DataLoader(
    real_eval_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available(),
)


# In[25]:


import matplotlib.pyplot as plt
import torchvision.utils as vutils

def build_preview_noise(num_images=16, latent_dim=LATENT_DIM, seed=123, device=DEVICE):
    preview_generator = torch.Generator()
    preview_generator.manual_seed(seed)
    return torch.randn(num_images, latent_dim, 1, 1, generator=preview_generator).to(device)


PREVIEW_NOISE = (
    build_preview_noise(PREVIEW_NUM_IMAGES, LATENT_DIM, PREVIEW_SEED, DEVICE)
    if FIXED_PREVIEW else None
)


def show_generated_images(G, num_images=16, latent_dim=LATENT_DIM, device=DEVICE):
    G.eval()
    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, 1, 1).to(device)
        fake_imgs = G(noise)

    # Denormalize from [-1, 1] back to [0, 1]
    fake_imgs = (fake_imgs + 1) / 2

    grid = vutils.make_grid(fake_imgs, nrow=4, padding=2)
    plt.figure(figsize=(10, 10))
    plt.imshow(grid.permute(1, 2, 0).cpu().numpy())
    plt.axis("off")
    plt.title("Generated Images")
    plt.show()

    G.train()  # set back to train mode

import os
import torchvision.utils as vutils

def save_generated_images(
    G,
    epoch,
    output_dir="outputs",
    num_images=16,
    latent_dim=LATENT_DIM,
    device=DEVICE,
    fixed_noise=None,
):
    os.makedirs(output_dir, exist_ok=True)

    G.eval()
    with torch.no_grad():
        if fixed_noise is None:
            noise = torch.randn(num_images, latent_dim, 1, 1).to(device)
        else:
            noise = fixed_noise[:num_images].to(device)
        fake_imgs = G(noise)

    # Denormalize [-1,1] → [0,1]
    fake_imgs = (fake_imgs + 1) / 2

    grid = vutils.make_grid(fake_imgs, nrow=4, padding=2)

    file_path = os.path.join(output_dir, f"epoch_{epoch:03d}.png")
    vutils.save_image(grid, file_path)

    G.train()

# In[26]:


# --- Gradient penalty function ---
def gradient_penalty(D, real_imgs, fake_imgs, device):
    b = real_imgs.size(0)
    # Random interpolation between real and fake
    alpha = torch.rand(b, 1, 1, 1, device=device)
    interpolated = (alpha * real_imgs + (1 - alpha) * fake_imgs.detach()).requires_grad_(True)

    d_interpolated = D(interpolated)

    gradients = torch.autograd.grad(
        outputs=d_interpolated,
        inputs=interpolated,
        grad_outputs=torch.ones_like(d_interpolated),
        create_graph=True,
        retain_graph=True,
    )[0]

    # ||∇_x d(x, φ)|| - 1)²
    grad_norm = gradients.view(b, -1).norm(2, dim=1)
    gp = ((grad_norm - 1) ** 2).mean()
    return gp


def add_instance_noise(imgs, std):
    if std <= 0:
        return imgs
    noisy_imgs = imgs + torch.randn_like(imgs) * std
    return torch.clamp(noisy_imgs, -1.0, 1.0)


def get_instance_noise_std(epoch_idx):
    if INSTANCE_NOISE_DECAY_EPOCHS is None or INSTANCE_NOISE_DECAY_EPOCHS <= 1:
        return INSTANCE_NOISE_FINAL_STD

    progress = min(epoch_idx / (INSTANCE_NOISE_DECAY_EPOCHS - 1), 1.0)
    return INSTANCE_NOISE_STD + progress * (INSTANCE_NOISE_FINAL_STD - INSTANCE_NOISE_STD)

# --- Generator ---
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        # 4 transposed convs: 4→8→16→32→64 for 64x64 output
        if GEN_VARIANT == "small":
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.ConvTranspose2d(32, 3, 4, 2, 1, bias=False),
                nn.Tanh(),
            ]
        elif GEN_VARIANT == "wide":
            layers = [
                nn.ConvTranspose2d(LATENT_DIM, 512, 4, 1, 0, bias=False),
                nn.BatchNorm2d(512), nn.ReLU(True),
                nn.ConvTranspose2d(512, 256, 4, 2, 1, bias=False),
                nn.BatchNorm2d(256), nn.ReLU(True),
                nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
                nn.BatchNorm2d(128), nn.ReLU(True),
                nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
                nn.BatchNorm2d(64), nn.ReLU(True),
                nn.ConvTranspose2d(64, 32, 4, 2, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.Conv2d(32, 32, 3, 1, 1, bias=False),
                nn.BatchNorm2d(32), nn.ReLU(True),
                nn.Conv2d(32, 3, 3, 1, 1, bias=False),
                nn.Tanh(),
            ]
        else:
            raise ValueError("GAN_GEN_VARIANT must be either 'small' or 'wide'.")

        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

# --- Discriminator ---
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        def disc_conv(in_channels, out_channels, kernel_size, stride, padding):
            conv = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                bias=False,
            )
            return spectral_norm(conv) if DISC_SPECTRAL_NORM else conv

        self.net = nn.Sequential(
            disc_conv(3,   64,  4, 2, 1), nn.LeakyReLU(0.2, True),
            disc_conv(64,  128, 4, 2, 1), nn.LeakyReLU(0.2, True),
            disc_conv(128, 256, 4, 2, 1), nn.LeakyReLU(0.2, True),
            disc_conv(256, 512, 4, 2, 1), nn.LeakyReLU(0.2, True),
            disc_conv(512, 1,   4, 1, 0),
        )
    def forward(self, x): return self.net(x)


# In[27]:

# --- Setup ---
G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)

# Debug: check output size
with torch.no_grad():
    test_noise = torch.randn(1, LATENT_DIM, 1, 1, device=DEVICE)
    test_out = G(test_noise)
    print(f"Generator output shape: {test_out.shape}")

opt_G = torch.optim.Adam(G.parameters(), lr=LR_G, betas=(0.0, 0.9))
opt_D = torch.optim.Adam(D.parameters(), lr=LR_D, betas=(0.0, 0.9))

# --- Training loop ---
history = {"D": [], "G": []}

for epoch in range(EPOCHS):
    torch.cuda.empty_cache()
    epoch_loss_D, epoch_loss_G, n_batches = 0.0, 0.0, 0
    current_instance_noise_std = get_instance_noise_std(epoch)

    for real_imgs in train_loader:
        real_imgs = real_imgs.to(DEVICE)
        b = real_imgs.size(0)
        
        if b != BATCH_SIZE:
            continue  # Skip incomplete batches

        # --- Train Discriminator N_CRITIC times ---
        for _ in range(N_CRITIC):
            noise     = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
            fake_imgs = G(noise).detach()
            real_imgs_d = add_instance_noise(real_imgs, current_instance_noise_std)
            fake_imgs_d = add_instance_noise(fake_imgs, current_instance_noise_std)

            gp     = gradient_penalty(D, real_imgs_d, fake_imgs_d, DEVICE)
            loss_D = (
                -torch.mean(D(real_imgs_d))
                + torch.mean(D(fake_imgs_d))
                + LAMBDA_GP * gp
            )

            opt_D.zero_grad()
            loss_D.backward()
            opt_D.step()

        # --- Train Generator once ---
        noise  = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
        gen_imgs = G(noise)
        gen_imgs_d = (
            add_instance_noise(gen_imgs, current_instance_noise_std)
            if INSTANCE_NOISE_ON_G else gen_imgs
        )
        loss_G = -torch.mean(D(gen_imgs_d))

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        epoch_loss_D += loss_D.item()
        epoch_loss_G += loss_G.item()
        n_batches    += 1

    history["D"].append(epoch_loss_D / n_batches)
    history["G"].append(epoch_loss_G / n_batches)

    print(
        f"Epoch {epoch+1} | D Loss: {history['D'][-1]:.4f} | "
        f"G Loss: {history['G'][-1]:.4f} | Noise Std: {current_instance_noise_std:.4f}"
    )
    if (epoch + 1) % SAVE_EVERY == 0:
        save_generated_images(
            G,
            epoch=epoch + 1,
            output_dir=OUTPUT_DIR,
            num_images=PREVIEW_NUM_IMAGES,
            fixed_noise=PREVIEW_NOISE,
        )

# --- Save models after training ---
os.makedirs(CHECKPOINT_PATH.parent, exist_ok=True)
torch.save({
    "epoch"        : EPOCHS,
    "G_state_dict" : G.state_dict(),
    "D_state_dict" : D.state_dict(),
    "opt_G"        : opt_G.state_dict(),
    "opt_D"        : opt_D.state_dict(),
    "history"      : history,
}, CHECKPOINT_PATH)
print(f"Models saved to {CHECKPOINT_PATH}")

'''
# --- Load models ---
checkpoint = torch.load("checkpoints/gpwgan_final.pt", map_location=DEVICE)

G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)
G.load_state_dict(checkpoint["G_state_dict"])
D.load_state_dict(checkpoint["D_state_dict"])

# Optional — only needed if resuming training
opt_G.load_state_dict(checkpoint["opt_G"])
opt_D.load_state_dict(checkpoint["opt_D"])
history = checkpoint["history"]

print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
'''

import torch
import torch.nn as nn
import numpy as np
from scipy import linalg
from torchvision.models import inception_v3
import torchvision.transforms as transforms
import torch.nn.functional as F

# -----------------------------------------------------------------------
# Shared utility: extract Inception features
# -----------------------------------------------------------------------
class InceptionFeatureExtractor(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.device = device
        model = inception_v3(weights="DEFAULT", transform_input=False)
        model.fc = nn.Identity()
        model.aux_logits = False
        self.model = model.eval().to(device)
        self.resize    = transforms.Resize((299, 299), antialias=True)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225]
        )

    @torch.no_grad()
    def forward(self, imgs):
        imgs = (imgs + 1) / 2          # [-1,1] → [0,1]
        imgs = self.resize(imgs)
        imgs = self.normalize(imgs)
        return self.model(imgs)        # (N, 2048)


@torch.no_grad()
def get_features(G, real_loader, extractor, num_samples, latent_dim, device):
    real_feats, fake_feats = [], []
    collected = 0

    for real_imgs in real_loader:
        if collected >= num_samples:
            break
        real_imgs = real_imgs.to(device)
        b = real_imgs.size(0)

        real_feats.append(extractor(real_imgs).cpu())

        noise     = torch.randn(b, latent_dim, 1, 1, device=device)  # ← 4D for standard GAN
        fake_imgs = G(noise)
        fake_feats.append(extractor(fake_imgs).cpu())

        collected += b

    return torch.cat(real_feats).numpy(), torch.cat(fake_feats).numpy()


# -----------------------------------------------------------------------
# 1. MMD
# -----------------------------------------------------------------------
def compute_mmd(real_feats, fake_feats, num_subsamples=1000):
    idx_r = np.random.choice(len(real_feats), min(num_subsamples, len(real_feats)), replace=False)
    idx_f = np.random.choice(len(fake_feats), min(num_subsamples, len(fake_feats)), replace=False)
    X = torch.tensor(real_feats[idx_r], dtype=torch.float32)
    Y = torch.tensor(fake_feats[idx_f], dtype=torch.float32)

    def rbf_kernel(a, b, sigma=1.0):
        diff = a.unsqueeze(1) - b.unsqueeze(0)
        return torch.exp(-(diff ** 2).sum(-1) / (2 * sigma ** 2))

    mmd = (rbf_kernel(X, X).mean() + rbf_kernel(Y, Y).mean() - 2 * rbf_kernel(X, Y).mean()).item()
    return max(mmd, 0.0)


# -----------------------------------------------------------------------
# 2. Sliced Wasserstein Distance
# -----------------------------------------------------------------------
def compute_sliced_wasserstein(real_feats, fake_feats, num_projections=512):
    X = torch.tensor(real_feats, dtype=torch.float32)
    Y = torch.tensor(fake_feats, dtype=torch.float32)

    projections = torch.randn(num_projections, X.shape[1])
    projections = projections / projections.norm(dim=1, keepdim=True)

    X_proj = torch.sort(X @ projections.T, dim=0).values
    Y_proj = torch.sort(Y @ projections.T, dim=0).values

    n = min(X_proj.shape[0], Y_proj.shape[0])
    return (X_proj[:n] - Y_proj[:n]).abs().mean().item()


# -----------------------------------------------------------------------
# 3. Precision & Recall
# -----------------------------------------------------------------------
def compute_precision_recall(real_feats, fake_feats, k=5):
    real = torch.tensor(real_feats, dtype=torch.float32)
    fake = torch.tensor(fake_feats, dtype=torch.float32)

    def knn_radii(features, k):
        dists = torch.cdist(features, features)
        return torch.topk(dists, k + 1, dim=1, largest=False).values[:, -1]

    def in_manifold(query, reference, radii):
        dists = torch.cdist(query, reference)
        return (dists <= radii.unsqueeze(0)).any(dim=1).float().mean().item()

    real_radii = knn_radii(real, k)
    fake_radii = knn_radii(fake, k)

    precision = in_manifold(fake, real, real_radii)
    recall    = in_manifold(real, fake, fake_radii)
    return precision, recall


# -----------------------------------------------------------------------
# 4. FID
# -----------------------------------------------------------------------
def compute_fid(real_feats, fake_feats):
    mu_r, sigma_r = real_feats.mean(0), np.cov(real_feats, rowvar=False)
    mu_f, sigma_f = fake_feats.mean(0), np.cov(fake_feats, rowvar=False)

    diff    = mu_r - mu_f
    covmean = linalg.sqrtm(sigma_r @ sigma_f)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    return float(diff @ diff + np.trace(sigma_r + sigma_f - 2 * covmean))


# -----------------------------------------------------------------------
# 5. Inception Score
# -----------------------------------------------------------------------
@torch.no_grad()
def compute_inception_score(G, num_samples, latent_dim, device, batch_size=32):
    inception  = inception_v3(weights="DEFAULT", transform_input=False).eval().to(device)
    resize     = transforms.Resize((299, 299), antialias=True)
    normalize  = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    all_probs, collected = [], 0
    while collected < num_samples:
        b     = min(batch_size, num_samples - collected)
        noise = torch.randn(b, latent_dim, 1, 1, device=device)  # ← 4D
        imgs  = G(noise)
        imgs  = normalize(resize((imgs + 1) / 2))
        all_probs.append(F.softmax(inception(imgs), dim=1).cpu())
        collected += b

    all_probs = torch.cat(all_probs)
    marginal  = all_probs.mean(dim=0, keepdim=True)
    kl        = (all_probs * (all_probs.log() - marginal.log())).sum(dim=1)
    return kl.mean().exp().item()


# -----------------------------------------------------------------------
# Master evaluation function
# -----------------------------------------------------------------------
@torch.no_grad()
def evaluate_all(G, real_loader, latent_dim, device, num_samples=2048):
    print("\n--- Evaluating GP-WGAN ---")
    G.eval()

    extractor = InceptionFeatureExtractor(device)

    print("Extracting features...")
    real_feats, fake_feats = get_features(
        G, real_loader, extractor, num_samples, latent_dim, device
    )

    print("Computing metrics...")
    fid       = compute_fid(real_feats, fake_feats)
    mmd       = compute_mmd(real_feats, fake_feats)
    swd       = compute_sliced_wasserstein(real_feats, fake_feats)
    prec, rec = compute_precision_recall(real_feats, fake_feats)
    isc       = compute_inception_score(G, num_samples, latent_dim, device)

    print(f"\n{'Metric':<30} {'Value':>10}  {'Direction'}")
    print("-" * 55)
    print(f"{'FID':<30} {fid:>10.4f}  ↓ lower is better")
    print(f"{'MMD':<30} {mmd:>10.4f}  ↓ lower is better")
    print(f"{'Sliced Wasserstein':<30} {swd:>10.4f}  ↓ lower is better")
    print(f"{'Inception Score':<30} {isc:>10.4f}  ↑ higher is better")
    print(f"{'Precision':<30} {prec:>10.4f}  ↑ higher is better")
    print(f"{'Recall':<30} {rec:>10.4f}  ↑ higher is better")

    G.train()
    return {"fid": fid, "mmd": mmd, "swd": swd, "is": isc,
            "precision": prec, "recall": rec}

# --- Plot after training ---
def plot_loss_history(history):
    epochs = range(1, len(history["D"]) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, history["D"], label="Discriminator Loss", color="royalblue")
    plt.plot(epochs, history["G"], label="Generator Loss",     color="tomato")
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)  # convergence reference
    plt.xlabel("Epoch")
    plt.ylabel("Average Loss")
    plt.title("GP-WGAN Training Loss Evolution")
    plt.legend()
    plt.tight_layout()
    plt.show()

#plot_loss_history(history)
if SKIP_EVAL:
    print("Skipping Inception-based evaluation.")
    metrics = None
else:
    metrics = evaluate_all(
        G,
        real_eval_loader,
        latent_dim  = LATENT_DIM,
        device      = DEVICE,
        num_samples = eval_num_samples
    )
