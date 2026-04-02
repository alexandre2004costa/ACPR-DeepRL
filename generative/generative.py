#!/usr/bin/env python
# coding: utf-8

# In[23]:

import torch
import os
import sys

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


sys.path.append(os.path.abspath('..'))
from utils import *
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# --- Config ---
IMAGE_SIZE = 128
BATCH_SIZE = 128
LATENT_DIM = 100
EPOCHS = 100
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Data Loading ---
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

train_samples, val_samples, test_samples = build_real_sample(SAMPLES_PER_CLASS=30000)

train_dataset = ImageDataset(train_samples, transform=transform)
val_dataset   = ImageDataset(val_samples,   transform=transform)
test_dataset  = ImageDataset(test_samples,  transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
#val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
#test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)


# In[25]:


import matplotlib.pyplot as plt
import torchvision.utils as vutils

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

def save_generated_images(G, epoch, output_dir="outputs", num_images=16, latent_dim=LATENT_DIM, device=DEVICE):
    os.makedirs(output_dir, exist_ok=True)

    G.eval()
    with torch.no_grad():
        noise = torch.randn(num_images, latent_dim, 1, 1).to(device)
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

# --- Generator ---
class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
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
            nn.ConvTranspose2d(32, 3, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, x): return self.net(x)

# --- Discriminator ---
# Note: remove Sigmoid() — WGAN uses raw scores, not probabilities
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # Mid-term channels: 24→48→96→192→256 
            # Original was:      32→64→128→256→512
            # Too weak was:      16→32→64→128→128
            nn.Conv2d(3,   24,  4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(24,  48,  4, 2, 1, bias=False),
            nn.BatchNorm2d(48),  nn.LeakyReLU(0.2, True),
            nn.Conv2d(48,  96,  4, 2, 1, bias=False),
            nn.BatchNorm2d(96),  nn.LeakyReLU(0.2, True),
            nn.Conv2d(96,  192, 4, 2, 1, bias=False),
            nn.BatchNorm2d(192), nn.LeakyReLU(0.2, True),
            nn.Conv2d(192, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 1,   4, 1, 0, bias=False),
        )
    def forward(self, x): return self.net(x)


# In[27]:

# --- Setup ---
G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)

# Lower D learning rate → D learns slower, G has more room to catch up
# G keeps 0.0002, D drops to 0.00005 (4x slower)
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002,  betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=0.00005, betas=(0.5, 0.999))

CLIP_VALUE  = 1.0
LAMBDA_GP   = 10
N_CRITIC    = 2      # ↑ increased from 2 — G trains 4x per D step

# Instance noise schedule — starts strong, anneals to 0 by end of training
# Makes D's job harder early on when it would otherwise dominate completely
def instance_noise_std(epoch, total_epochs, start_std=0.1):
    # Linearly decays from start_std → 0 over training
    return start_std * max(0.0, 1.0 - epoch / total_epochs)

# --- Loss tracking ---
history = {"D": [], "G": []}

for epoch in range(EPOCHS):
    torch.cuda.empty_cache()
    epoch_loss_D, epoch_loss_G, n_batches = 0.0, 0.0, 0
    noise_std = instance_noise_std(epoch, EPOCHS)  # decays each epoch

    for real_imgs in train_loader:
        real_imgs = real_imgs.to(DEVICE)
        b = real_imgs.size(0)

        # --- Instance noise: add decaying gaussian noise to D inputs ---
        # Blurs the boundary between real/fake early in training,
        # preventing D from becoming overconfident too fast
        def add_noise(imgs, std):
            if std > 0:
                return imgs + torch.randn_like(imgs) * std
            return imgs

        # --- Train Discriminator (once) ---
        noise     = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
        fake_imgs = G(noise).detach()

        # Add instance noise to both real and fake before D sees them
        real_noisy = add_noise(real_imgs, noise_std)
        fake_noisy = add_noise(fake_imgs, noise_std)

        gp     = gradient_penalty(D, real_imgs, fake_imgs, DEVICE)
        loss_D = (
            -torch.mean(D(real_noisy))
            + torch.mean(D(fake_noisy))
            + LAMBDA_GP * gp
        )

        opt_D.zero_grad()
        loss_D.backward()
        nn.utils.clip_grad_norm_(D.parameters(), CLIP_VALUE)
        opt_D.step()

        # --- Train Generator (N_CRITIC times) ---
        # No noise here — G should learn to fool the clean D
        for _ in range(N_CRITIC):
            noise  = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
            loss_G = -torch.mean(D(G(noise)))

            opt_G.zero_grad()
            loss_G.backward()
            opt_G.step()

        epoch_loss_D += loss_D.item()
        epoch_loss_G += loss_G.item()
        n_batches    += 1

    history["D"].append(epoch_loss_D / n_batches)
    history["G"].append(epoch_loss_G / n_batches)

    print(f"Epoch {epoch+1} | noise_std={noise_std:.3f} | "
          f"D Loss: {history['D'][-1]:.4f} | G Loss: {history['G'][-1]:.4f}")
    save_generated_images(G, epoch=epoch)

# --- Save models after training ---
os.makedirs("checkpoints", exist_ok=True)
torch.save({
    "epoch"        : EPOCHS,
    "G_state_dict" : G.state_dict(),
    "D_state_dict" : D.state_dict(),
    "opt_G"        : opt_G.state_dict(),
    "opt_D"        : opt_D.state_dict(),
    "history"      : history,
}, "checkpoints/gpwgan_final.pt")
print("Models saved to checkpoints/gpwgan_final.pt")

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
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
metrics = evaluate_all(
    G,
    val_loader,
    latent_dim  = LATENT_DIM,
    device      = DEVICE,
    num_samples = 2048
)

