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
BATCH_SIZE = 256
LATENT_DIM = 100
EPOCHS = 50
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
            nn.Conv2d(3, 32, 4, 2, 1, bias=False), nn.LeakyReLU(0.2, True),
            nn.Conv2d(32, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512), nn.LeakyReLU(0.2, True),
            nn.Conv2d(512, 1, 4, 1, 0, bias=False),
            # ← No Sigmoid! WGAN needs unbounded real-valued scores
        )
    def forward(self, x): return self.net(x)


# In[27]:


# --- Setup ---
G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

CLIP_VALUE = 1.0
LAMBDA_GP = 10

# --- Loss tracking ---
history = {"D": [], "G": []}

for epoch in range(EPOCHS):
    torch.cuda.empty_cache()
    epoch_loss_D, epoch_loss_G, n_batches = 0.0, 0.0, 0

    for real_imgs in train_loader:
        real_imgs = real_imgs.to(DEVICE)
        b = real_imgs.size(0)

        # --- Train Discriminator ---
        noise = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
        fake_imgs = G(noise).detach()

        gp = gradient_penalty(D, real_imgs, fake_imgs, DEVICE)
        loss_D = (
            -torch.mean(D(real_imgs))
            + torch.mean(D(fake_imgs))
            + LAMBDA_GP * gp
        )

        opt_D.zero_grad()
        loss_D.backward()
        nn.utils.clip_grad_norm_(D.parameters(), CLIP_VALUE)
        opt_D.step()

        # --- Train Generator ---
        noise = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
        loss_G = -torch.mean(D(G(noise)))

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

        epoch_loss_D += loss_D.item()
        epoch_loss_G += loss_G.item()
        n_batches += 1

    # Store average loss per epoch (more stable than last batch)
    history["D"].append(epoch_loss_D / n_batches)
    history["G"].append(epoch_loss_G / n_batches)

    print(f"Epoch {epoch+1} | D Loss: {history['D'][-1]:.4f} | G Loss: {history['G'][-1]:.4f}")
    save_generated_images(G, epoch=epoch)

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

plot_loss_history(history)

