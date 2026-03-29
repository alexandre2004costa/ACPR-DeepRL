#!/usr/bin/env python
# coding: utf-8

# In[13]:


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


# In[14]:


sys.path.append(os.path.abspath('..'))
from utils import *
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# --- Config ---
IMAGE_SIZE = 128
BATCH_SIZE = 32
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

train_samples, val_samples, test_samples = build_real_sample(SAMPLES_PER_CLASS=10000)

train_dataset = ImageDataset(train_samples, transform=transform)
val_dataset   = ImageDataset(val_samples,   transform=transform)
test_dataset  = ImageDataset(test_samples,  transform=transform)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)


# In[15]:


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



# In[16]:


LAMBDA_GP = 10  # gradient penalty weight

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


# In[17]:


# --- Setup ---
G = Generator().to(DEVICE)
D = Discriminator().to(DEVICE)
# No criterion — we compute losses manually
opt_G = torch.optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = torch.optim.Adam(D.parameters(), lr=0.0002, betas=(0.5, 0.999))

CLIP_VALUE = 0.01   # for gradient clipping

for epoch in range(EPOCHS):
    for real_imgs in train_loader:
        real_imgs = real_imgs.to(DEVICE)
        b = real_imgs.size(0)

        # --- Train Discriminator (GP-WGAN loss from slide) ---
        noise = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
        fake_imgs = G(noise).detach()

        gp = gradient_penalty(D, real_imgs, fake_imgs, DEVICE)

        # E_GP-WGAN(w, φ) = -1/n_real * Σ log(d(x_i, φ)) - η*(||∇d(x_i,φ)||-1)²
        #                   + 1/n_synth * Σ log(d(g(z_i, w), φ))
        loss_D = (
            -torch.mean(torch.log(D(real_imgs) + 1e-8))          # real term
            - LAMBDA_GP * gp                                       # gradient penalty
            + torch.mean(torch.log(D(fake_imgs) + 1e-8))         # fake term
        )

        opt_D.zero_grad()
        loss_D.backward()
        # Gradient clipping on discriminator (from slide)
        nn.utils.clip_grad_norm_(D.parameters(), CLIP_VALUE)
        opt_D.step()

        # --- Train Generator ---
        noise = torch.randn(b, LATENT_DIM, 1, 1, device=DEVICE)
        loss_G = -torch.mean(torch.log(D(G(noise)) + 1e-8))  # non-saturating

        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()

    print(f"Epoch {epoch+1} | D Loss: {loss_D.item():.4f} | G Loss: {loss_G.item():.4f}")
    show_generated_images(G)

