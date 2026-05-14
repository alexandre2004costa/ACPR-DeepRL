# %%
import os
import sys
import math
import copy
import numpy as np
import warnings

# Suppress the specific hipBLASLt warning
warnings.filterwarnings(
    "ignore", 
    message="Attempting to use hipBLASLt on an unsupported architecture!"
)

os.environ["HSA_OVERRIDE_GFX_VERSION"] = "10.3.0" 
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["MIOPEN_FIND_MODE"] = "1"
os.environ["MIOPEN_DISABLE_CACHE"] = "1"
os.environ["MIOPEN_DEBUG_CONV_GEMM"] = "0"

# 1. NVIDIA & Colab Specific Optimizations
import torch

# Enable cuDNN and let it find the fastest algorithms for your hardware
torch.backends.cudnn.enabled = False
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# Enable TF32 for massive speedups on newer Colab GPUs (A100, L4, etc.)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 2. Import the rest of your libraries
# (Ensure your Colab notebook is in the correct Google Drive folder or adjust this path)
sys.path.append(os.path.abspath('..'))
try:
    from utils import *
except ImportError:
    print("Warning: utils.py not found. Make sure your Colab paths/Google Drive mounts are correct!")

import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from tqdm.auto import tqdm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# --- Config ---
IMAGE_SIZE = 32
BATCH_SIZE = 64
ACCUMULATION_STEPS = 1 # 16 * 4 = Effective batch size of 64
TIMESTEPS = 1000 # Specific to Diffusion
EPOCHS = 300
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Using device: {DEVICE}")
print(f"MIOpen Enabled: {torch.backends.cudnn.enabled}") # This MUST print False!

# --- Data Loading ---
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# NOTE: Make sure build_real_sample and ImageDataset are properly imported from utils!
train_samples, val_samples, test_samples = build_real_sample(SAMPLES_PER_CLASS=5000)
train_dataset = ImageDataset(train_samples, transform=transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=2,           # Lowered to 2 for Google Colab compatibility
    pin_memory=True,
    persistent_workers=True
)


# %%
# --- Variance Schedule (Moved entirely to GPU for speed) ---
def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

def cosine_beta_schedule(timesteps, s=0.008):
    """Cosine schedule with a strict cap to prevent generation explosions."""
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    
    # THE FIX: Changed 0.9999 to 0.02 to keep the math stable
    return torch.clip(betas, 0.0001, 0.02)

# Assign it to the GPU just like before
betas = cosine_beta_schedule(TIMESTEPS).to(DEVICE)
alphas = 1. - betas
alphas_cumprod = torch.cumprod(alphas, dim=0).to(DEVICE)
sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(DEVICE)
sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - alphas_cumprod).to(DEVICE)

def extract(a, t, x_shape):
    """Extracts values and reshapes for broadcasting."""
    b = t.shape[0]
    out = a[t]
    return out.view(b, *((1,) * (len(x_shape) - 1)))

def q_sample(x_start, t, noise=None):
    """Forward process: add noise to images (Now executed on GPU)."""
    if noise is None:
        noise = torch.randn_like(x_start)

    sqrt_alphas_cumprod_t = extract(sqrt_alphas_cumprod, t, x_start.shape)
    sqrt_one_minus_alphas_cumprod_t = extract(sqrt_one_minus_alphas_cumprod, t, x_start.shape)

    return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

# %%
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        return torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)

class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, time_emb_dim):
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_emb_dim, out_c)
        )

        self.conv1 = nn.Conv2d(in_c, out_c, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_c)

        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_c)
        self.act = nn.SiLU()

        if in_c != out_c:
            self.shortcut = nn.Conv2d(in_c, out_c, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x, t_emb):
        h = self.act(self.norm1(self.conv1(x)))
        time_emb = self.time_mlp(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = h + time_emb
        h = self.norm2(self.conv2(h))
        return self.act(h + self.shortcut(x))

class AttentionBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.mha = nn.MultiheadAttention(channels, 4, batch_first=True)
        self.norm = nn.GroupNorm(8, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        x_flat = x.view(b, c, h * w).transpose(1, 2)
        x_norm = self.norm(x).view(b, c, h * w).transpose(1, 2)
        attn_out, _ = self.mha(x_norm, x_norm, x_norm)
        attn_out = attn_out.transpose(1, 2).view(b, c, h, w)
        return x + attn_out

class HighCapacityUNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, time_emb_dim=256):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.SiLU()
        )

        c = 128 # Base channel count
        self.init_conv = nn.Conv2d(in_channels, c, 3, padding=1)

        # Down 1: 64x64 -> 32x32
        self.down1 = ResBlock(c, c*2, time_emb_dim)
        self.pool1 = nn.Conv2d(c*2, c*2, 4, stride=2, padding=1)

        # Down 2: 32x32 -> 16x16
        self.down2 = ResBlock(c*2, c*4, time_emb_dim)
        self.attn2 = AttentionBlock(c*4) # Attention at 16x16 helps globally structure faces
        self.pool2 = nn.Conv2d(c*4, c*4, 4, stride=2, padding=1)

        # Down 3: 16x16 -> 8x8 (The missing bottleneck!)
        self.down3 = ResBlock(c*4, c*4, time_emb_dim)
        self.attn3 = AttentionBlock(c*4) # Another attention at 8x8 for even more global context
        self.pool3 = nn.Conv2d(c*4, c*4, 4, stride=2, padding=1)

        # Mid: 8x8
        self.mid1 = ResBlock(c*4, c*4, time_emb_dim)
        self.attn_mid = AttentionBlock(c*4)
        self.mid2 = ResBlock(c*4, c*4, time_emb_dim)

        # Up 1: 8x8 -> 16x16
        self.up_sample1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up1 = ResBlock(c*4 + c*4, c*4, time_emb_dim)
        self.attn_up1 = AttentionBlock(c*4)

        # Up 2: 16x16 -> 32x32
        self.up_sample2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up2 = ResBlock(c*4 + c*4, c*2, time_emb_dim)

        # Up 3: 32x32 -> 64x64
        self.up_sample3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.up3 = ResBlock(c*2 + c*2, c, time_emb_dim)

        self.out = nn.Sequential(
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, out_channels, 3, padding=1)
        )

    def forward(self, x, t):
        t_emb = self.time_mlp(t)

        x0 = self.init_conv(x)

        # Downsample
        d1 = self.down1(x0, t_emb)
        p1 = self.pool1(d1)

        d2 = self.down2(p1, t_emb)
        d2 = self.attn2(d2)
        p2 = self.pool2(d2)

        d3 = self.down3(p2, t_emb)
        d3 = self.attn3(d3)
        p3 = self.pool3(d3)

        # Bottleneck
        mid = self.mid1(p3, t_emb)
        mid = self.attn_mid(mid)
        mid = self.mid2(mid, t_emb)

        # Upsample
        u1 = self.up_sample1(mid)
        u1 = torch.cat([u1, d3], dim=1) # Skip connection
        u1 = self.up1(u1, t_emb)
        u1 = self.attn_up1(u1)

        u2 = self.up_sample2(u1)
        u2 = torch.cat([u2, d2], dim=1) # Skip connection
        u2 = self.up2(u2, t_emb)

        u3 = self.up_sample3(u2)
        u3 = torch.cat([u3, d1], dim=1) # Skip connection
        u3 = self.up3(u3, t_emb)

        return self.out(u3)

class EMA:
    def __init__(self, beta):
        super().__init__()
        self.beta = beta
        self.step = 0

    def update_model_average(self, ma_model, current_model):
        for current_params, ma_params in zip(current_model.parameters(), ma_model.parameters()):
            old_weight, up_weight = ma_params.data, current_params.data
            ma_params.data = self.update_average(old_weight, up_weight)

    def update_average(self, old, new):
        if old is None:
            return new
        return old * self.beta + (1 - self.beta) * new

    def step_ema(self, ema_model, model):
        self.update_model_average(ema_model, model)
        self.step += 1

model = HighCapacityUNet().to(DEVICE)
# model = torch.compile(model) # Compiles perfectly on Colab
ema_model = copy.deepcopy(model).eval()
ema = EMA(beta=0.995)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
criterion = nn.MSELoss()

# --- ADD THIS NEW LINE ---
# T_max is the total number of epochs. 
# eta_min is the absolute lowest the learning rate will go (1e-6).
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

# %%
# ---------------------------------------------------------
# 1. DEFINE SAMPLING AND PLOTTING FIRST
# ---------------------------------------------------------
@torch.no_grad()
def sample(model, n_samples=16, ddim_steps=50):
    """Generates images using DDIM to skip steps and speed up sampling."""
    model.eval()
    print(f"  -> Generating {n_samples} images with DDIM ({ddim_steps} steps)...")

    # Create an evenly spaced sequence of timesteps to use
    # e.g., if TIMESTEPS=1000 and ddim_steps=50, we jump by 20 steps at a time
    step_indices = torch.linspace(0, TIMESTEPS - 1, ddim_steps, dtype=torch.long, device=DEVICE)

    # Start with pure noise
    x = torch.randn((n_samples, 3, IMAGE_SIZE, IMAGE_SIZE), device=DEVICE)

    for i in reversed(range(len(step_indices))):
        t_idx = step_indices[i]
        t = torch.full((n_samples,), t_idx, dtype=torch.long, device=DEVICE)
        
        # Find the previous timestep (or -1 if we are at the very end)
        t_prev_idx = step_indices[i-1] if i > 0 else torch.tensor(-1)
            
        predicted_noise = model(x, t)

        # Get cumulative alpha for current step
        alpha_cumprod_t = extract(alphas_cumprod, t, x.shape)
        
        # Get cumulative alpha for previous step
        if t_prev_idx >= 0:
            t_prev = torch.full((n_samples,), t_prev_idx, dtype=torch.long, device=DEVICE)
            alpha_cumprod_t_prev = extract(alphas_cumprod, t_prev, x.shape)
        else:
            alpha_cumprod_t_prev = torch.ones_like(alpha_cumprod_t) # Alpha is 1.0 at t=-1

        # DDIM Formula (eta = 0, deterministic sampling)
        # 1. Predict the original, fully denoised image (x0)
        pred_x0 = (x - torch.sqrt(1 - alpha_cumprod_t) * predicted_noise) / torch.sqrt(alpha_cumprod_t)
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0) # Clamp for stability
        
        # 2. Predict the direction pointing to the previous timestep
        dir_xt = torch.sqrt(1 - alpha_cumprod_t_prev) * predicted_noise
        
        # 3. Update the image directly to the previous timestep
        x = torch.sqrt(alpha_cumprod_t_prev) * pred_x0 + dir_xt

    # Rescale from [-1, 1] back to [0, 1] for visual output
    x = (x.clamp(-1, 1) + 1) / 2
    model.train()
    return x.cpu()

def show_generated_images(images, epoch):
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title(f"Evolution at Epoch {epoch}")
    plt.imshow(np.transpose(vutils.make_grid(images, padding=2, normalize=False).numpy(), (1, 2, 0)))
    plt.show()

