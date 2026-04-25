import os
import sys
import io

try:
    # This will work in a normal terminal
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
except AttributeError:
    # This catches the error in Jupyter and gracefully ignores it
    pass

import random
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torch.optim import Adam

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

REAL_DIR         = os.path.join(DATA_DIR, "wiki")
FAKE_DIR_SD15    = os.path.join(DATA_DIR, "text2img")
FAKE_DIR_INPAINT = os.path.join(DATA_DIR, "inpainting")
FAKE_DIR_INSIGHT = os.path.join(DATA_DIR, "insight")


def collect_image_paths(folder, label, max_samples=None):
    """Return list of (filepath, label) tuples from a folder and its subfolders."""
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    paths = []
    for root, _, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in extensions:
                paths.append(os.path.join(root, f))
    if max_samples:
        paths = random.sample(paths, min(max_samples, len(paths)))
    return [(p, label) for p in paths]

def build_sample(SAMPLES_PER_CLASS=1000, TEST_SPLIT=0.15, VAL_SPLIT=0.15):
    real_samples = collect_image_paths(REAL_DIR, label=0, max_samples=SAMPLES_PER_CLASS)
    # Distribute fake quota across the 3 generators while preserving the exact total.
    base_quota, remainder = divmod(SAMPLES_PER_CLASS, 3)
    fake_quotas = [base_quota] * 3
    for idx in range(remainder):
        fake_quotas[idx] += 1

    fake_dirs = [FAKE_DIR_SD15, FAKE_DIR_INPAINT, FAKE_DIR_INSIGHT]
    fake_samples = []
    for fake_dir, quota in zip(fake_dirs, fake_quotas):
        fake_samples.extend(collect_image_paths(fake_dir, label=1, max_samples=quota))

    all_samples = real_samples + fake_samples
    random.shuffle(all_samples)

    n = len(all_samples)
    n_test = int(n * TEST_SPLIT)
    n_val  = int(n * VAL_SPLIT)
    n_train = n - n_test - n_val

    train_samples = all_samples[:n_train]
    val_samples   = all_samples[n_train:n_train + n_val]
    test_samples  = all_samples[n_train + n_val:]

    print(f"Dataset split → Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")
    return train_samples, val_samples, test_samples


def build_real_sample(SAMPLES_PER_CLASS=1000, TEST_SPLIT=0.15, VAL_SPLIT=0.15):
    """Build train/val/test split using only real images from REAL_DIR."""
    real_samples = collect_image_paths(REAL_DIR, label=0, max_samples=SAMPLES_PER_CLASS)
    random.shuffle(real_samples)

    n = len(real_samples)
    n_test  = int(n * TEST_SPLIT)
    n_val   = int(n * VAL_SPLIT)
    n_train = n - n_test - n_val

    train_samples = real_samples[:n_train]
    val_samples   = real_samples[n_train:n_train + n_val]
    test_samples  = real_samples[n_train + n_val:]

    print(f"Real-only split → Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")
    return train_samples, val_samples, test_samples

def build_real_training_sample(MAX_SAMPLES=None, SHUFFLE=True):
    """Return a real-only sample list for training without splitting."""
    real_samples = collect_image_paths(REAL_DIR, label=0, max_samples=MAX_SAMPLES)

    if SHUFFLE:
        random.shuffle(real_samples)

    print(f"Real-only training set -> {len(real_samples)} images")
    return real_samples


class DeepFakeDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples      # list of (path, label)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(label, dtype=torch.float32)
    

class ImageDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label  # ← returns label

# After (GAN — no label needed)
    def __getitem__(self, idx):
        path, _ = self.samples[idx]  # ← ignore label
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image  # ← only image
    
    def __len__(self):                          # ← add this
        return len(self.samples)
