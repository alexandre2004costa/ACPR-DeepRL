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

FAKE_SOURCES = {
    "sd15":    FAKE_DIR_SD15,
    "inpaint": FAKE_DIR_INPAINT,
    "insight": FAKE_DIR_INSIGHT,
}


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


def build_sample_custom(
    SAMPLES_PER_CLASS=1000,
    TEST_SPLIT=0.15,
    VAL_SPLIT=0.15,
    include_sources=None,
    held_out_source=None,
):
    """
    Flexible loader for ablation and generalization experiments.

    include_sources : list of keys from FAKE_SOURCES to use as fakes,
                      e.g. ["sd15", "inpaint"]. None uses all three.
    held_out_source : one key excluded from train/val entirely; its images
                      become the fake half of the test set so you can measure
                      cross-generator generalization. e.g. "insight".
    """
    valid = set(FAKE_SOURCES)
    active = list(include_sources) if include_sources is not None else list(FAKE_SOURCES)

    unknown = set(active) - valid
    if unknown:
        raise ValueError(f"Unknown sources {unknown}. Valid keys: {valid}")
    if held_out_source is not None and held_out_source not in valid:
        raise ValueError(f"held_out_source '{held_out_source}' not in {valid}")

    train_sources = [s for s in active if s != held_out_source]

    # ── Real images (always split 3-way) ────────────────────────────────────
    real_all = collect_image_paths(REAL_DIR, label=0, max_samples=SAMPLES_PER_CLASS)
    random.shuffle(real_all)
    n_real_test = int(len(real_all) * TEST_SPLIT)
    n_real_val  = int(len(real_all) * VAL_SPLIT)
    real_test  = real_all[:n_real_test]
    real_val   = real_all[n_real_test : n_real_test + n_real_val]
    real_train = real_all[n_real_test + n_real_val :]

    # ── Fake images ──────────────────────────────────────────────────────────
    if held_out_source:
        # Training fakes split only into train/val (no test leakage from these)
        fake_train, fake_val = [], []
        if train_sources:
            base, rem = divmod(SAMPLES_PER_CLASS, len(train_sources))
            quotas = [base + (1 if i < rem else 0) for i in range(len(train_sources))]
            for key, quota in zip(train_sources, quotas):
                imgs = collect_image_paths(FAKE_SOURCES[key], label=1, max_samples=quota)
                random.shuffle(imgs)
                n_val_k = int(len(imgs) * VAL_SPLIT)
                fake_val   += imgs[:n_val_k]
                fake_train += imgs[n_val_k:]

        # Test fakes come exclusively from the held-out source, balanced vs real_test
        fake_test = collect_image_paths(
            FAKE_SOURCES[held_out_source], label=1, max_samples=n_real_test
        )
    else:
        # Standard 3-way split: pool all active fakes, shuffle, split
        base, rem = divmod(SAMPLES_PER_CLASS, len(train_sources))
        quotas = [base + (1 if i < rem else 0) for i in range(len(train_sources))]
        all_fakes = []
        for key, quota in zip(train_sources, quotas):
            all_fakes += collect_image_paths(FAKE_SOURCES[key], label=1, max_samples=quota)
        random.shuffle(all_fakes)
        n_fake_test = int(len(all_fakes) * TEST_SPLIT)
        n_fake_val  = int(len(all_fakes) * VAL_SPLIT)
        fake_test  = all_fakes[:n_fake_test]
        fake_val   = all_fakes[n_fake_test : n_fake_test + n_fake_val]
        fake_train = all_fakes[n_fake_test + n_fake_val :]

    train_samples = real_train + fake_train
    val_samples   = real_val   + fake_val
    test_samples  = real_test  + fake_test

    random.shuffle(train_samples)
    random.shuffle(val_samples)
    random.shuffle(test_samples)

    sources_str = f"Train fakes: {train_sources or 'none'}"
    if held_out_source:
        sources_str += f"  |  Held-out test fakes: {held_out_source}"
    print(sources_str)
    print(f"Split → Train: {len(train_samples)} | Val: {len(val_samples)} | Test: {len(test_samples)}")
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
