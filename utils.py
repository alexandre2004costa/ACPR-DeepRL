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

REAL_DIR         = os.path.join(DATA_DIR, "wiki_facezoom_train")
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


def _resolve_per_source(arg, valid_keys, name):
    """Normalize int/dict/None into {key: count_or_None} over all valid_keys."""
    if arg is None:
        return {k: None for k in valid_keys}
    if isinstance(arg, int):
        return {k: arg for k in valid_keys}
    if isinstance(arg, dict):
        bad = set(arg) - set(valid_keys)
        if bad:
            raise ValueError(f"Unknown keys in {name}: {bad}. Valid: {list(valid_keys)}")
        return {k: arg.get(k) for k in valid_keys}
    raise TypeError(f"{name} must be int, dict, or None")


def _split_pool(imgs, in_tv, in_te, tv_count, te_count, test_split, val_split):
    """
    Slice a shuffled image pool into disjoint (train, val, test) lists.
    Test slice is taken first; train+val from the remainder.
    """
    n_total = len(imgs)

    if not in_te:
        n_te = 0
    elif te_count is not None:
        n_te = min(te_count, n_total)
    elif in_tv:
        n_te = int(n_total * test_split)
    else:
        n_te = n_total  # held-out source with no explicit count → all available

    test_k = imgs[:n_te]
    rest = imgs[n_te:]

    if not in_tv:
        n_tv = 0
    elif tv_count is not None:
        n_tv = min(tv_count, len(rest))
    else:
        n_tv = len(rest)

    tv_imgs = rest[:n_tv]
    n_va = int(n_tv * val_split)
    val_k = tv_imgs[:n_va]
    train_k = tv_imgs[n_va:]
    return train_k, val_k, test_k


def build_sample_custom(
    train_sources=None,
    samples_per_source=None,
    test_samples_per_source=None,
    real_samples=None,
    test_real_samples=None,
    test_split=0.15,
    val_split=0.15,
    test_sources=None,
):
    """
    Flexible loader for ablation and generalization experiments.

    Train/val pool and test pool are sized INDEPENDENTLY per source. Within a
    source the two pools are disjoint by construction (test slice is drawn
    first, train+val from the remaining images), so there is no leakage.

    train_sources             : list of FAKE_SOURCES keys for training+val.
                                None = all keys; [] = real-only training.
    samples_per_source        : int OR dict {key: int}. Train+val pool size
                                per training source. None = use all available
                                (after the test slice is removed).
    test_samples_per_source   : int OR dict {key: int}. Test pool size per
                                source listed in test_sources. None defaults
                                to: int(total*test_split) for in-train sources,
                                all-available for held-out sources.
    real_samples              : int. Train+val real pool. None = use all
                                (after test slice).
    test_real_samples         : int. Test real pool. None = int(total*test_split).
    test_sources              : list of keys that must appear in test.
                                None = all keys (every fake class in test).
    """
    valid = list(FAKE_SOURCES)
    valid_set = set(valid)

    if train_sources is None:
        train_sources = list(valid)
    train_sources = list(train_sources)
    unknown = set(train_sources) - valid_set
    if unknown:
        raise ValueError(f"Unknown train_sources {unknown}. Valid: {valid}")

    if test_sources is None:
        test_sources = list(valid)
    test_sources = list(test_sources)
    unknown = set(test_sources) - valid_set
    if unknown:
        raise ValueError(f"Unknown test_sources {unknown}. Valid: {valid}")

    tv_per = _resolve_per_source(samples_per_source,      valid, "samples_per_source")
    te_per = _resolve_per_source(test_samples_per_source, valid, "test_samples_per_source")

    # ── Real images: independent train+val and test counts ─────────────────
    real_all = collect_image_paths(REAL_DIR, label=0, max_samples=None)
    random.shuffle(real_all)
    real_train, real_val, real_test = _split_pool(
        real_all,
        in_tv=True, in_te=True,
        tv_count=real_samples, te_count=test_real_samples,
        test_split=test_split, val_split=val_split,
    )

    # ── Fake sources ───────────────────────────────────────────────────────
    fake_train, fake_val, fake_test = [], [], []
    breakdown = []  # (key, role, n_train, n_val, n_test)

    # Iterate all valid keys (so order is stable) but only touch ones we need.
    for key in valid:
        in_tv = key in train_sources
        in_te = key in test_sources
        if not in_tv and not in_te:
            continue
        imgs = collect_image_paths(FAKE_SOURCES[key], label=1, max_samples=None)
        random.shuffle(imgs)
        train_k, val_k, test_k = _split_pool(
            imgs,
            in_tv=in_tv, in_te=in_te,
            tv_count=tv_per[key] if in_tv else None,
            te_count=te_per[key] if in_te else None,
            test_split=test_split, val_split=val_split,
        )
        fake_train += train_k
        fake_val   += val_k
        fake_test  += test_k
        if in_tv and in_te:
            role = "train"
        elif in_tv:
            role = "train-only"
        else:
            role = "held-out"
        breakdown.append((key, role, len(train_k), len(val_k), len(test_k)))

    train_samples = real_train + fake_train
    val_samples   = real_val   + fake_val
    test_samples  = real_test  + fake_test

    random.shuffle(train_samples)
    random.shuffle(val_samples)
    random.shuffle(test_samples)

    # ── Display the chosen division ────────────────────────────────────────
    width = 64
    print("=" * width)
    print("Dataset composition")
    print("-" * width)
    print(f"  {'real':<11s} {'(real)':<12s} train={len(real_train):>6d}  val={len(real_val):>6d}  test={len(real_test):>6d}")
    for key, role, n_tr, n_va, n_te in breakdown:
        print(f"  {key:<11s} ({role:<10s}) train={n_tr:>6d}  val={n_va:>6d}  test={n_te:>6d}")
    print("-" * width)
    print(f"  {'TOTAL':<11s} {'':<12s} train={len(train_samples):>6d}  val={len(val_samples):>6d}  test={len(test_samples):>6d}")
    print("=" * width)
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
