"""
Step 1 — Dataset utilities
Handles dataset loading, splitting, augmentation, and dataloader creation.

Expected folder structure:
    data/
        healthy/        *.jpg / *.png
        mild_damage/    *.jpg / *.png
        severe_damage/  *.jpg / *.png
        breakage/       *.jpg / *.png

Labels:
    Class               hairfall_risk    healthy_duration_weeks
    healthy             low              52
    mild_damage         medium           26
    severe_damage       high             8
    breakage            high             4
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from typing import Tuple, Dict, List, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ── class definitions ────────────────────────────────────────────────────────
#
# The label schema lives in utils/labels.py (import-light, no torch) so the
# business layer can import it without the deep-learning stack. We re-export
# here for backward compatibility with existing imports.

from ml.labels import (
    CLASS_NAMES, CLASS_TO_IDX, IDX_TO_CLASS, CLASS_DISPLAY,
    RISK_MAP, REQUIRES_DERMATOLOGIST, CONCERN_MAP, DURATION_MAP,
)

IMG_SIZE = 224  # EfficientNet / ResNet standard input

# ── transforms ───────────────────────────────────────────────────────────────

def get_transforms(split: str = "train") -> transforms.Compose:
    """
    Returns torchvision transforms for train / val / test splits.
    Train uses heavy augmentation; val/test use only resize + normalize.
    """
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


# ── dataset class ─────────────────────────────────────────────────────────────

class HairDataset(Dataset):
    """
    PyTorch Dataset for hair microscopy images.

    Args:
        data_dir   : root directory containing class-named subfolders
        split      : 'train', 'val', or 'test'
        transform  : torchvision transform (auto-selected if None)
        csv_path   : optional CSV with columns [path, label] for custom splits
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform=None,
        csv_path: Optional[str] = None,
    ):
        self.data_dir  = Path(data_dir)
        self.split     = split
        self.transform = transform or get_transforms(split)
        self.samples: List[Dict] = []

        if csv_path and Path(csv_path).exists():
            self._load_from_csv(csv_path)
        else:
            self._load_from_folders()

    def _load_from_folders(self):
        """Scan class subfolders and collect (path, label) pairs."""
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        for class_name in CLASS_NAMES:
            folder = self.data_dir / class_name
            if not folder.exists():
                print(f"[WARN] Folder not found: {folder}")
                continue
            for fp in folder.iterdir():
                if fp.suffix.lower() in exts:
                    self.samples.append({
                        "path":     str(fp),
                        "label":    CLASS_TO_IDX[class_name],
                        "class":    class_name,
                        "risk":     RISK_MAP[class_name],
                        "duration": DURATION_MAP[class_name],
                    })

    def _load_from_csv(self, csv_path: str):
        """Load from a CSV with columns: path, label (class name)."""
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            cname = row["label"]
            self.samples.append({
                "path":     row["path"],
                "label":    CLASS_TO_IDX[cname],
                "class":    cname,
                "risk":     RISK_MAP[cname],
                "duration": DURATION_MAP[cname],
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        img = Image.open(s["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return {
            "image":    img,
            "label":    torch.tensor(s["label"],    dtype=torch.long),
            "duration": torch.tensor(s["duration"], dtype=torch.float),
            "path":     s["path"],
            "class":    s["class"],
        }


# ── helper: build train/val/test loaders ──────────────────────────────────────

def build_loaders(
    data_dir: str,
    batch_size: int = 32,
    val_split: float = 0.15,
    test_split: float = 0.15,
    num_workers: int = 4,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Builds stratified train / val / test DataLoaders from a folder tree.

    Returns:
        train_loader, val_loader, test_loader
    """
    from sklearn.model_selection import train_test_split

    full_ds = HairDataset(data_dir, split="train")
    if len(full_ds) == 0:
        raise RuntimeError(
            f"No images found in {data_dir}. "
            "Expected subfolders: healthy, mild_damage, severe_damage, breakage"
        )

    all_paths  = [s["path"]  for s in full_ds.samples]
    all_labels = [s["label"] for s in full_ds.samples]

    # stratified split → train + temp
    tr_paths, tmp_paths, tr_labels, tmp_labels = train_test_split(
        all_paths, all_labels,
        test_size=val_split + test_split,
        stratify=all_labels,
        random_state=seed,
    )
    # stratified split → val + test from temp
    val_ratio = val_split / (val_split + test_split)
    va_paths, te_paths, va_labels, _ = train_test_split(
        tmp_paths, tmp_labels,
        test_size=1 - val_ratio,
        stratify=tmp_labels,
        random_state=seed,
    )

    def _make_ds(paths, labels, split):
        ds = HairDataset(data_dir, split=split)
        ds.samples = [full_ds.samples[all_paths.index(p)] for p in paths]
        return ds

    train_ds = _make_ds(tr_paths, tr_labels, "train")
    val_ds   = _make_ds(va_paths, va_labels, "val")
    test_ds  = _make_ds(te_paths, te_labels, "test")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    print(f"Dataset split — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return train_loader, val_loader, test_loader


# ── class weight computation for imbalanced datasets ─────────────────────────

def compute_class_weights(data_dir: str) -> torch.Tensor:
    """
    Computes inverse-frequency class weights for CrossEntropyLoss.
    Use when dataset is imbalanced across health classes.
    """
    ds     = HairDataset(data_dir, split="train")
    labels = [s["label"] for s in ds.samples]
    counts = np.bincount(labels, minlength=len(CLASS_NAMES)).astype(float)
    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * len(CLASS_NAMES)
    print(f"Class weights: {dict(zip(CLASS_NAMES, weights.round(3)))}")
    return torch.tensor(weights, dtype=torch.float)


# ── quick sanity check ────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    ds = HairDataset(data_dir, split="train")
    print(f"Total samples found: {len(ds)}")
    if len(ds) > 0:
        sample = ds[0]
        print(f"Image shape : {sample['image'].shape}")
        print(f"Label       : {sample['label']} ({sample['class']})")
        print(f"Duration    : {sample['duration']} weeks")
