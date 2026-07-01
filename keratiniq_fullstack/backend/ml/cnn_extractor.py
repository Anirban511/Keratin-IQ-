"""
Step 3 — CNN Feature Extractor
Uses EfficientNet-B3 (default) or ResNet-50 via the timm library.
Supports two modes:
  1. feature_extractor  : returns raw embedding vector (no classification head)
  2. classifier         : full fine-tuned model for health class prediction

Training:
  - Phase 1 : freeze backbone, train head only (5 epochs)
  - Phase 2 : unfreeze all, fine-tune at lower LR (20 epochs)
  - Cosine LR scheduler with warm restarts
  - Mixup augmentation to reduce overfitting on small datasets
"""

import os
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm

# project imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from ml.dataset import CLASS_NAMES, build_loaders, compute_class_weights

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── model definition ──────────────────────────────────────────────────────────

class HairCNN(nn.Module):
    """
    Wrapper around a timm backbone that exposes:
      - forward()          : class logits  (for training)
      - extract_features() : embedding vector before classification head

    Args:
        backbone : timm model name (efficientnet_b3 or resnet50)
        n_classes: number of output classes
        dropout  : dropout rate before classifier head
    """

    BACKBONE_DIMS = {
        "efficientnet_b3": 1536,
        "efficientnet_b0": 1280,
        "resnet50":        2048,
        "resnet34":         512,
    }

    def __init__(
        self,
        backbone: str = "efficientnet_b3",
        n_classes: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.feat_dim      = self.BACKBONE_DIMS.get(backbone, 1536)

        # Load pretrained backbone; remove its classification head
        self.backbone = timm.create_model(backbone, pretrained=True, num_classes=0)

        # Custom classification head
        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(self.feat_dim, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(512, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw class logits."""
        feats = self.backbone(x)
        return self.head(feats)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Returns backbone embedding vector (no head). Shape: (B, feat_dim)."""
        with torch.no_grad():
            feats = self.backbone(x)
        return feats

    def freeze_backbone(self):
        """Freeze all backbone parameters; only head trains."""
        for p in self.backbone.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze all parameters for full fine-tuning."""
        for p in self.backbone.parameters():
            p.requires_grad = True


# ── mixup augmentation ────────────────────────────────────────────────────────

def mixup_data(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.4):
    """Applies Mixup to a batch. Returns mixed inputs, two label tensors, lambda."""
    if alpha > 0:
        lam = float(np.random.beta(alpha, alpha))
    else:
        lam = 1.0
    idx     = torch.randperm(x.size(0), device=x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ── training loop ─────────────────────────────────────────────────────────────

def train_one_epoch(
    model: HairCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    use_mixup: bool = True,
) -> Dict[str, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        imgs   = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        optimizer.zero_grad()

        if use_mixup:
            imgs, y_a, y_b, lam = mixup_data(imgs, labels)
            logits = model(imgs)
            loss   = mixup_criterion(criterion, logits, y_a, y_b, lam)
        else:
            logits = model(imgs)
            loss   = criterion(logits, labels)

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

    return {
        "loss":     total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
    }


@torch.no_grad()
def evaluate(
    model: HairCNN,
    loader: DataLoader,
    criterion: nn.Module,
) -> Dict[str, float]:
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_probs, all_labels = [], []

    for batch in loader:
        imgs   = batch["image"].to(DEVICE)
        labels = batch["label"].to(DEVICE)

        logits = model(imgs)
        loss   = criterion(logits, labels)

        total_loss += loss.item() * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += imgs.size(0)

        probs = F.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.extend(labels.cpu().numpy())

    all_probs  = np.vstack(all_probs)
    all_labels = np.array(all_labels)

    # macro ROC-AUC
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(all_labels, all_probs, multi_class="ovr", average="macro"))
    except Exception:
        auc = 0.0

    return {
        "loss":     total_loss / max(total, 1),
        "accuracy": correct / max(total, 1),
        "roc_auc":  auc,
    }


# ── full training pipeline ────────────────────────────────────────────────────

def train_cnn(
    data_dir: str,
    save_dir: str = "models",
    backbone: str = "efficientnet_b3",
    batch_size: int = 32,
    phase1_epochs: int = 5,
    phase2_epochs: int = 20,
    lr_head: float = 1e-3,
    lr_finetune: float = 3e-5,
    seed: int = 42,
) -> HairCNN:
    """
    Two-phase transfer learning:
      Phase 1: Train head only (backbone frozen)
      Phase 2: Fine-tune entire model at lower LR

    Args:
        data_dir      : path to image folder tree
        save_dir      : where to save model weights + training history
        backbone      : timm model name
        batch_size    : images per batch
        phase1_epochs : epochs with frozen backbone
        phase2_epochs : epochs with full fine-tuning
        lr_head       : learning rate for head-only phase
        lr_finetune   : lower learning rate for fine-tuning phase
        seed          : random seed for reproducibility

    Returns:
        Trained HairCNN model (on CPU, ready for inference)
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = build_loaders(
        data_dir, batch_size=batch_size
    )

    model = HairCNN(backbone=backbone, n_classes=len(CLASS_NAMES)).to(DEVICE)

    class_weights = compute_class_weights(data_dir).to(DEVICE)
    criterion     = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)

    history = {"phase1": [], "phase2": []}

    # ── Phase 1: head only ────────────────────────────────────────────────────
    print(f"\n[Phase 1] Training head ({phase1_epochs} epochs) on {DEVICE}")
    model.freeze_backbone()
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr_head, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=phase1_epochs
    )

    best_val_auc = 0.0
    for epoch in range(1, phase1_epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, use_mixup=False)
        va = evaluate(model, val_loader, criterion)
        scheduler.step()
        row = {"epoch": epoch, "phase": 1, **tr, "val_loss": va["loss"],
               "val_accuracy": va["accuracy"], "val_roc_auc": va["roc_auc"]}
        history["phase1"].append(row)
        print(f"  Epoch {epoch:02d} | "
              f"train_loss={tr['loss']:.4f} acc={tr['accuracy']:.3f} | "
              f"val_acc={va['accuracy']:.3f} AUC={va['roc_auc']:.4f}")
        if va["roc_auc"] > best_val_auc:
            best_val_auc = va["roc_auc"]
            torch.save(model.state_dict(), f"{save_dir}/cnn_best_phase1.pth")

    # ── Phase 2: full fine-tune ───────────────────────────────────────────────
    print(f"\n[Phase 2] Fine-tuning all layers ({phase2_epochs} epochs)")
    model.unfreeze_backbone()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr_finetune, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=phase2_epochs // 2, T_mult=1, eta_min=1e-7
    )

    best_val_auc = 0.0
    for epoch in range(1, phase2_epochs + 1):
        tr = train_one_epoch(model, train_loader, optimizer, criterion, use_mixup=True)
        va = evaluate(model, val_loader, criterion)
        scheduler.step()
        row = {"epoch": epoch, "phase": 2, **tr, "val_loss": va["loss"],
               "val_accuracy": va["accuracy"], "val_roc_auc": va["roc_auc"]}
        history["phase2"].append(row)
        print(f"  Epoch {epoch:02d} | "
              f"train_loss={tr['loss']:.4f} acc={tr['accuracy']:.3f} | "
              f"val_acc={va['accuracy']:.3f} AUC={va['roc_auc']:.4f}")
        if va["roc_auc"] > best_val_auc:
            best_val_auc = va["roc_auc"]
            torch.save(model.state_dict(), f"{save_dir}/cnn_best.pth")
            print(f"  ✓ Saved best model (AUC={best_val_auc:.4f})")

    # Save training history
    with open(f"{save_dir}/cnn_history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val AUC: {best_val_auc:.4f}")

    # Load best weights before returning
    model.load_state_dict(torch.load(f"{save_dir}/cnn_best.pth", map_location="cpu"))
    model.eval()
    return model


# ── batch feature extraction ──────────────────────────────────────────────────

@torch.no_grad()
def extract_cnn_features_batch(
    model: HairCNN,
    loader: DataLoader,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extracts CNN embedding vectors for all images in a DataLoader.

    Returns:
        features : (N, feat_dim) float32 numpy array
        labels   : (N,) int numpy array
    """
    model.eval()
    model.to(DEVICE)
    all_feats, all_labels = [], []

    for batch in loader:
        imgs   = batch["image"].to(DEVICE)
        labels = batch["label"].numpy()
        feats  = model.extract_features(imgs).cpu().numpy()
        all_feats.append(feats)
        all_labels.append(labels)

    return np.vstack(all_feats), np.concatenate(all_labels)


@torch.no_grad()
def extract_cnn_features_single(model: HairCNN, img_tensor: torch.Tensor) -> np.ndarray:
    """
    Extract features for a single preprocessed image tensor.
    img_tensor: (1, 3, 224, 224) or (3, 224, 224)
    Returns: (feat_dim,) numpy array
    """
    model.eval()
    model.to(DEVICE)
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    feats = model.extract_features(img_tensor.to(DEVICE))
    return feats.squeeze(0).cpu().numpy()


# ── model loading utility ─────────────────────────────────────────────────────

def load_cnn_model(
    weights_path: str,
    backbone: str = "efficientnet_b3",
    n_classes: int = 4,
) -> HairCNN:
    """Loads a saved HairCNN from a .pth weights file."""
    model = HairCNN(backbone=backbone, n_classes=n_classes)
    model.load_state_dict(
        torch.load(weights_path, map_location="cpu")
    )
    model.eval()
    return model


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    train_cnn(data_dir=data_dir, save_dir="models")
