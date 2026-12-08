"""Step 4: 5-fold training pipeline with checkpointing, imbalance handling, and CSV logging.

Supports both full Kaggle GPU training and `<5s` CPU `--debug` verification.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Allow running both `python src/train.py` and `python -m src.train`
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import (  # noqa: E402
    CLASSES,
    CLASS_TO_IDX,
    DebugMultimodalDataset,
    PADUFESMultimodalDataset,
    TabularPreprocessor,
    compute_class_weights,
    index_image_paths,
)
from model import create_model  # noqa: E402


def set_seed(seed: int = 42) -> None:
    """Fix seeds across Python, NumPy, and PyTorch (CPU & CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class WeightedFocalLoss(nn.Module):
    """Class-balanced Focal Loss for imbalanced multi-class skin lesion classification."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0) -> None:
        super().__init__()
        self.register_buffer("alpha", alpha if alpha is not None else torch.ones(len(CLASSES)))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        alpha_t = self.alpha.to(logits.device)[targets]
        focal_loss = alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def compute_classification_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
) -> Dict[str, float]:
    """Compute Balanced Accuracy, Macro F1, Weighted F1, and Macro OvR AUC-ROC."""
    y_pred = np.argmax(y_probs, axis=1)
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Macro OvR AUC-ROC (requires >= 2 classes present; handles partial debug sets gracefully)
    present_classes = np.unique(y_true)
    if len(present_classes) == y_probs.shape[1]:
        try:
            macro_auc = float(roc_auc_score(y_true, y_probs, multi_class="ovr", average="macro"))
        except ValueError:
            macro_auc = float("nan")
    elif len(present_classes) >= 2:
        aucs = []
        for cls_idx in present_classes:
            binary_true = (y_true == cls_idx).astype(np.int64)
            if binary_true.sum() > 0 and binary_true.sum() < len(binary_true):
                aucs.append(float(roc_auc_score(binary_true, y_probs[:, cls_idx])))
        macro_auc = float(np.mean(aucs)) if aucs else float("nan")
    else:
        macro_auc = float("nan")

    return {
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_auc_roc": macro_auc,
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
    use_tqdm: bool = False,
) -> float:
    """Run one training epoch and return average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    iterator = tqdm(loader, desc="Train", leave=False) if use_tqdm else loader
    for imgs, tabs, obs_ratios, labels in iterator:
        imgs = imgs.to(device, non_blocking=True)
        tabs = tabs.to(device, non_blocking=True)
        obs_ratios = obs_ratios.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        if scaler is not None and device.type == "cuda":
            with torch.amp.autocast("cuda"):
                logits = model(imgs, tabs, obs_ratios)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(imgs, tabs, obs_ratios)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        bsz = imgs.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate model on a validation/test DataLoader."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    for imgs, tabs, obs_ratios, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        tabs = tabs.to(device, non_blocking=True)
        obs_ratios = obs_ratios.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(imgs, tabs, obs_ratios)
        loss = criterion(logits, labels)
        probs = F.softmax(logits, dim=-1)

        bsz = imgs.size(0)
        total_loss += float(loss.item()) * bsz
        total_samples += bsz
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    y_probs = np.concatenate(all_probs, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    metrics = compute_classification_metrics(y_true, y_probs)
    return total_loss / max(total_samples, 1), metrics


def build_fold_dataloaders(
    folds_df: pd.DataFrame,
    fold: int,
    image_lookup: Dict[str, Path],
    img_size: int,
    batch_size: int,
    num_workers: int,
    feature_drop_prob: float,
    modality_drop_prob: float,
    seed: int,
) -> Tuple[DataLoader, DataLoader, TabularPreprocessor, torch.Tensor]:
    """Build leakage-free train and validation DataLoaders for a single fold."""
    train_df = folds_df[folds_df["fold"] != fold].reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == fold].reset_index(drop=True)

    # Double-check zero patient overlap
    overlap = set(train_df["patient_id"]).intersection(set(val_df["patient_id"]))
    if overlap:
        raise RuntimeError(f"Patient leakage detected in fold {fold}: {len(overlap)} shared patients.")

    preprocessor = TabularPreprocessor()
    x_tab_train = preprocessor.fit_transform(train_df)
    x_tab_val = preprocessor.transform(val_df)

    train_ds = PADUFESMultimodalDataset(
        df=train_df,
        tabular_features=x_tab_train,
        preprocessor=preprocessor,
        image_lookup=image_lookup,
        img_size=img_size,
        is_train=True,
        feature_drop_prob=feature_drop_prob,
        modality_drop_prob=modality_drop_prob,
        seed=seed,
    )
    val_ds = PADUFESMultimodalDataset(
        df=val_df,
        tabular_features=x_tab_val,
        preprocessor=preprocessor,
        image_lookup=image_lookup,
        img_size=img_size,
        is_train=False,
        feature_drop_prob=0.0,
        modality_drop_prob=0.0,
        seed=seed,
    )

    class_weights = compute_class_weights(train_ds.labels, num_classes=len(CLASSES))

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, preprocessor, class_weights


def run_training(args: argparse.Namespace) -> Path:
    """Execute training across requested folds and write logs, checkpoints, and CV summary."""
    start_time = time.perf_counter()
    set_seed(args.seed)

    if args.debug:
        device = torch.device("cpu")
        args.epochs = 1
        args.folds = [0]
        args.batch_size = 8
        args.num_workers = 0
        pretrained = False
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        pretrained = not args.no_pretrained

    run_name = args.run_name or (
        f"{args.model}_{args.backbone}" if args.model == "edgeskinnet" else args.model
    )
    if args.debug and not args.run_name:
        run_name = f"debug_{run_name}"

    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    folds_df: Optional[pd.DataFrame] = None
    image_lookup: Dict[str, Path] = {}
    if not args.debug:
        if not Path(args.folds_csv).exists():
            raise FileNotFoundError(
                f"Folds CSV not found at {args.folds_csv}. Run `python src/prepare_data.py` first."
            )
        folds_df = pd.read_csv(args.folds_csv)
        image_lookup = index_image_paths(args.data_dir)
        if not image_lookup:
            raise FileNotFoundError(f"No .png images indexed under --data_dir={args.data_dir}")

    summary_rows: List[Dict[str, object]] = []

    for fold in args.folds:
        set_seed(args.seed + fold)
        preprocessor: Optional[TabularPreprocessor] = None

        if args.debug:
            train_ds = DebugMultimodalDataset(
                num_samples=16,
                tab_dim=32,
                img_size=args.img_size,
                feature_drop_prob=args.feature_drop_prob,
                modality_drop_prob=args.modality_drop_prob,
                seed=args.seed + fold,
            )
            val_ds = DebugMultimodalDataset(
                num_samples=16,
                tab_dim=32,
                img_size=args.img_size,
                feature_drop_prob=0.0,
                modality_drop_prob=0.0,
                seed=args.seed + 100 + fold,
            )
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            tab_dim = train_ds.tab_dim
            class_weights = compute_class_weights(train_ds.labels.numpy(), num_classes=len(CLASSES))
        else:
            assert folds_df is not None
            train_loader, val_loader, preprocessor, class_weights = build_fold_dataloaders(
                folds_df=folds_df,
                fold=fold,
                image_lookup=image_lookup,
                img_size=args.img_size,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                feature_drop_prob=args.feature_drop_prob,
                modality_drop_prob=args.modality_drop_prob,
                seed=args.seed,
            )
            tab_dim = preprocessor.output_dim

        model = create_model(
            model_name=args.model,
            tab_dim=tab_dim,
            num_classes=len(CLASSES),
            pretrained=pretrained,
            backbone_name=args.backbone,
            use_fain=args.use_fain,
            use_tabular=args.use_tabular,
            use_cross_modal_gating=args.use_cross_modal_gating,
        ).to(device)

        if args.loss == "focal":
            criterion: nn.Module = WeightedFocalLoss(alpha=class_weights, gamma=args.focal_gamma).to(device)
        else:
            criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
        grad_scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

        best_score = -1.0
        best_metrics: Dict[str, float] = {}
        history_rows: List[Dict[str, float]] = []

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                scaler=grad_scaler,
                use_tqdm=not args.debug,
            )
            scheduler.step()
            val_loss, val_metrics = evaluate_loader(model=model, loader=val_loader, criterion=criterion, device=device)

            row = {
                "fold": fold,
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "balanced_accuracy": round(val_metrics["balanced_accuracy"], 5),
                "macro_f1": round(val_metrics["macro_f1"], 5),
                "weighted_f1": round(val_metrics["weighted_f1"], 5),
                "macro_auc_roc": round(val_metrics["macro_auc_roc"], 5)
                if not np.isnan(val_metrics["macro_auc_roc"])
                else float("nan"),
            }
            history_rows.append(row)

            # Selection score prioritizes Macro F1 & Balanced Accuracy
            score = 0.5 * val_metrics["macro_f1"] + 0.5 * val_metrics["balanced_accuracy"]
            if score >= best_score:
                best_score = score
                best_metrics = dict(val_metrics)
                best_metrics["best_epoch"] = epoch
                ckpt_path = run_dir / f"fold_{fold}_best.pt"
                torch.save(
                    {
                        "fold": fold,
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "model_config": {
                            "model": args.model,
                            "backbone": args.backbone,
                            "tab_dim": tab_dim,
                            "num_classes": len(CLASSES),
                            "use_fain": args.use_fain,
                            "use_tabular": args.use_tabular,
                            "use_cross_modal_gating": args.use_cross_modal_gating,
                        },
                        "metrics": val_metrics,
                        "preprocessor": preprocessor,
                    },
                    ckpt_path,
                )

            print(
                f"[Fold {fold} | Epoch {epoch}/{args.epochs}] "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"bal_acc={val_metrics['balanced_accuracy']:.4f} "
                f"macro_f1={val_metrics['macro_f1']:.4f} "
                f"weighted_f1={val_metrics['weighted_f1']:.4f} "
                f"auc={val_metrics['macro_auc_roc']:.4f}"
            )

        pd.DataFrame(history_rows).to_csv(run_dir / f"fold_{fold}_history.csv", index=False)
        summary_rows.append({"fold": fold, **best_metrics})

    summary_df = pd.DataFrame(summary_rows)
    metric_cols = ["balanced_accuracy", "macro_f1", "weighted_f1", "macro_auc_roc"]
    mean_row = {"fold": "mean", **{c: summary_df[c].mean() for c in metric_cols}}
    std_row = {"fold": "std", **{c: summary_df[c].std(ddof=0) for c in metric_cols}}
    summary_out = pd.concat([summary_df, pd.DataFrame([mean_row, std_row])], ignore_index=True)
    summary_out.to_csv(run_dir / "cv_summary.csv", index=False)

    elapsed = time.perf_counter() - start_time
    print(f"[train] Finished in {elapsed:.2f}s on {device}. Summary saved to {run_dir / 'cv_summary.csv'}")
    return run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EdgeSkinNet or baseline on PAD-UFES-20")
    parser.add_argument("--folds_csv", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--data_dir", type=Path, default=Path("/kaggle/input/skin-cancer"))
    parser.add_argument("--output_dir", type=Path, default=Path("results"))
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default="edgeskinnet",
        choices=["edgeskinnet", "mobilenetv3", "efficientnet_b0", "resnet50", "densenet201"],
    )
    parser.add_argument("--backbone", type=str, default="edgenext_xx_small")
    parser.add_argument("--loss", type=str, default="focal", choices=["ce", "focal"])
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--feature_drop_prob", type=float, default=0.3)
    parser.add_argument("--modality_drop_prob", type=float, default=0.15)
    parser.add_argument("--no_fain", dest="use_fain", action="store_false")
    parser.add_argument("--no_tabular", dest="use_tabular", action="store_false")
    parser.add_argument("--no_cross_modal_gating", dest="use_cross_modal_gating", action="store_false")
    parser.set_defaults(use_fain=True, use_tabular=True, use_cross_modal_gating=True)
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--debug", action="store_true", help="CPU 16-tensor 1-epoch verification (<5s)")
    return parser.parse_args()


if __name__ == "__main__":
    run_training(parse_args())
