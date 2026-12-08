"""Step 2: Multimodal PyTorch Dataset, leakage-free tabular preprocessing, and robustness transforms.

Key guarantees:
- Recursive `.png` indexing under `--data_dir` without hardcoding subfolders.
- Strict exclusion of leakage columns (`diagnostic`, `biopsed`, `patient_id`, `lesion_id`, `img_id`).
- Fold-isolated `StandardScaler` + median imputation + explicit `'MISSING'` category encoding.
- Training augmentations and reproducible synthetic blur, flash glare, and metadata missingness.
- Fast CPU `--debug` dummy dataset with 16 tensors.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset
from torchvision import transforms

CLASSES: List[str] = ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]
CLASS_TO_IDX: Dict[str, int] = {cls_name: idx for idx, cls_name in enumerate(CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: cls_name for idx, cls_name in enumerate(CLASSES)}

EXCLUDE_COLUMNS = {"diagnostic", "biopsed", "patient_id", "lesion_id", "img_id", "fold"}
DEFAULT_NUMERICAL_COLS = ["age", "diameter_1", "diameter_2", "fitspatrick"]
MISSING_TOKENS = {"", "unk", "unknown", "nan", "none", "null", "na"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def index_image_paths(data_dir: Path | str) -> Dict[str, Path]:
    """Recursively index all `.png` files under `data_dir` into `{filename: full_path}`."""
    root = Path(data_dir)
    lookup: Dict[str, Path] = {}
    if not root.exists():
        return lookup

    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            if fname.lower().endswith(".png"):
                full_path = Path(dirpath) / fname
                # Preserve exact filename and lowercase lookup fallback
                lookup[fname] = full_path
                lookup[fname.lower()] = full_path
    return lookup


@dataclass
class FeatureGroupSpec:
    """Tracks encoded tensor indices for one original metadata column to support exact dropout."""

    name: str
    kind: str  # "num" or "cat"
    value_indices: List[int]
    missing_index: int


class TabularPreprocessor:
    """Leakage-free tabular encoder with explicit `'MISSING'` category and missingness flags."""

    def __init__(self) -> None:
        self.num_cols: List[str] = []
        self.cat_cols: List[str] = []
        self.num_medians: Dict[str, float] = {}
        self.cat_vocab: Dict[str, List[str]] = {}
        self.scaler: Optional[StandardScaler] = None
        self.feature_specs: List[FeatureGroupSpec] = []
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    @staticmethod
    def _clean_categorical(series: pd.Series) -> pd.Series:
        cleaned = series.astype(str).str.strip()
        is_missing = series.isna() | cleaned.str.lower().isin(MISSING_TOKENS)
        return cleaned.where(~is_missing, other="MISSING")

    @staticmethod
    def _clean_numerical(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series, errors="coerce")

    def fit(self, train_df: pd.DataFrame) -> "TabularPreprocessor":
        """Fit medians, categorical vocabularies (with `'MISSING'`), and `StandardScaler` on train fold."""
        candidate_cols = [c for c in train_df.columns if c not in EXCLUDE_COLUMNS]
        self.num_cols = []
        self.cat_cols = []

        for col in candidate_cols:
            if col in DEFAULT_NUMERICAL_COLS or pd.api.types.is_numeric_dtype(train_df[col]):
                if pd.api.types.is_bool_dtype(train_df[col]):
                    self.cat_cols.append(col)
                else:
                    self.num_cols.append(col)
            else:
                self.cat_cols.append(col)

        self.num_medians = {}
        num_matrix_list: List[np.ndarray] = []
        num_missing_list: List[np.ndarray] = []
        for col in self.num_cols:
            vals = self._clean_numerical(train_df[col])
            median = float(vals.median()) if not vals.dropna().empty else 0.0
            self.num_medians[col] = median
            is_miss = vals.isna().to_numpy(dtype=np.float32)
            filled = vals.fillna(median).to_numpy(dtype=np.float32)
            num_matrix_list.append(filled)
            num_missing_list.append(is_miss)

        if self.num_cols:
            raw_num = np.stack(num_matrix_list, axis=1)
            self.scaler = StandardScaler()
            self.scaler.fit(raw_num)
        else:
            self.scaler = None

        self.cat_vocab = {}
        for col in self.cat_cols:
            cleaned = self._clean_categorical(train_df[col])
            unique_vals = sorted([v for v in cleaned.unique().tolist() if v != "MISSING"])
            # Always include explicit 'MISSING' as last token for each categorical attribute
            self.cat_vocab[col] = unique_vals + ["MISSING"]

        self._build_feature_specs()
        self.is_fitted = True
        return self

    def _build_feature_specs(self) -> None:
        self.feature_specs = []
        self.feature_names = []
        cursor = 0

        for col in self.num_cols:
            val_idx = cursor
            miss_idx = cursor + 1
            self.feature_names.extend([col, f"{col}_is_missing"])
            self.feature_specs.append(
                FeatureGroupSpec(
                    name=col,
                    kind="num",
                    value_indices=[val_idx],
                    missing_index=miss_idx,
                )
            )
            cursor += 2

        for col in self.cat_cols:
            vocab = self.cat_vocab[col]
            indices = list(range(cursor, cursor + len(vocab)))
            miss_idx = indices[-1]  # 'MISSING' is always last
            self.feature_names.extend([f"{col}={tok}" for tok in vocab])
            self.feature_specs.append(
                FeatureGroupSpec(
                    name=col,
                    kind="cat",
                    value_indices=indices[:-1],
                    missing_index=miss_idx,
                )
            )
            cursor += len(vocab)

    @property
    def output_dim(self) -> int:
        return len(self.feature_names)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform a DataFrame using parameters fitted strictly on the training fold."""
        if not self.is_fitted:
            raise RuntimeError("TabularPreprocessor must be fitted on training fold before transform().")

        n = len(df)
        out = np.zeros((n, self.output_dim), dtype=np.float32)

        if self.num_cols and self.scaler is not None:
            raw_num_cols: List[np.ndarray] = []
            miss_flags: List[np.ndarray] = []
            for col in self.num_cols:
                vals = self._clean_numerical(df[col]) if col in df.columns else pd.Series([np.nan] * n)
                miss_flags.append(vals.isna().to_numpy(dtype=np.float32))
                raw_num_cols.append(vals.fillna(self.num_medians[col]).to_numpy(dtype=np.float32))
            scaled_num = self.scaler.transform(np.stack(raw_num_cols, axis=1)).astype(np.float32)
            for i, spec in enumerate([s for s in self.feature_specs if s.kind == "num"]):
                out[:, spec.value_indices[0]] = scaled_num[:, i]
                out[:, spec.missing_index] = miss_flags[i]

        cat_specs = [s for s in self.feature_specs if s.kind == "cat"]
        for col, spec in zip(self.cat_cols, cat_specs):
            vocab = self.cat_vocab[col]
            tok_to_offset = {tok: idx for idx, tok in enumerate(vocab)}
            start_col = spec.value_indices[0] if spec.value_indices else spec.missing_index
            cleaned = (
                self._clean_categorical(df[col])
                if col in df.columns
                else pd.Series(["MISSING"] * n)
            )
            for row_i, val in enumerate(cleaned.tolist()):
                offset = tok_to_offset.get(val, tok_to_offset["MISSING"])
                out[row_i, start_col + offset] = 1.0

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    def apply_missingness(
        self,
        tab_tensor: torch.Tensor,
        drop_rate: float = 0.0,
        modality_drop_prob: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Simulate missing metadata features or full tabular modality dropout.

        Args:
            tab_tensor: Tensor of shape `(D,)` or `(B, D)`.
            drop_rate: Probability of dropping each original clinical attribute.
            modality_drop_prob: Probability of dropping ALL metadata for a sample.
            generator: Optional torch.Generator for deterministic stress testing.

        Returns:
            corrupted_tab: Tabular tensor with `'MISSING'` category & `_is_missing` flags updated.
            observed_ratio: Tensor of shape `()` or `(B, 1)` indicating fraction of observed attributes.
        """
        single = tab_tensor.dim() == 1
        x = tab_tensor.unsqueeze(0).clone() if single else tab_tensor.clone()
        bsz = x.shape[0]
        device = x.device
        n_groups = max(len(self.feature_specs), 1)

        if drop_rate > 0.0 or modality_drop_prob > 0.0:
            # Drop mask per sample & per feature group (True = dropped)
            if drop_rate > 0.0:
                rand_vals = torch.rand((bsz, len(self.feature_specs)), generator=generator, device="cpu").to(device)
                drop_matrix = rand_vals < drop_rate
            else:
                drop_matrix = torch.zeros((bsz, len(self.feature_specs)), dtype=torch.bool, device=device)

            if modality_drop_prob > 0.0:
                mod_rand = torch.rand((bsz, 1), generator=generator, device="cpu").to(device)
                mod_drop = mod_rand < modality_drop_prob
                drop_matrix = drop_matrix | mod_drop

            for g_idx, spec in enumerate(self.feature_specs):
                mask = drop_matrix[:, g_idx]
                if not mask.any():
                    continue
                if spec.value_indices:
                    for v_idx in spec.value_indices:
                        x[mask, v_idx] = 0.0
                x[mask, spec.missing_index] = 1.0

        # Compute observed attribute ratio per sample
        missing_count = torch.zeros((bsz, 1), dtype=x.dtype, device=device)
        for spec in self.feature_specs:
            missing_count[:, 0] += (x[:, spec.missing_index] > 0.5).to(x.dtype)
        observed_ratio = 1.0 - (missing_count / float(n_groups))

        if single:
            return x.squeeze(0), observed_ratio.squeeze(0)
        return x, observed_ratio


def apply_gaussian_blur(img: Image.Image, sigma: float = 2.0) -> Image.Image:
    """Apply Gaussian blur to simulate out-of-focus smartphone capture."""
    if sigma <= 0:
        return img
    arr = np.array(img)
    ksize = max(3, int(round(sigma * 4)) | 1)
    blurred = cv2.GaussianBlur(arr, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    return Image.fromarray(blurred)


def apply_flash_glare(
    img: Image.Image,
    intensity: float = 0.75,
    center_xy: Tuple[float, float] = (0.35, 0.35),
    radius: float = 0.35,
) -> Image.Image:
    """Simulate smartphone flash glare and uneven radial illumination."""
    if intensity <= 0:
        return img
    arr = np.array(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(h, 1)
    xx /= max(w, 1)

    cx, cy = center_xy
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    glare_mask = np.exp(-dist2 / (2.0 * (radius ** 2)))[..., None]

    # Combine additive specular glare + slight uneven directional shading
    shading = 0.75 + 0.25 * (1.0 - xx)[..., None]
    corrupted = np.clip(arr * shading + intensity * glare_mask, 0.0, 1.0)
    return Image.fromarray((corrupted * 255.0).astype(np.uint8))


def build_image_transforms(
    img_size: int = 224,
    is_train: bool = True,
    blur_sigma: float = 0.0,
    glare_intensity: float = 0.0,
) -> transforms.Compose:
    """Build train or validation/stress-test torchvision transform pipeline."""
    ops: List[object] = [transforms.Resize((img_size, img_size))]
    if is_train:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=30),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            ]
        )
    else:
        if blur_sigma > 0.0:
            ops.append(transforms.Lambda(lambda im, s=blur_sigma: apply_gaussian_blur(im, sigma=s)))
        if glare_intensity > 0.0:
            ops.append(
                transforms.Lambda(lambda im, g=glare_intensity: apply_flash_glare(im, intensity=g))
            )

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)


class PADUFESMultimodalDataset(Dataset):
    """Multimodal PyTorch Dataset for PAD-UFES-20 smartphone images + clinical metadata."""

    def __init__(
        self,
        df: pd.DataFrame,
        tabular_features: np.ndarray,
        preprocessor: TabularPreprocessor,
        image_lookup: Dict[str, Path],
        img_size: int = 224,
        is_train: bool = True,
        feature_drop_prob: float = 0.0,
        modality_drop_prob: float = 0.0,
        blur_sigma: float = 0.0,
        glare_intensity: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.tabular = torch.from_numpy(tabular_features.astype(np.float32))
        self.preprocessor = preprocessor
        self.image_lookup = image_lookup
        self.img_size = img_size
        self.is_train = is_train
        self.feature_drop_prob = feature_drop_prob
        self.modality_drop_prob = modality_drop_prob
        self.transform = build_image_transforms(
            img_size=img_size,
            is_train=is_train,
            blur_sigma=blur_sigma,
            glare_intensity=glare_intensity,
        )
        self.labels = np.array(
            [CLASS_TO_IDX[str(d).strip()] for d in self.df["diagnostic"].tolist()],
            dtype=np.int64,
        )
        self.eval_generator = None if is_train else torch.Generator().manual_seed(seed)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, img_id: str) -> Path:
        key = str(img_id).strip()
        if key in self.image_lookup:
            return self.image_lookup[key]
        if key.lower() in self.image_lookup:
            return self.image_lookup[key.lower()]
        raise FileNotFoundError(
            f"Image '{key}' not found in indexed image lookup ({len(self.image_lookup)} entries)."
        )

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(row["img_id"])
        with Image.open(img_path) as im:
            rgb_img = im.convert("RGB")
        img_tensor = self.transform(rgb_img)

        tab_vec = self.tabular[idx]
        if self.feature_drop_prob > 0.0 or self.modality_drop_prob > 0.0:
            tab_vec, obs_ratio = self.preprocessor.apply_missingness(
                tab_vec,
                drop_rate=self.feature_drop_prob,
                modality_drop_prob=self.modality_drop_prob,
                generator=self.eval_generator,
            )
        else:
            _, obs_ratio = self.preprocessor.apply_missingness(tab_vec, drop_rate=0.0, modality_drop_prob=0.0)

        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img_tensor, tab_vec, obs_ratio, label


class DebugMultimodalDataset(Dataset):
    """Lightweight CPU-only dummy dataset with 16 tensors for <5s `--debug` verification."""

    def __init__(
        self,
        num_samples: int = 16,
        tab_dim: int = 32,
        img_size: int = 224,
        num_classes: int = len(CLASSES),
        feature_drop_prob: float = 0.0,
        modality_drop_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        rng = torch.Generator().manual_seed(seed)
        self.images = torch.randn((num_samples, 3, img_size, img_size), generator=rng)
        self.tabular = torch.randn((num_samples, tab_dim), generator=rng)
        self.feature_drop_prob = feature_drop_prob
        self.modality_drop_prob = modality_drop_prob
        self.labels = torch.arange(num_samples, dtype=torch.long) % num_classes
        self.num_samples = num_samples
        self.tab_dim = tab_dim

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tab = self.tabular[idx].clone()
        obs_ratio = torch.tensor([1.0], dtype=torch.float32)
        if self.modality_drop_prob > 0.0 and torch.rand(1).item() < self.modality_drop_prob:
            tab.zero_()
            obs_ratio = torch.tensor([0.0], dtype=torch.float32)
        elif self.feature_drop_prob > 0.0:
            keep = (torch.rand(self.tab_dim) >= self.feature_drop_prob).float()
            tab = tab * keep
            obs_ratio = keep.mean().unsqueeze(0)
        return self.images[idx], tab, obs_ratio, self.labels[idx]


def compute_class_weights(labels: Sequence[int], num_classes: int = len(CLASSES)) -> torch.Tensor:
    """Compute inverse class-frequency weights normalized to mean 1.0."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    inv_freq = len(labels) / (float(num_classes) * counts)
    inv_freq = inv_freq / inv_freq.mean()
    return torch.from_numpy(inv_freq.astype(np.float32))
