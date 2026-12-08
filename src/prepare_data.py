"""Step 1: Exploratory Data Analysis (EDA) and leakage-free 5-fold splitting for PAD-UFES-20.

Generates `data/folds.csv` using `StratifiedGroupKFold(n_splits=5)` grouped by `patient_id`
and stratified by `diagnostic`, ensuring zero patient overlap between train and validation folds.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

CLASSES: List[str] = ["ACK", "BCC", "MEL", "NEV", "SEK", "SCC"]
LEAKAGE_COLUMNS: List[str] = ["diagnostic", "biopsed", "patient_id", "lesion_id", "img_id"]
MISSING_TOKENS = {"", "unk", "unknown", "nan", "none", "null", "na"}


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)


def generate_synthetic_metadata(num_patients: int = 20, seed: int = 42) -> pd.DataFrame:
    """Create synthetic PAD-UFES-20-schema metadata for `--debug` runs without local CSV."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, object]] = []
    regions = ["FACE", "ARM", "BACK", "CHEST", "FOREARM", "NECK", "HAND", "NOSE"]
    backgrounds = ["POMERANIA", "GERMANY", "ITALY", "PORTUGAL", "BRAZIL", "UNK"]
    bool_choices = ["True", "False", "UNK"]

    # Ensure each class has at least 5 distinct patients for 5-fold StratifiedGroupKFold
    patient_classes = [CLASSES[i % len(CLASSES)] for i in range(max(num_patients, len(CLASSES) * 5))]
    for p_idx, diag in enumerate(patient_classes):
        patient_id = f"PAT_{1000 + p_idx}"
        n_lesions = int(rng.integers(1, 3))
        for l_idx in range(n_lesions):
            lesion_id = int(100 + p_idx * 10 + l_idx)
            img_id = f"{patient_id}_{lesion_id}_{int(rng.integers(100, 999))}.png"
            rows.append(
                {
                    "patient_id": patient_id,
                    "lesion_id": lesion_id,
                    "smoke": rng.choice(bool_choices, p=[0.2, 0.5, 0.3]),
                    "drink": rng.choice(bool_choices, p=[0.25, 0.45, 0.3]),
                    "background_father": rng.choice(backgrounds),
                    "background_mother": rng.choice(backgrounds),
                    "age": int(rng.integers(25, 88)),
                    "pesticide": rng.choice(bool_choices, p=[0.3, 0.4, 0.3]),
                    "gender": rng.choice(["MALE", "FEMALE", "UNK"], p=[0.45, 0.45, 0.1]),
                    "skin_cancer_history": rng.choice(bool_choices, p=[0.3, 0.4, 0.3]),
                    "cancer_history": rng.choice(bool_choices, p=[0.35, 0.35, 0.3]),
                    "has_piped_water": rng.choice(bool_choices, p=[0.6, 0.1, 0.3]),
                    "has_sewage_system": rng.choice(bool_choices, p=[0.55, 0.15, 0.3]),
                    "fitspatrick": float(rng.choice([1.0, 2.0, 3.0, 4.0, np.nan])),
                    "region": rng.choice(regions),
                    "diameter_1": float(np.round(rng.uniform(3.0, 22.0), 1)) if rng.random() > 0.25 else np.nan,
                    "diameter_2": float(np.round(rng.uniform(2.5, 18.0), 1)) if rng.random() > 0.25 else np.nan,
                    "diagnostic": diag,
                    "itch": rng.choice(bool_choices, p=[0.4, 0.4, 0.2]),
                    "grew": rng.choice(bool_choices, p=[0.35, 0.45, 0.2]),
                    "hurt": rng.choice(bool_choices, p=[0.2, 0.6, 0.2]),
                    "changed": rng.choice(bool_choices, p=[0.3, 0.5, 0.2]),
                    "bleed": rng.choice(bool_choices, p=[0.25, 0.55, 0.2]),
                    "elevation": rng.choice(bool_choices, p=[0.45, 0.35, 0.2]),
                    "img_id": img_id,
                    "biopsed": diag in {"BCC", "MEL", "SCC"},
                }
            )
    return pd.DataFrame(rows)


def compute_missingness_report(df: pd.DataFrame) -> pd.DataFrame:
    """Compute missingness rate per column, treating NaN and `'UNK'`-like tokens as missing."""
    records = []
    n_total = len(df)
    for col in df.columns:
        series = df[col]
        is_na = series.isna()
        is_token = series.astype(str).str.strip().str.lower().isin(MISSING_TOKENS)
        n_missing = int((is_na | is_token).sum())
        records.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "n_missing": n_missing,
                "missing_pct": round(100.0 * n_missing / max(n_total, 1), 2),
                "n_unique": int(series.nunique(dropna=True)),
                "excluded_from_features": col in LEAKAGE_COLUMNS,
            }
        )
    return pd.DataFrame(records)


def create_stratified_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign leakage-free fold indices grouped by `patient_id` and stratified by `diagnostic`."""
    required_cols = {"patient_id", "diagnostic", "img_id"}
    missing_req = required_cols - set(df.columns)
    if missing_req:
        raise ValueError(f"Metadata CSV is missing required columns: {sorted(missing_req)}")

    clean_df = df.copy()
    clean_df["diagnostic"] = clean_df["diagnostic"].astype(str).str.strip()
    clean_df["patient_id"] = clean_df["patient_id"].astype(str).str.strip()
    clean_df["img_id"] = clean_df["img_id"].astype(str).str.strip()

    unknown_classes = set(clean_df["diagnostic"].unique()) - set(CLASSES)
    if unknown_classes:
        raise ValueError(f"Unexpected diagnostic classes found: {sorted(unknown_classes)}")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clean_df["fold"] = -1

    y = clean_df["diagnostic"].values
    groups = clean_df["patient_id"].values
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(clean_df, y, groups)):
        clean_df.iloc[val_idx, clean_df.columns.get_loc("fold")] = fold_idx

    if (clean_df["fold"] < 0).any():
        raise RuntimeError("Some samples were not assigned to any fold.")

    # Strict verification: no patient_id can exist in more than 1 fold
    patient_fold_counts = clean_df.groupby("patient_id")["fold"].nunique()
    leaked_patients = patient_fold_counts[patient_fold_counts > 1]
    if not leaked_patients.empty:
        raise RuntimeError(
            f"Patient leakage detected across folds for {len(leaked_patients)} patients."
        )

    return clean_df


def run_eda_and_split(
    metadata_path: Path,
    output_path: Path,
    eda_dir: Path,
    n_splits: int = 5,
    seed: int = 42,
    debug: bool = False,
) -> pd.DataFrame:
    """Run EDA, create 5-fold StratifiedGroupKFold splits, and persist outputs."""
    set_seed(seed)
    eda_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if metadata_path.exists():
        df = pd.read_csv(metadata_path)
        source_mode = f"file:{metadata_path}"
    elif debug:
        df = generate_synthetic_metadata(num_patients=30, seed=seed)
        source_mode = "synthetic_debug"
    else:
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. Place PAD-UFES-20 metadata.csv there or pass --debug."
        )

    folds_df = create_stratified_group_folds(df, n_splits=n_splits, seed=seed)
    folds_df.to_csv(output_path, index=False)

    missing_df = compute_missingness_report(folds_df.drop(columns=["fold"]))
    missing_df.to_csv(eda_dir / "missingness_report.csv", index=False)

    fold_class_dist = pd.crosstab(folds_df["fold"], folds_df["diagnostic"], margins=True)
    fold_class_dist.to_csv(eda_dir / "class_distribution_per_fold.csv")

    fold_patient_counts = folds_df.groupby("fold")["patient_id"].nunique().to_dict()
    class_counts = folds_df["diagnostic"].value_counts().to_dict()

    summary = {
        "source": source_mode,
        "n_samples": int(len(folds_df)),
        "n_unique_patients": int(folds_df["patient_id"].nunique()),
        "n_unique_lesions": int(folds_df["lesion_id"].nunique()) if "lesion_id" in folds_df.columns else None,
        "n_splits": int(n_splits),
        "seed": int(seed),
        "zero_patient_overlap_verified": True,
        "class_counts": {k: int(v) for k, v in class_counts.items()},
        "patients_per_fold": {str(k): int(v) for k, v in fold_patient_counts.items()},
        "output_folds_csv": str(output_path),
    }
    with open(eda_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[prepare_data] Source: {source_mode}")
    print(
        f"[prepare_data] Samples: {summary['n_samples']} | "
        f"Unique patients: {summary['n_unique_patients']} | "
        f"Zero patient leakage verified."
    )
    print("[prepare_data] Class distribution per fold:")
    print(fold_class_dist)
    print(f"[prepare_data] Saved folds to {output_path} and EDA reports to {eda_dir}")
    return folds_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PAD-UFES-20 EDA & StratifiedGroupKFold split")
    parser.add_argument("--metadata_path", type=Path, default=Path("data/metadata.csv"))
    parser.add_argument("--output_path", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--eda_dir", type=Path, default=Path("results/eda"))
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="Allow synthetic metadata if CSV is absent")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_eda_and_split(
        metadata_path=args.metadata_path,
        output_path=args.output_path,
        eda_dir=args.eda_dir,
        n_splits=args.n_splits,
        seed=args.seed,
        debug=args.debug,
    )
