# EdgeSkinNet: Lightweight Multimodal Skin Lesion Diagnosis on Edge Devices

Official PyTorch implementation of **EdgeSkinNet** for smartphone-based skin lesion diagnosis on **PAD-UFES-20** (6 classes: `ACK`, `BCC`, `MEL`, `NEV`, `SEK`, `SCC`), designed for resource-constrained edge inference under incomplete clinical metadata and illumination artifacts.

---

## Key Contributions

1. **Frequency-Aware Illumination Normalization (FAIN):** Ultra-lightweight 2D `rfft2`/`irfft2` input stem (15 learnable parameters) that suppresses low-frequency illumination drift and flash glare while preserving exact spectral phase and high-frequency lesion borders.
2. **Edge-Ready Vision Backbone:** Uses `edgenext_xx_small` (1.351M total multimodal params, 0.3948 GFLOPs, 17.49 ms CPU latency) via `timm`.
3. **Missing-Modality Resilient Tabular Encoder & Cross-Modal Gating:** Explicit `'MISSING'` category encoding, binary `_is_missing` flags, and reliability-aware cross-modal gates conditioned on observed metadata ratio $r \in [0, 1]$, trained with stochastic feature ($p=0.30$) and modality ($p=0.15$) dropout.
4. **Leakage-Free 5-Fold Evaluation:** Strict `StratifiedGroupKFold(n_splits=5)` grouped by `patient_id` across 1,373 unique patients (2,298 images, zero patient overlap), excluding `biopsed` and fitting `StandardScaler` exclusively on each training fold.

---

## 5-Fold Cross-Validation Results (PAD-UFES-20)

| Model | Params (M) | FLOPs (G) | CPU (ms) | Balanced Acc | Macro F1 | Weighted F1 | Macro AUC-ROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **EdgeSkinNet (EdgeNeXt-XXS)** | **1.351** | **0.3948** | **17.49** | **0.7634 ± 0.0296** | **0.7437 ± 0.0292** | **0.7915 ± 0.0267** | **0.9382 ± 0.0066** |
| EdgeSkinNet (MobileViT-XS) | 2.154 | 1.4126 | 55.48 | 0.7284 ± 0.0149 | 0.7169 ± 0.0125 | 0.7784 ± 0.0215 | 0.9377 ± 0.0069 |
| MobileNetV3-Large | 4.585 | 0.4315 | 21.37 | 0.7193 ± 0.0230 | 0.7155 ± 0.0129 | 0.7655 ± 0.0176 | 0.9268 ± 0.0115 |
| EfficientNet-B0 | 4.391 | 0.7700 | 37.18 | 0.7109 ± 0.0208 | 0.7112 ± 0.0271 | 0.7658 ± 0.0284 | 0.9283 ± 0.0118 |
| ResNet-50 | 24.088 | 8.2645 | 73.23 | 0.7437 ± 0.0185 | 0.7179 ± 0.0245 | 0.7613 ± 0.0300 | 0.9359 ± 0.0095 |
| DenseNet-201 | 18.640 | 8.5806 | 132.33 | 0.7301 ± 0.0216 | 0.7210 ± 0.0137 | 0.7726 ± 0.0231 | 0.9364 ± 0.0077 |

---

## Repository Structure

```text
skin-multimodal-edge/
├── data/
│   └── folds.csv              # Leakage-free 5-fold StratifiedGroupKFold split
├── src/
│   ├── prepare_data.py        # EDA + StratifiedGroupKFold split
│   ├── dataset.py             # Multimodal Dataset, TabularPreprocessor, blur/glare transforms
│   ├── model.py               # EdgeSkinNet (FAIN + Backbone + Gated Fusion) & baselines
│   ├── train.py               # 5-fold training loop, Focal Loss, checkpointing
│   └── evaluate.py            # Complexity, ablation, robustness, LaTeX tables, Grad-CAM
├── results/
│   ├── eda/                   # Dataset statistics & missingness report
│   ├── eval/                  # Complexity, ablation, robustness CSVs & LaTeX tables
│   └── */cv_summary.csv       # 5-fold CV summaries & per-epoch training histories
├── paper/                     # LaTeX manuscripts & LayerCAM figures
└── requirements.txt
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Local CPU Smoke Test (`--debug`, <5s)
```bash
python src/prepare_data.py --debug --output_path results/debug_folds.csv --eda_dir results/debug_eda
python src/train.py --debug
python src/evaluate.py --debug
```

### 3. Full 5-Fold Training & Evaluation (PAD-UFES-20)
```bash
# Step 1: Generate leakage-free 5-fold split
python src/prepare_data.py --metadata_path /path/to/metadata.csv --output_path data/folds.csv

# Step 2: Train EdgeSkinNet
python src/train.py --folds_csv data/folds.csv --data_dir /path/to/pad-ufes-20 --model edgeskinnet --backbone edgenext_xx_small --epochs 40 --batch_size 64 --num_workers 4

# Step 3: Run complexity, ablation, robustness & LaTeX evaluation
python src/evaluate.py --folds_csv data/folds.csv --data_dir /path/to/pad-ufes-20 --results_dir results --batch_size 64
```
