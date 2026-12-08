# MASTER CONTEXT: Lightweight Multimodal Skin Lesion Diagnosis on Edge Devices (PAD-UFES-20)

## 1. Research Objective & Novelty (For Academic Paper)
We are building an academic deep learning codebase for a research paper targeting an IEEE/Elsevier venue.
- **Problem:** Existing multimodal skin lesion models on PAD-UFES-20 use heavy backbones (ResNet-50, DenseNet-201) and assume clean smartphone photos + 100% complete clinical metadata.
- **Our Proposed Architecture (`EdgeSkinNet`):**
  1. **Ultra-lightweight Vision Backbone:** `mobilevit_xs` or `edgenext_xx_small` (via `timm`, < 2M params) suitable for on-device mobile inference.
  2. **Frequency-Aware Illumination Normalization (FAIN):** A lightweight 2D FFT/DCT high-frequency & phase-preserving module at the input stem to suppress smartphone flash glare and uneven lighting without adding heavy parameters.
  3. **Missing-Modality Resilient Tabular Encoder & Cross-Modal Gating:** A Gated MLP with explicit `'MISSING'` category encoding + random modality/feature dropout during training so the model remains accurate even when 30%-50% of patient clinical metadata is missing.

## 2. Dataset & Kaggle Path Architecture
- **Dataset:** PAD-UFES-20 (2,298 smartphone images across 6 classes: `ACK`, `BCC`, `MEL`, `NEV`, `SEK`, `SCC`).
- **Local Environment (No GPU):** Only `data/metadata.csv` exists locally. All scripts MUST support a `--debug` flag that runs on CPU with 16 dummy tensors and 1 epoch in <5 seconds for fast local verification.
- **Kaggle Training Environment:** Images are located inside `--data_dir` (default `/kaggle/input/skin-cancer`) across nested subfolders (`imgs_part_1/imgs_part_1/*.png`, `imgs_part_2/imgs_part_2/*.png`, `imgs_part_3/imgs_part_3/*.png`).
- **Path Resolution Rule:** Never hardcode subfolder paths. Always recursively index all `.png` files under `--data_dir` using `os.walk` / `pathlib.Path.rglob("*.png")` into a lookup dictionary `{filename: full_path}`.

## 3. Strict Scientific & Engineering Rules
1. **Data Leakage Prevention (CRITICAL):** A single `patient_id` can have multiple lesions/images. ALWAYS split using `StratifiedGroupKFold(n_splits=5)` grouped by `patient_id` and stratified by `diagnostic`. Never use random splits.
2. **Feature Leakage Prevention:** Exclude `diagnostic`, `biopsed`, `patient_id`, `lesion_id`, `img_id` from input features. Fit `StandardScaler` ONLY on the training fold and transform validation fold.
3. **Class Imbalance Handling:** Use inverse class-frequency weighted Cross-Entropy Loss or Focal Loss, plus standard data augmentations (RandomHorizontalFlip, RandomVerticalFlip, RandomRotation, ColorJitter).
4. **Reproducibility:** Set fixed seed `42` across `random`, `numpy`, `torch`, and `torch.cuda`.
5. **Evaluation Metrics (Log every epoch & save summary CSV):**
   - Balanced Accuracy (`balanced_accuracy_score`)
   - Macro F1-Score (`f1_score(..., average='macro')`)
   - Weighted F1-Score (`f1_score(..., average='weighted')`)
   - Macro One-vs-Rest AUC-ROC (`roc_auc_score(..., multi_class='ovr', average='macro')`)
   - Model complexity: Parameters (M), FLOPs (G via `thop`), and CPU/GPU Inference Latency (ms).

## 4. Repository Structure
```text
skin-multimodal-edge/
├── data/
│   ├── metadata.csv
│   └── folds.csv
├── src/
│   ├── prepare_data.py    # Step 1: EDA, leakage-free 5-fold split -> data/folds.csv
│   ├── dataset.py         # Step 2: Multimodal PyTorch Dataset + synthetic noise/missingness transforms
│   ├── model.py           # Step 3: Proposed EdgeSkinNet + SOTA baselines (MobileNetV3, EfficientNet-B0, ResNet50)
│   ├── train.py           # Step 4: 5-fold training loop, checkpointing, CSV logging
│   └── evaluate.py        # Step 5: Ablation study, Robustness test (missing metadata/blur/glare), LaTeX table generator & Grad-CAM
├── results/
├── PROJECT_CONTEXT.md
└── requirements.txt