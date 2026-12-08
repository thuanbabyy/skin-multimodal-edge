"""Step 5: Model complexity benchmark, ablation study, robustness stress-testing,
IEEE/Elsevier LaTeX table generator, and Grad-CAM visual explanations.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dataset import (  # noqa: E402
    CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    DebugMultimodalDataset,
    PADUFESMultimodalDataset,
    TabularPreprocessor,
    apply_flash_glare,
    apply_gaussian_blur,
    index_image_paths,
)
from model import create_model  # noqa: E402
from train import compute_classification_metrics, set_seed  # noqa: E402

try:
    from thop import profile as thop_profile

    HAS_THOP = True
except ImportError:
    thop_profile = None
    HAS_THOP = False


def count_parameters_m(model: nn.Module) -> float:
    """Return total model parameters in millions."""
    return sum(p.numel() for p in model.parameters()) / 1e6


def estimate_flops_g(
    model: nn.Module,
    img_size: int = 224,
    tab_dim: int = 32,
) -> float:
    """Compute GFLOPs using `thop` if available, else PyTorch's built-in FlopCounterMode."""
    model_eval = copy.deepcopy(model).cpu().eval()
    dummy_img = torch.randn(1, 3, img_size, img_size)
    dummy_tab = torch.randn(1, tab_dim)
    dummy_obs = torch.ones(1, 1)

    if HAS_THOP and thop_profile is not None:
        macs, _ = thop_profile(model_eval, inputs=(dummy_img, dummy_tab, dummy_obs), verbose=False)
        return float(2.0 * macs / 1e9)

    try:
        from torch.utils.flop_counter import FlopCounterMode

        with FlopCounterMode(display=False) as flop_counter:
            with torch.no_grad():
                model_eval(dummy_img, dummy_tab, dummy_obs)
        return float(flop_counter.get_total_flops() / 1e9)
    except Exception:
        return float("nan")


def measure_latency_ms(
    model: nn.Module,
    device: torch.device,
    img_size: int = 224,
    tab_dim: int = 32,
    warmup: int = 3,
    runs: int = 20,
) -> float:
    """Measure per-image inference latency in milliseconds on the target device."""
    m = copy.deepcopy(model).to(device).eval()
    dummy_img = torch.randn(1, 3, img_size, img_size, device=device)
    dummy_tab = torch.randn(1, tab_dim, device=device)
    dummy_obs = torch.ones(1, 1, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            _ = m(dummy_img, dummy_tab, dummy_obs)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(runs):
            _ = m(dummy_img, dummy_tab, dummy_obs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(runs, 1)

    return float(elapsed_ms)


def run_complexity_benchmark(
    tab_dim: int = 32,
    img_size: int = 224,
    debug: bool = False,
) -> pd.DataFrame:
    """Benchmark Params (M), FLOPs (G), CPU latency (ms), and GPU latency (ms)."""
    specs = [
        ("EdgeSkinNet (EdgeNeXt-XXS)", "edgeskinnet", "edgenext_xx_small"),
        ("EdgeSkinNet (MobileViT-XS)", "edgeskinnet", "mobilevit_xs"),
        ("MobileNetV3-Large", "mobilenetv3", "mobilenetv3_large_100"),
        ("EfficientNet-B0", "efficientnet_b0", "efficientnet_b0"),
        ("ResNet-50", "resnet50", "resnet50"),
        ("DenseNet-201", "densenet201", "densenet201"),
    ]
    if debug:
        # Keep debug benchmark ultra-fast (<1s)
        specs = specs[:4]
        warmup, runs = 1, 3
    else:
        warmup, runs = 5, 30

    rows = []
    has_cuda = torch.cuda.is_available() and not debug
    for label, model_key, backbone in specs:
        model = create_model(
            model_name=model_key,
            tab_dim=tab_dim,
            num_classes=len(CLASSES),
            pretrained=False,
            backbone_name=backbone,
        )
        params_m = count_parameters_m(model)
        flops_g = estimate_flops_g(model, img_size=img_size, tab_dim=tab_dim)
        cpu_ms = measure_latency_ms(
            model, torch.device("cpu"), img_size=img_size, tab_dim=tab_dim, warmup=warmup, runs=runs
        )
        gpu_ms = (
            measure_latency_ms(
                model, torch.device("cuda"), img_size=img_size, tab_dim=tab_dim, warmup=warmup, runs=runs
            )
            if has_cuda
            else float("nan")
        )
        rows.append(
            {
                "Model": label,
                "Params_M": round(params_m, 3),
                "FLOPs_G": round(flops_g, 4) if not np.isnan(flops_g) else float("nan"),
                "CPU_Latency_ms": round(cpu_ms, 2),
                "GPU_Latency_ms": round(gpu_ms, 2) if not np.isnan(gpu_ms) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on a DataLoader and return `(y_true, y_probs)`."""
    model.eval()
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for imgs, tabs, obs_ratios, labels in loader:
        logits = model(imgs.to(device), tabs.to(device), obs_ratios.to(device))
        probs = F.softmax(logits, dim=-1)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_labels, axis=0), np.concatenate(all_probs, axis=0)


def load_checkpoint_model(ckpt_path: Path, device: torch.device) -> Tuple[nn.Module, dict]:
    """Load model and saved metadata/preprocessor from a `fold_*_best.pt` checkpoint."""
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    cfg = ckpt["model_config"]
    model = create_model(
        model_name=cfg["model"],
        tab_dim=cfg["tab_dim"],
        num_classes=cfg.get("num_classes", len(CLASSES)),
        pretrained=False,
        backbone_name=cfg.get("backbone", "edgenext_xx_small"),
        use_fain=cfg.get("use_fain", True),
        use_tabular=cfg.get("use_tabular", True),
        use_cross_modal_gating=cfg.get("use_cross_modal_gating", True),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def build_eval_loader(
    folds_df: Optional[pd.DataFrame],
    fold: int,
    preprocessor: Optional[TabularPreprocessor],
    image_lookup: Dict[str, Path],
    img_size: int,
    batch_size: int,
    feature_drop_prob: float = 0.0,
    modality_drop_prob: float = 0.0,
    blur_sigma: float = 0.0,
    glare_intensity: float = 0.0,
    seed: int = 42,
    debug: bool = False,
) -> DataLoader:
    """Build deterministic evaluation DataLoader with optional noise/missingness."""
    if debug or folds_df is None or preprocessor is None:
        ds = DebugMultimodalDataset(
            num_samples=16,
            tab_dim=32,
            img_size=img_size,
            feature_drop_prob=feature_drop_prob,
            modality_drop_prob=modality_drop_prob,
            seed=seed,
        )
        if blur_sigma > 0.0 or glare_intensity > 0.0:
            # Apply deterministic spatial/glare perturbation to dummy tensors in debug mode
            corrupted = ds.images.clone()
            if blur_sigma > 0.0:
                corrupted = F.avg_pool2d(corrupted, kernel_size=3, stride=1, padding=1)
            if glare_intensity > 0.0:
                corrupted = corrupted + glare_intensity * 0.5
            ds.images = corrupted
        return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    val_df = folds_df[folds_df["fold"] == fold].reset_index(drop=True)
    x_tab_val = preprocessor.transform(val_df)
    ds_real = PADUFESMultimodalDataset(
        df=val_df,
        tabular_features=x_tab_val,
        preprocessor=preprocessor,
        image_lookup=image_lookup,
        img_size=img_size,
        is_train=False,
        feature_drop_prob=feature_drop_prob,
        modality_drop_prob=modality_drop_prob,
        blur_sigma=blur_sigma,
        glare_intensity=glare_intensity,
        seed=seed,
    )
    return DataLoader(ds_real, batch_size=batch_size, shuffle=False, num_workers=0)


def run_ablation_study(
    results_dir: Path,
    folds_df: Optional[pd.DataFrame],
    image_lookup: Dict[str, Path],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 32,
    seed: int = 42,
    debug: bool = False,
) -> pd.DataFrame:
    """Evaluate ablation configurations (using trained checkpoints if present, else smoke-eval)."""
    variants = [
        ("Vision-Only Backbone", "ablation_vision_only", False, False, False),
        ("+ Tabular Concat", "ablation_tab_concat", False, True, False),
        ("+ Cross-Modal Gating", "ablation_gating", False, True, True),
        ("Full EdgeSkinNet (+ FAIN)", "edgeskinnet_edgenext_xx_small", True, True, True),
    ]
    rows = []
    for title, run_subdir, use_fain, use_tab, use_gate in variants:
        ckpt_dir = results_dir / run_subdir
        ckpts = sorted(ckpt_dir.glob("fold_*_best.pt")) if ckpt_dir.exists() else []

        if ckpts and not debug:
            fold_metrics = []
            for ckpt_path in ckpts:
                model, ckpt = load_checkpoint_model(ckpt_path, device)
                loader = build_eval_loader(
                    folds_df=folds_df,
                    fold=int(ckpt["fold"]),
                    preprocessor=ckpt["preprocessor"],
                    image_lookup=image_lookup,
                    img_size=img_size,
                    batch_size=batch_size,
                    seed=seed,
                    debug=False,
                )
                y_true, y_probs = predict_loader(model, loader, device)
                fold_metrics.append(compute_classification_metrics(y_true, y_probs))
            df_m = pd.DataFrame(fold_metrics)
            rows.append(
                {
                    "Variant": title,
                    "Source": f"{len(ckpts)}-fold ckpt",
                    "Balanced_Acc": round(df_m["balanced_accuracy"].mean(), 4),
                    "Balanced_Acc_Std": round(df_m["balanced_accuracy"].std(ddof=0), 4),
                    "Macro_F1": round(df_m["macro_f1"].mean(), 4),
                    "Macro_F1_Std": round(df_m["macro_f1"].std(ddof=0), 4),
                    "Weighted_F1": round(df_m["weighted_f1"].mean(), 4),
                    "Macro_AUC": round(df_m["macro_auc_roc"].mean(), 4),
                }
            )
        else:
            model = create_model(
                model_name="edgeskinnet",
                tab_dim=32,
                num_classes=len(CLASSES),
                pretrained=False,
                backbone_name="edgenext_xx_small",
                use_fain=use_fain,
                use_tabular=use_tab,
                use_cross_modal_gating=use_gate,
            ).to(device)
            loader = build_eval_loader(
                folds_df=None,
                fold=0,
                preprocessor=None,
                image_lookup={},
                img_size=img_size,
                batch_size=8 if debug else batch_size,
                seed=seed,
                debug=True,
            )
            y_true, y_probs = predict_loader(model, loader, device)
            m = compute_classification_metrics(y_true, y_probs)
            rows.append(
                {
                    "Variant": title,
                    "Source": "debug_untrained",
                    "Balanced_Acc": round(m["balanced_accuracy"], 4),
                    "Balanced_Acc_Std": 0.0,
                    "Macro_F1": round(m["macro_f1"], 4),
                    "Macro_F1_Std": 0.0,
                    "Weighted_F1": round(m["weighted_f1"], 4),
                    "Macro_AUC": round(m["macro_auc_roc"], 4),
                }
            )
    return pd.DataFrame(rows)


def run_robustness_suite(
    checkpoint_dir: Optional[Path],
    folds_df: Optional[pd.DataFrame],
    image_lookup: Dict[str, Path],
    device: torch.device,
    img_size: int = 224,
    batch_size: int = 32,
    seed: int = 42,
    debug: bool = False,
) -> pd.DataFrame:
    """Stress-test model robustness across missing metadata, Gaussian blur, and flash glare."""
    conditions = [
        ("Clean (0% Missing)", 0.0, 0.0, 0.0, 0.0),
        ("30% Missing Metadata", 0.30, 0.0, 0.0, 0.0),
        ("50% Missing Metadata", 0.50, 0.0, 0.0, 0.0),
        ("100% Missing Metadata", 0.0, 1.0, 0.0, 0.0),
        ("Gaussian Blur (sigma=2.0)", 0.0, 0.0, 2.0, 0.0),
        ("Flash Glare (I=0.75)", 0.0, 0.0, 0.0, 0.75),
        ("Blur + Glare + 30% Missing", 0.30, 0.0, 1.5, 0.60),
    ]

    ckpts = sorted(checkpoint_dir.glob("fold_*_best.pt")) if (checkpoint_dir and checkpoint_dir.exists()) else []
    rows = []

    for cond_name, f_drop, m_drop, blur_s, glare_i in conditions:
        if ckpts and not debug:
            fold_metrics = []
            for ckpt_path in ckpts:
                model, ckpt = load_checkpoint_model(ckpt_path, device)
                loader = build_eval_loader(
                    folds_df=folds_df,
                    fold=int(ckpt["fold"]),
                    preprocessor=ckpt["preprocessor"],
                    image_lookup=image_lookup,
                    img_size=img_size,
                    batch_size=batch_size,
                    feature_drop_prob=f_drop,
                    modality_drop_prob=m_drop,
                    blur_sigma=blur_s,
                    glare_intensity=glare_i,
                    seed=seed,
                    debug=False,
                )
                y_true, y_probs = predict_loader(model, loader, device)
                fold_metrics.append(compute_classification_metrics(y_true, y_probs))
            df_m = pd.DataFrame(fold_metrics)
            rows.append(
                {
                    "Condition": cond_name,
                    "Balanced_Acc": round(df_m["balanced_accuracy"].mean(), 4),
                    "Macro_F1": round(df_m["macro_f1"].mean(), 4),
                    "Weighted_F1": round(df_m["weighted_f1"].mean(), 4),
                    "Macro_AUC": round(df_m["macro_auc_roc"].mean(), 4),
                }
            )
        else:
            model = create_model(
                model_name="edgeskinnet",
                tab_dim=32,
                num_classes=len(CLASSES),
                pretrained=False,
                backbone_name="edgenext_xx_small",
            ).to(device)
            loader = build_eval_loader(
                folds_df=None,
                fold=0,
                preprocessor=None,
                image_lookup={},
                img_size=img_size,
                batch_size=8 if debug else batch_size,
                feature_drop_prob=f_drop,
                modality_drop_prob=m_drop,
                blur_sigma=blur_s,
                glare_intensity=glare_i,
                seed=seed,
                debug=True,
            )
            y_true, y_probs = predict_loader(model, loader, device)
            m = compute_classification_metrics(y_true, y_probs)
            rows.append(
                {
                    "Condition": cond_name,
                    "Balanced_Acc": round(m["balanced_accuracy"], 4),
                    "Macro_F1": round(m["macro_f1"], 4),
                    "Weighted_F1": round(m["weighted_f1"], 4),
                    "Macro_AUC": round(m["macro_auc_roc"], 4),
                }
            )
    return pd.DataFrame(rows)


def generate_gradcam(
    model: nn.Module,
    img_tensor: torch.Tensor,
    tab_tensor: torch.Tensor,
    obs_ratio: torch.Tensor,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """Compute a normalized [0, 1] Grad-CAM heatmap for a single `(1, 3, H, W)` image."""
    model.eval()
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []
    target_layer = model.get_cam_target_layer()

    def fwd_hook(_module: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out.detach())

    def bwd_hook(_module: nn.Module, _grad_in: Tuple[torch.Tensor, ...], grad_out: Tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0].detach())

    h_fwd = target_layer.register_forward_hook(fwd_hook)
    h_bwd = target_layer.register_full_backward_hook(bwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(img_tensor, tab_tensor, obs_ratio)
        cls_idx = int(logits.argmax(dim=-1).item()) if target_class is None else target_class
        score = logits[:, cls_idx].sum()
        score.backward()
    finally:
        h_fwd.remove()
        h_bwd.remove()

    if not activations or not gradients:
        return np.zeros((img_tensor.shape[2], img_tensor.shape[3]), dtype=np.float32)

    act = activations[0]
    grad = gradients[0]
    if act.dim() != 4 or grad.dim() != 4:
        return np.zeros((img_tensor.shape[2], img_tensor.shape[3]), dtype=np.float32)

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=img_tensor.shape[2:], mode="bilinear", align_corners=False)
    cam_np = cam.squeeze().cpu().numpy()
    cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
    if cam_max - cam_min > 1e-8:
        cam_np = (cam_np - cam_min) / (cam_max - cam_min)
    else:
        cam_np = np.zeros_like(cam_np, dtype=np.float32)
    return cam_np.astype(np.float32)


def save_gradcam_visualizations(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    max_samples: int = 4,
) -> List[Path]:
    """Save `[Input | Grad-CAM Overlay]` PNG panels for qualitative analysis."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []
    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)

    imgs, tabs, obs_ratios, labels = next(iter(loader))
    n = min(max_samples, imgs.size(0))
    for i in range(n):
        img_i = imgs[i : i + 1].to(device)
        tab_i = tabs[i : i + 1].to(device)
        obs_i = obs_ratios[i : i + 1].to(device)
        lbl_i = int(labels[i].item())

        cam = generate_gradcam(model, img_i, tab_i, obs_i, target_class=lbl_i)

        # Unnormalize RGB image to [0, 255] uint8
        rgb = img_i.squeeze(0).permute(1, 2, 0).cpu().numpy()
        rgb = np.clip(rgb * std + mean, 0.0, 1.0)
        rgb_u8 = (rgb * 255.0).astype(np.uint8)
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)

        heatmap_u8 = (cam * 255.0).astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bgr_u8, 0.55, heatmap_bgr, 0.45, 0)

        panel = np.concatenate([bgr_u8, overlay], axis=1)
        out_path = out_dir / f"gradcam_sample_{i}_{CLASSES[lbl_i]}.png"
        cv2.imwrite(str(out_path), panel)
        saved_paths.append(out_path)
    return saved_paths


def dataframe_to_latex_booktabs(df: pd.DataFrame, caption: str, label: str) -> str:
    """Convert a DataFrame to an IEEE/Elsevier-ready LaTeX booktabs table."""
    col_fmt = "l" + "c" * (len(df.columns) - 1)
    escaped_cols = [str(c).replace("_", "\\_") for c in df.columns]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\toprule",
        " & ".join(escaped_cols) + " \\\\",
        "\\midrule",
    ]
    for _, row in df.iterrows():
        vals = [
            "--" if pd.isna(v) else str(v).replace("_", "\\_").replace("%", "\\%")
            for v in row.tolist()
        ]
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def run_evaluation(args: argparse.Namespace) -> Path:
    """Execute full evaluation suite and save CSVs, LaTeX tables, and Grad-CAM panels."""
    set_seed(args.seed)
    device = torch.device("cpu" if args.debug else ("cuda" if torch.cuda.is_available() else "cpu"))
    eval_dir = Path(args.results_dir) / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    folds_df: Optional[pd.DataFrame] = None
    image_lookup: Dict[str, Path] = {}
    if not args.debug and Path(args.folds_csv).exists():
        folds_df = pd.read_csv(args.folds_csv)
        image_lookup = index_image_paths(args.data_dir)

    # 1. Complexity benchmark
    comp_df = run_complexity_benchmark(tab_dim=32, img_size=args.img_size, debug=args.debug)
    comp_df.to_csv(eval_dir / "complexity_benchmark.csv", index=False)

    # 2. Ablation study
    ablation_df = run_ablation_study(
        results_dir=Path(args.results_dir),
        folds_df=folds_df,
        image_lookup=image_lookup,
        device=device,
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
        debug=args.debug,
    )
    ablation_df.to_csv(eval_dir / "ablation_results.csv", index=False)

    # 3. Robustness stress-test
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else Path(args.results_dir) / "edgeskinnet_edgenext_xx_small"
    robust_df = run_robustness_suite(
        checkpoint_dir=ckpt_dir,
        folds_df=folds_df,
        image_lookup=image_lookup,
        device=device,
        img_size=args.img_size,
        batch_size=args.batch_size,
        seed=args.seed,
        debug=args.debug,
    )
    robust_df.to_csv(eval_dir / "robustness_results.csv", index=False)

    # 4. LaTeX tables
    latex_text = "\n".join(
        [
            dataframe_to_latex_booktabs(
                comp_df,
                "Model complexity and inference latency comparison on PAD-UFES-20.",
                "tab:complexity",
            ),
            dataframe_to_latex_booktabs(
                ablation_df,
                "Ablation study of EdgeSkinNet architectural components.",
                "tab:ablation",
            ),
            dataframe_to_latex_booktabs(
                robust_df,
                "Robustness evaluation under missing clinical metadata and smartphone illumination artifacts.",
                "tab:robustness",
            ),
        ]
    )
    with open(eval_dir / "paper_tables.tex", "w", encoding="utf-8") as f:
        f.write(latex_text)

    # 5. Grad-CAM visual explanations
    cam_ckpts = sorted(ckpt_dir.glob("fold_*_best.pt")) if ckpt_dir.exists() else []
    if cam_ckpts and not args.debug and folds_df is not None:
        cam_model, cam_ckpt = load_checkpoint_model(cam_ckpts[0], device)
        cam_loader = build_eval_loader(
            folds_df=folds_df,
            fold=int(cam_ckpt["fold"]),
            preprocessor=cam_ckpt["preprocessor"],
            image_lookup=image_lookup,
            img_size=args.img_size,
            batch_size=4,
            seed=args.seed,
            debug=False,
        )
    else:
        cam_model = create_model(
            model_name="edgeskinnet",
            tab_dim=32,
            num_classes=len(CLASSES),
            pretrained=False,
            backbone_name="edgenext_xx_small",
        ).to(device)
        cam_loader = build_eval_loader(
            folds_df=None,
            fold=0,
            preprocessor=None,
            image_lookup={},
            img_size=args.img_size,
            batch_size=4,
            seed=args.seed,
            debug=True,
        )

    cam_paths = save_gradcam_visualizations(
        model=cam_model,
        loader=cam_loader,
        device=device,
        out_dir=eval_dir / "gradcam",
        max_samples=2 if args.debug else 6,
    )

    print("[evaluate] Complexity benchmark:\n", comp_df.to_string(index=False))
    print("[evaluate] Ablation results:\n", ablation_df.to_string(index=False))
    print("[evaluate] Robustness results:\n", robust_df.to_string(index=False))
    print(f"[evaluate] Saved LaTeX tables to {eval_dir / 'paper_tables.tex'} and {len(cam_paths)} Grad-CAM images.")
    return eval_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate EdgeSkinNet: complexity, ablation, robustness, LaTeX, Grad-CAM")
    parser.add_argument("--folds_csv", type=Path, default=Path("data/folds.csv"))
    parser.add_argument("--data_dir", type=Path, default=Path("/kaggle/input/skin-cancer"))
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true", help="Fast CPU verification (<5s)")
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())
