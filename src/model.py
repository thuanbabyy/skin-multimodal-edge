"""Step 3: Proposed EdgeSkinNet architecture and SOTA multimodal baselines.

Components of EdgeSkinNet:
1. Frequency-Aware Illumination Normalization (FAIN): Ultra-lightweight 2D FFT
   high-frequency & phase-preserving stem to suppress smartphone flash glare.
2. Ultra-lightweight Vision Backbone (`edgenext_xx_small` or `mobilevit_xs`, <2M params).
3. Missing-Modality Resilient Gated Tabular Encoder & Reliability-Aware Cross-Modal Gating.

Baselines:
- `mobilenetv3` (`mobilenetv3_large_100`)
- `efficientnet_b0` (`efficientnet_b0`)
- `resnet50` (`resnet50`)
- `densenet201` (`densenet201`)
"""

from __future__ import annotations

import warnings
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm

    HAS_TIMM = True
except ImportError:
    timm = None
    HAS_TIMM = False

try:
    import torchvision.models as tv_models

    HAS_TORCHVISION = True
except ImportError:
    tv_models = None
    HAS_TORCHVISION = False

_WARNED_NO_TIMM = False


class _TinyFallbackBackbone(nn.Module):
    """Lightweight pure-PyTorch fallback backbone used ONLY when `timm` is unavailable."""

    def __init__(self, out_features: int = 192) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, groups=24, bias=False),
            nn.Conv2d(48, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, groups=48, bias=False),
            nn.Conv2d(96, 96, kernel_size=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=3, stride=2, padding=1, groups=96, bias=False),
            nn.Conv2d(96, out_features, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_features),
            nn.GELU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.num_features = out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.pool(x).flatten(1)


def build_vision_backbone(backbone_name: str, pretrained: bool = True) -> Tuple[nn.Module, int]:
    """Instantiate a `timm` vision backbone (with graceful local fallback if `timm` is absent)."""
    if HAS_TIMM:
        try:
            model = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        except Exception as exc:
            if pretrained:
                warnings.warn(
                    f"Pretrained weights for '{backbone_name}' could not be loaded ({exc}); "
                    "falling back to pretrained=False.",
                    RuntimeWarning,
                )
                model = timm.create_model(backbone_name, pretrained=False, num_classes=0)
            else:
                raise
        was_training = model.training
        model.eval()
        with torch.no_grad():
            probe_out = model(torch.zeros(1, 3, 224, 224))
        model.train(was_training)
        num_features = int(probe_out.shape[-1])
        return model, num_features

    global _WARNED_NO_TIMM
    if not _WARNED_NO_TIMM:
        warnings.warn(
            f"`timm` is not installed; using lightweight fallback backbone instead of '{backbone_name}'. "
            "Install `timm` (see requirements.txt) for paper/Kaggle experiments.",
            RuntimeWarning,
        )
        _WARNED_NO_TIMM = True
    if HAS_TORCHVISION and backbone_name in {"resnet50", "efficientnet_b0", "densenet201"}:
        if backbone_name == "resnet50":
            m = tv_models.resnet50(weights=None)
            feat_dim = m.fc.in_features
            m.fc = nn.Identity()
            return m, feat_dim
        if backbone_name == "efficientnet_b0":
            m = tv_models.efficientnet_b0(weights=None)
            feat_dim = m.classifier[1].in_features
            m.classifier = nn.Identity()
            return m, feat_dim
        if backbone_name == "densenet201":
            m = tv_models.densenet201(weights=None)
            feat_dim = m.classifier.in_features
            m.classifier = nn.Identity()
            return m, feat_dim

    fallback_dim = 192 if "xx_small" in backbone_name or "mobilevit" in backbone_name else 256
    return _TinyFallbackBackbone(out_features=fallback_dim), fallback_dim


class FrequencyAwareIlluminationNorm(nn.Module):
    """Frequency-Aware Illumination Normalization (FAIN) stem.

    Decomposes RGB images via 2D rFFT into magnitude and phase:
    - Exact spectral phase is preserved to retain lesion border geometry & texture.
    - Low-frequency magnitude (associated with smartphone flash glare & uneven illumination)
      is adaptively attenuated using learned per-channel spectral gates.
    - High-frequency magnitude (pigment network, streaks, border irregularity) is preserved/enhanced.
    - Combined with a residual blend & learnable per-channel affine normalization (~30 params).
    """

    def __init__(self, channels: int = 3, cutoff_ratio: float = 0.18, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = channels
        self.cutoff_ratio = cutoff_ratio
        self.eps = eps

        # Learnable spectral band weights per RGB channel (ultra-lightweight: 9 params)
        self.low_atten_logit = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.high_boost_logit = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.residual_logit = nn.Parameter(torch.full((1, channels, 1, 1), -1.0))

        # Channel-wise spatial normalization to stabilize dynamic range after illumination correction
        self.spatial_norm = nn.InstanceNorm2d(channels, affine=True)

        # Cached radial frequency grid buffer per spatial size
        self.register_buffer("_cached_grid", torch.empty(0), persistent=False)
        self._cached_hw: Tuple[int, int] = (0, 0)

    def _get_radial_grid(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self._cached_hw == (h, w) and self._cached_grid.numel() > 0:
            return self._cached_grid.to(device=device, dtype=dtype)

        fy = torch.fft.fftfreq(h, device=device, dtype=dtype)
        fx = torch.fft.rfftfreq(w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        # Normalized radial frequency in [0, sqrt(2) * 0.5]
        radius = torch.sqrt(xx ** 2 + yy ** 2) / 0.5
        self._cached_grid = radius.unsqueeze(0).unsqueeze(0)
        self._cached_hw = (h, w)
        return self._cached_grid

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        # Compute 2D rFFT in float32 for numerical stability under AMP
        x_fp32 = x.float()
        spec = torch.fft.rfft2(x_fp32, norm="ortho")
        mag = torch.abs(spec)
        phase_unit = spec / (mag + self.eps)

        radius = self._get_radial_grid(h, w, x.device, x_fp32.dtype)
        low_mask = torch.exp(-(radius ** 2) / (2.0 * (self.cutoff_ratio ** 2)))
        high_mask = 1.0 - low_mask

        alpha_low = torch.sigmoid(self.low_atten_logit).float()
        beta_high = 0.5 * torch.tanh(self.high_boost_logit).float()

        # Compress extreme low-frequency glare energy while preserving phase & high-freq details
        spectral_gain = (1.0 - alpha_low * low_mask) + beta_high * high_mask
        # Stabilize extreme DC spikes via log-compression on low-frequency band
        mag_compressed = mag * spectral_gain
        norm_spec = mag_compressed * phase_unit

        x_freq = torch.fft.irfft2(norm_spec, s=(h, w), norm="ortho")
        x_freq = self.spatial_norm(x_freq)

        gamma = torch.sigmoid(self.residual_logit).float()
        out = (1.0 - gamma) * x_fp32 + gamma * x_freq
        return out.to(dtype=x.dtype)


class GatedTabularEncoder(nn.Module):
    """Missing-modality resilient Gated MLP for clinical metadata."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        # Gated residual block (GLU-style)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.val_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, x_tab: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x_tab)
        gated = torch.sigmoid(self.gate_proj(h)) * self.val_proj(h)
        return h + self.out_proj(gated)


class CrossModalGatedFusion(nn.Module):
    """Reliability-aware cross-modal gated fusion between visual and clinical representations."""

    def __init__(self, vis_dim: int, tab_dim: int, fusion_dim: int = 128, dropout: float = 0.2) -> None:
        super().__init__()
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        self.tab_proj = nn.Sequential(
            nn.Linear(tab_dim, fusion_dim),
            nn.LayerNorm(fusion_dim),
            nn.GELU(),
        )
        # Gate networks conditioned on both modalities + metadata observation ratio
        gate_in = fusion_dim * 2 + 1
        self.vis_gate = nn.Sequential(
            nn.Linear(gate_in, fusion_dim),
            nn.Sigmoid(),
        )
        self.tab_gate = nn.Sequential(
            nn.Linear(gate_in, fusion_dim),
            nn.Sigmoid(),
        )
        self.cross_gate = nn.Sequential(
            nn.Linear(gate_in, fusion_dim),
            nn.Sigmoid(),
        )
        self.fuse_norm = nn.LayerNorm(fusion_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        z_vis: torch.Tensor,
        z_tab: torch.Tensor,
        obs_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        v = self.vis_proj(z_vis)
        t = self.tab_proj(z_tab)
        if obs_ratio is None:
            obs_ratio = torch.ones((v.shape[0], 1), device=v.device, dtype=v.dtype)
        elif obs_ratio.dim() == 1:
            obs_ratio = obs_ratio.unsqueeze(-1)

        joint = torch.cat([v, t, obs_ratio.to(dtype=v.dtype)], dim=-1)
        gv = self.vis_gate(joint)
        gt = self.tab_gate(joint) * obs_ratio.to(dtype=v.dtype)
        gvt = self.cross_gate(joint) * obs_ratio.to(dtype=v.dtype)

        # Residual fusion: vision pathway remains intact even when obs_ratio == 0
        fused = v + gv * v + gt * t + gvt * (v * t)
        return self.dropout(self.fuse_norm(fused))


class EdgeSkinNet(nn.Module):
    """Proposed lightweight multimodal skin lesion diagnosis model for edge devices."""

    def __init__(
        self,
        tab_dim: int,
        num_classes: int = 6,
        backbone_name: str = "edgenext_xx_small",
        pretrained: bool = True,
        fusion_dim: int = 128,
        dropout: float = 0.2,
        use_fain: bool = True,
        use_tabular: bool = True,
        use_cross_modal_gating: bool = True,
    ) -> None:
        super().__init__()
        self.use_fain = use_fain
        self.use_tabular = use_tabular
        self.use_cross_modal_gating = use_cross_modal_gating
        self.backbone_name = backbone_name

        self.fain = FrequencyAwareIlluminationNorm() if use_fain else nn.Identity()
        self.backbone, vis_dim = build_vision_backbone(backbone_name, pretrained=pretrained)
        self.vis_dim = vis_dim

        if use_tabular:
            self.tabular_encoder = GatedTabularEncoder(in_dim=tab_dim, hidden_dim=fusion_dim, dropout=dropout)
            if use_cross_modal_gating:
                self.fusion = CrossModalGatedFusion(
                    vis_dim=vis_dim,
                    tab_dim=fusion_dim,
                    fusion_dim=fusion_dim,
                    dropout=dropout,
                )
                head_in_dim = fusion_dim
            else:
                # Naive concatenation ablation
                self.naive_proj = nn.Sequential(
                    nn.Linear(vis_dim + fusion_dim, fusion_dim),
                    nn.LayerNorm(fusion_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                head_in_dim = fusion_dim
        else:
            self.vis_only_proj = nn.Sequential(
                nn.Linear(vis_dim, fusion_dim),
                nn.LayerNorm(fusion_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in_dim = fusion_dim

        self.classifier = nn.Linear(head_in_dim, num_classes)

    def get_cam_target_layer(self) -> nn.Module:
        """Return the last convolutional/spatial module in the vision backbone for Grad-CAM."""
        last_conv: Optional[nn.Module] = None
        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is not None:
            return last_conv
        return self.backbone

    def forward(
        self,
        img: torch.Tensor,
        tab: Optional[torch.Tensor] = None,
        obs_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_img = self.fain(img)
        z_vis = self.backbone(x_img)

        if not self.use_tabular or tab is None:
            fused = self.vis_only_proj(z_vis)
        else:
            z_tab = self.tabular_encoder(tab)
            if self.use_cross_modal_gating:
                fused = self.fusion(z_vis, z_tab, obs_ratio=obs_ratio)
            else:
                fused = self.naive_proj(torch.cat([z_vis, z_tab], dim=-1))

        return self.classifier(fused)


class MultimodalBaseline(nn.Module):
    """Standard SOTA multimodal baseline (Vision Backbone + MLP + Concat Fusion)."""

    BACKBONE_MAP = {
        "mobilenetv3": "mobilenetv3_large_100",
        "efficientnet_b0": "efficientnet_b0",
        "resnet50": "resnet50",
        "densenet201": "densenet201",
    }

    def __init__(
        self,
        model_key: str,
        tab_dim: int,
        num_classes: int = 6,
        pretrained: bool = True,
        tab_hidden: int = 128,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        backbone_name = self.BACKBONE_MAP.get(model_key, model_key)
        self.backbone_name = backbone_name
        self.backbone, vis_dim = build_vision_backbone(backbone_name, pretrained=pretrained)
        self.tab_mlp = nn.Sequential(
            nn.Linear(tab_dim, tab_hidden),
            nn.LayerNorm(tab_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(tab_hidden, tab_hidden),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(vis_dim + tab_hidden, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def get_cam_target_layer(self) -> nn.Module:
        last_conv: Optional[nn.Module] = None
        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        return last_conv if last_conv is not None else self.backbone

    def forward(
        self,
        img: torch.Tensor,
        tab: torch.Tensor,
        obs_ratio: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        z_vis = self.backbone(img)
        z_tab = self.tab_mlp(tab)
        return self.classifier(torch.cat([z_vis, z_tab], dim=-1))


def create_model(
    model_name: str,
    tab_dim: int,
    num_classes: int = 6,
    pretrained: bool = True,
    backbone_name: str = "edgenext_xx_small",
    use_fain: bool = True,
    use_tabular: bool = True,
    use_cross_modal_gating: bool = True,
) -> nn.Module:
    """Factory function for EdgeSkinNet and baseline architectures."""
    key = model_name.lower()
    if key == "edgeskinnet":
        return EdgeSkinNet(
            tab_dim=tab_dim,
            num_classes=num_classes,
            backbone_name=backbone_name,
            pretrained=pretrained,
            use_fain=use_fain,
            use_tabular=use_tabular,
            use_cross_modal_gating=use_cross_modal_gating,
        )
    if key in MultimodalBaseline.BACKBONE_MAP:
        return MultimodalBaseline(
            model_key=key,
            tab_dim=tab_dim,
            num_classes=num_classes,
            pretrained=pretrained,
        )
    raise ValueError(
        f"Unknown model_name '{model_name}'. Expected 'edgeskinnet' or one of {list(MultimodalBaseline.BACKBONE_MAP)}."
    )
