"""Model architectures for Phase 1 classification and Phase 2 Cascaded FiLM RSL regression."""

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import ResNet50_Weights, Swin_T_Weights, resnet50, swin_t

_TTA_FLIP_DIMS = (None, [-1], [-2], [-2, -1])


def build_resnet50_cls(pretrained: bool = True) -> nn.Module:
    """Construct 4-class ResNet-50 spoilage stage classifier."""
    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 4))
    model.model_name = "resnet50"
    return model


def build_swin_t_cls(pretrained: bool = True) -> nn.Module:
    """Construct 4-class Swin Transformer (Tiny) spoilage stage classifier."""
    weights = Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
    model = swin_t(weights=weights)
    model.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.head.in_features, 4))
    model.model_name = "swin_t"
    return model


class FiLMBlock(nn.Module):
    """Feature-wise Linear Modulation: v_mod = (1 + gamma(cond)) * feat + beta(cond)."""

    def __init__(self, cond_dim: int = 48, feat_dim: int = 2048):
        super().__init__()
        self.film_gen = nn.Sequential(
            nn.Linear(cond_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, feat_dim * 2),
        )
        nn.init.zeros_(self.film_gen[-1].weight)
        nn.init.zeros_(self.film_gen[-1].bias)

    def forward(self, feat: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        params = self.film_gen(cond)
        gamma, beta = torch.chunk(params, 2, dim=-1)
        return (1.0 + gamma) * feat + beta


class CascadedResNetRSL(nn.Module):
    """
    Cascaded Stage-Gated ResNet-50 architecture for continuous RSL regression:
    1. Multi-Scale Concat-Pooling (AdaptiveAvgPool2d + AdaptiveMaxPool2d -> 4096-d -> 2048-d)
    2. 7-d Biological Conditioning (3-d treatment one-hot + 4-d Phase 1 stage probabilities)
    3. FiLM channel modulation + auxiliary multi-task classification head + zero-floor clamping
    """

    def __init__(self, pretrained_phase1_path: Path | str | None = None, pretrained_imagenet: bool = True):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained_imagenet else None
        base = resnet50(weights=weights)

        if pretrained_phase1_path and Path(pretrained_phase1_path).exists():
            ckpt = torch.load(pretrained_phase1_path, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)
            filtered = {k: v for k, v in state_dict.items() if not k.startswith("fc.")}
            base.load_state_dict(filtered, strict=False)

        self.conv_body = nn.Sequential(*list(base.children())[:-2])
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        self.pool_proj = nn.Sequential(
            nn.Linear(4096, 2048),
            nn.LayerNorm(2048),
            nn.GELU(),
        )

        self.cond_embed = nn.Sequential(
            nn.Linear(7, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )
        self.film = FiLMBlock(cond_dim=48, feat_dim=2048)

        self.rsl_head = nn.Sequential(
            nn.Linear(2048 + 48, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),
            nn.ReLU(),
        )
        self.aux_cls_head = nn.Linear(2048, 4)

    def forward(
        self,
        img: torch.Tensor,
        treat_onehot: torch.Tensor,
        stage_probs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        feat_map = self.conv_body(img)
        v_avg = torch.flatten(self.avg_pool(feat_map), 1)
        v_max = torch.flatten(self.max_pool(feat_map), 1)
        v_proj = self.pool_proj(torch.cat([v_avg, v_max], dim=1))

        aux_cls_logits = self.aux_cls_head(v_proj)

        cond_input = torch.cat([treat_onehot, stage_probs], dim=1)
        cond_vec = self.cond_embed(cond_input)
        v_modulated = self.film(v_proj, cond_vec)

        raw_rsl = self.rsl_head(torch.cat([v_modulated, cond_vec], dim=1))
        p_very_spoiled = stage_probs[:, 3:4]
        clamped_rsl = raw_rsl * (1.0 - (p_very_spoiled ** 2))
        return clamped_rsl, aux_cls_logits


def predict_cls_tta(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Average 4-view dihedral flip softmax probabilities for classification."""
    probs = [
        torch.softmax(model(x if dims is None else torch.flip(x, dims=dims)), dim=1)
        for dims in _TTA_FLIP_DIMS
    ]
    return sum(probs) / len(probs)


def predict_cascaded_rsl_tta(
    model: CascadedResNetRSL,
    x: torch.Tensor,
    treat: torch.Tensor,
    stage_probs: torch.Tensor,
) -> torch.Tensor:
    """Average 4-view dihedral flip predictions for cascaded RSL regression."""
    preds = [
        model(x if dims is None else torch.flip(x, dims=dims), treat, stage_probs)[0]
        for dims in _TTA_FLIP_DIMS
    ]
    return sum(preds) / len(preds)
