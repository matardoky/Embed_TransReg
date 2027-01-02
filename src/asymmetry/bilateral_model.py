"""Architecture équivariante `L <-> R` d'asymétrie bilatérale mammaire (`Run 0 / Run 1 / Run 2`).

Caractéristiques techniques :
- **Reproduction exacte du backbone `DINOv2 ViT-L/14 NB04`** via `DINOv2TimmMultiLevel` (import lecture seule),
  avec combinaison apprise (4 scalaires) des couches `(5, 11, 17, 23)` et `LoRA` conservateur (`blocs 18..23`, `r=4`).
- **Enrichissement haute fréquence `Lite-SPM`** (16-bit Multi-Window + CLAHE, `d=1/d=2`, `GroupNorm`, gate résiduel `γ`).
- **Zéro `BatchNorm`** dans toute l'architecture (`LayerNorm` / `GroupNorm` exclusivement) → stable à `B = 1` + accumulation.
- **Équivariance `L <-> R` exacte par construction** : `s_L(L, R) == s_R(R, L)` et `A_L(L, R) == A_R(R, L)`.
- **Interprétabilité intrinsèque** : cartes de chaleur `(A_L, A_R)` produites directement par le calcul du modèle (zéro Grad-CAM).
- **Support `forward_from_features`** : permet le déploiement sur features DINOv2 pré-extraites.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.multiview_4v.vitdet_v3_backbone import (
    DINOv2TimmMultiLevel,
    LayerNorm2d,
    MultiScaleSpiculeBlock,
)


@dataclass
class BilateralModelConfig:
    """Configuration complète et sérialisable pour `Run 0`, `Run 1` et `Run 2`."""

    run_preset: str = "run1_anat_mm_ms"
    model_name: str = "vit_large_patch14_dinov2.lvd142m"
    dinov2_ckpt_path: str = ""
    embed_dim: int = 1024
    proj_dim: int = 128
    num_heads: int = 4
    dropout: float = 0.20
    topk_patches: int = 6
    lse_tau: float = 2.0
    use_topk_pool: bool = True

    # Ablation flags (Run 0 -> Run 1 -> Run 2)
    use_anatomy_bias: bool = True
    use_kv_mask: bool = True
    use_spicule_block: bool = True
    use_multiscale: bool = True
    use_cc_mlo_concordance: bool = True
    use_null_token: bool = True
    use_lite_spm: bool = True
    use_lora: bool = False

    # Hyperparamètres géométriques / SPM / LoRA
    lambda_d_init: float = 4.5
    lambda_y_init: float = 3.0
    alpha_3d_init: float = -2.0  # tanh(softplus(-2.0)) ≈ 0.126 > 0 au démarrage
    concordance_sigma_dm: float = 0.12  # 1.2 cm en décimètres physiques (0.10 == 1.0 cm)
    spm_gate_init: float = 0.05
    lora_start_block: int = 18
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_dropout: float = 0.10
    use_grad_checkpoint: bool = True
    token_dropout_prob: float = 0.0
    pnl_jitter_std: float = 0.04  # ±4 mm en décimètres pendant l'entraînement
    y_jitter_std: float = 0.02

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_preset(cls, preset: str, **overrides: Any) -> "BilateralModelConfig":
        p = str(preset).lower().strip()
        if p in ("run0", "run0_baseline", "run0_baseline_frozen"):
            base = dict(
                run_preset="run0_baseline",
                use_anatomy_bias=False,
                use_kv_mask=False,
                use_spicule_block=False,
                use_multiscale=False,
                use_cc_mlo_concordance=False,
                use_null_token=False,
                use_lite_spm=True,
                use_lora=False,
                token_dropout_prob=0.0,
                pnl_jitter_std=0.0,
                y_jitter_std=0.0,
            )
        elif p in ("run1", "run1_anat_mm", "run1_anat_mm_ms", "run1_anat_mm_ms_frozen"):
            base = dict(
                run_preset="run1_anat_mm_ms",
                use_anatomy_bias=True,
                use_kv_mask=True,
                use_spicule_block=True,
                use_multiscale=True,
                use_cc_mlo_concordance=True,
                use_null_token=True,
                use_lite_spm=True,
                use_lora=False,
            )
        elif p in ("run2", "run2_lora", "run2_anat_mm_spm_lora"):
            base = dict(
                run_preset="run2_anat_mm_spm_lora",
                use_anatomy_bias=True,
                use_kv_mask=True,
                use_spicule_block=True,
                use_multiscale=True,
                use_cc_mlo_concordance=True,
                use_null_token=True,
                use_lite_spm=True,
                use_lora=True,
                lora_start_block=18,
                lora_rank=4,
                lora_alpha=8.0,
                lora_dropout=0.10,
            )
        else:
            raise ValueError(f"Preset inconnu : {preset!r} (attendu run0_baseline, run1_anat_mm_ms, run2_anat_mm_spm_lora)")
        base.update(overrides)
        return cls(**base)


class LiteSpatialPriorModule(nn.Module):
    """Module convolutionnel haute fréquence `Lite-SPM` (~155k params, 100 % GroupNorm, zéro BatchNorm).

    Extrait les microcalcifications et spicules depuis `x_spm` (CLAHE16 / Dense16 / Glob16)
    et s'aligne sur la grille cible `stride 28` avec un gate résiduel scalaire `γ_SPM`.
    """

    def __init__(self, in_ch: int = 3, out_ch: int = 128, gate_init: float = 0.05):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, out_ch),
            nn.GELU(),
        )
        self.spicule = MultiScaleSpiculeBlock(out_ch, groups=16)
        self.out_norm = LayerNorm2d(out_ch)
        self.gate = nn.Parameter(torch.full((1, out_ch, 1, 1), float(gate_init)))

    def forward(self, x_spm: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        h = self.spicule(self.stem(x_spm))
        if h.shape[-2:] != target_hw:
            h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)
        return self.gate * self.out_norm(h)


class SharedBilateralCrossAttention(nn.Module):
    """Attention croisée anatomique partagée `L -> R` et `R -> L` + scorer de dissimilarité local."""

    def __init__(
        self,
        dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.20,
        use_anatomy_bias: bool = True,
        use_kv_mask: bool = True,
        use_null_token: bool = True,
        lambda_d_init: float = 4.5,
        lambda_y_init: float = 3.0,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim ({dim}) doit être divisible par num_heads ({num_heads})"
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.use_anatomy_bias = bool(use_anatomy_bias)
        self.use_kv_mask = bool(use_kv_mask)
        self.use_null_token = bool(use_null_token)

        self.in_norm = nn.LayerNorm(self.dim)
        self.q_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.k_proj = nn.Linear(self.dim, self.dim, bias=False)
        self.v_proj = nn.Linear(self.dim, self.dim, bias=False)
        # Init identité : garantit diff = zq_n - recon == 0 dès l'époque 0 sur tissu symétrique
        nn.init.eye_(self.v_proj.weight)

        # Paramètres physiques positifs (softplus) par tête pour spécialisation multi-portée
        if self.use_anatomy_bias:
            stagger_d = torch.linspace(1.3, 0.7, self.num_heads) * float(lambda_d_init)
            stagger_y = torch.linspace(1.2, 0.8, self.num_heads) * float(lambda_y_init)
            self.raw_lambda_d = nn.Parameter(torch.log(torch.expm1(stagger_d.clamp(min=0.1))))
            self.raw_lambda_y = nn.Parameter(torch.log(torch.expm1(stagger_y.clamp(min=0.1))))
        else:
            self.register_parameter("raw_lambda_d", None)
            self.register_parameter("raw_lambda_y", None)

        # Token poubelle (dustbin) appris sans pénalité géométrique pour absorber les zones sans homologue
        if self.use_null_token:
            self.null_k = nn.Parameter(torch.empty(self.num_heads, 1, self.head_dim))
            nn.init.normal_(self.null_k, std=0.02)
            self.null_v = nn.Parameter(torch.zeros(self.num_heads, 1, self.head_dim))
            self.null_logit_bias = nn.Parameter(torch.full((self.num_heads, 1, 1), -1.0))
        else:
            self.register_parameter("null_k", None)
            self.register_parameter("null_v", None)
            self.register_parameter("null_logit_bias", None)

        scorer_in_dim = self.dim * 2 + (self.num_heads if self.use_null_token else 0)
        self.scorer = nn.Sequential(
            nn.Linear(scorer_in_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(64, 1),
        )
        # Télémétrie lecture-seule de la probabilité moyenne de rejet `null_kv` (aucun paramètre)
        self._last_p_null_q: float = 0.0
        self.last_p_null_lr: Tuple[float, float] = (0.0, 0.0)

    def _one_direction(
        self,
        f_q: torch.Tensor,  # (C, Hq, Wq)
        d_q: torch.Tensor,  # (Hq, Wq)
        y_q: torch.Tensor,  # (Hq, Wq)
        f_kv: torch.Tensor,  # (C, Hk, Wk)
        d_kv: torch.Tensor,  # (Hk, Wk)
        y_kv: torch.Tensor,  # (Hk, Wk)
        m_kv: torch.Tensor,  # (Hk, Wk) in {0, 1}
        m_q: Optional[torch.Tensor] = None,  # (Hq, Wq) optionnel pour télémétrie p_null
    ) -> torch.Tensor:
        """Calcule la carte de chaleur directionnelle `a_q` de forme `(Hq, Wq)`."""
        c, hq, wq = f_q.shape
        _, hk, wk = f_kv.shape
        nq = hq * wq
        nk = hk * wk

        zq_n = self.in_norm(f_q.flatten(1).transpose(0, 1))  # (Nq, C)
        zk_n = self.in_norm(f_kv.flatten(1).transpose(0, 1))  # (Nk, C)

        q = self.q_proj(zq_n).view(nq, self.num_heads, self.head_dim).permute(1, 0, 2)  # (H, Nq, Dh)
        k = self.k_proj(zk_n).view(nk, self.num_heads, self.head_dim).permute(1, 0, 2)  # (H, Nk, Dh)
        v = self.v_proj(zk_n).view(nk, self.num_heads, self.head_dim).permute(1, 0, 2)  # (H, Nk, Dh)

        # Calcul en float32 pour stabilité numérique sous bf16
        logits = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(float(self.head_dim))  # (H, Nq, Nk)

        if self.use_anatomy_bias and self.raw_lambda_d is not None and self.raw_lambda_y is not None:
            lam_d = F.softplus(self.raw_lambda_d).view(self.num_heads, 1, 1)
            lam_y = F.softplus(self.raw_lambda_y).view(self.num_heads, 1, 1)
            dd = torch.abs(d_q.reshape(1, nq, 1).float() - d_kv.reshape(1, 1, nk).float())
            dy = torch.abs(y_q.reshape(1, nq, 1).float() - y_kv.reshape(1, 1, nk).float())
            logits = logits - lam_d * dd - lam_y * dy

        n_valid_k = nk
        if self.use_kv_mask:
            valid_k = (m_kv.reshape(1, 1, nk) > 0.5)
            if bool(valid_k.any()):
                logits = logits.masked_fill(~valid_k, -1e4)
                n_valid_k = int(valid_k.sum().item())

        if (
            self.use_null_token
            and self.null_k is not None
            and self.null_v is not None
            and self.null_logit_bias is not None
        ):
            # Compensation de densité de grille log(N_valid_k / 256) : invariance s28/s56 & 640..800 px
            # sans annuler la pénalité anatomique locale (|Δd_PNL|, |Δy_rel|)
            log_density = math.log(max(n_valid_k, 1) / 256.0)
            logits_null = (
                torch.matmul(q.float(), self.null_k.float().transpose(-1, -2)) / math.sqrt(float(self.head_dim))
                + self.null_logit_bias.float()
                + log_density
            )  # (H, Nq, 1)
            logits_all = torch.cat([logits, logits_null], dim=-1)  # (H, Nq, Nk + 1)
            attn_all = torch.softmax(logits_all, dim=-1).to(v.dtype)
            attn_real = attn_all[..., :nk]
            attn_null = attn_all[..., nk:]  # (H, Nq, 1)
            recon = (
                torch.matmul(attn_real, v) + attn_null * self.null_v.to(v.dtype)
            ).permute(1, 0, 2).reshape(nq, c)  # (Nq, C)
            diff = zq_n - recon
            p_null = attn_null.squeeze(-1).transpose(0, 1).to(diff.dtype)  # (Nq, H)
            if m_q is not None and self.use_kv_mask:
                valid_q = m_q.reshape(-1) > 0.5
                p_null_sub = p_null[valid_q] if bool(valid_q.any()) else p_null
            else:
                p_null_sub = p_null
            self._last_p_null_q = float(p_null_sub.detach().float().mean().item())
            feat_pair = torch.cat([diff, torch.abs(diff), p_null], dim=-1)  # (Nq, 2C + H)
        else:
            attn = torch.softmax(logits, dim=-1).to(v.dtype)
            recon = torch.matmul(attn, v).permute(1, 0, 2).reshape(nq, c)  # (Nq, C)
            diff = zq_n - recon
            self._last_p_null_q = 0.0
            feat_pair = torch.cat([diff, torch.abs(diff)], dim=-1)  # (Nq, 2C)

        heatmap = self.scorer(feat_pair).squeeze(-1).view(hq, wq)
        return heatmap

    def forward(
        self,
        f_l: torch.Tensor,
        d_l: torch.Tensor,
        y_l: torch.Tensor,
        m_l: torch.Tensor,
        f_r: torch.Tensor,
        d_r: torch.Tensor,
        y_r: torch.Tensor,
        m_r: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Retourne `(heatmap_L, heatmap_R)` de manière strictement équivariante `L <-> R`."""
        a_l = self._one_direction(f_l, d_l, y_l, f_r, d_r, y_r, m_r, m_q=m_l)
        p_null_l = self._last_p_null_q
        a_r = self._one_direction(f_r, d_r, y_r, f_l, d_l, y_l, m_l, m_q=m_r)
        p_null_r = self._last_p_null_q
        self.last_p_null_lr = (p_null_l, p_null_r)
        return a_l, a_r


def _downsample_maps_2x(
    feat: torch.Tensor,
    d_map: torch.Tensor,
    y_map: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Réduit `(C, H, W)` et cartes `(H, W)` d'un facteur 2 (masqué par `mask` pour éviter la dilution air)."""
    c, h, w = feat.shape
    if h < 4 or w < 4:
        return feat, d_map, y_map, mask
    # Assurer dimensions paires par padding minimal
    ph = h % 2
    pw = w % 2
    f4 = F.pad(feat.unsqueeze(0), (0, pw, 0, ph), mode="replicate")
    m4 = F.pad(mask.unsqueeze(0).unsqueeze(0), (0, pw, 0, ph), mode="constant", value=0.0)
    d4 = F.pad(d_map.unsqueeze(0).unsqueeze(0), (0, pw, 0, ph), mode="replicate")
    y4 = F.pad(y_map.unsqueeze(0).unsqueeze(0), (0, pw, 0, ph), mode="replicate")

    m_sum = F.avg_pool2d(m4, kernel_size=2, stride=2)
    valid = (m_sum > 0.125).to(m4.dtype)
    denom = m_sum.clamp(min=1e-4)

    f_pool_masked = F.avg_pool2d(f4 * m4, kernel_size=2, stride=2) / denom
    f_pool_raw = F.avg_pool2d(f4, kernel_size=2, stride=2)
    f_out = torch.where(valid > 0.5, f_pool_masked, f_pool_raw).squeeze(0)

    d_out = torch.where(valid > 0.5, F.avg_pool2d(d4 * m4, 2, 2) / denom, F.avg_pool2d(d4, 2, 2)).squeeze(0).squeeze(0)
    y_out = torch.where(valid > 0.5, F.avg_pool2d(y4 * m4, 2, 2) / denom, F.avg_pool2d(y4, 2, 2)).squeeze(0).squeeze(0)
    m_out = valid.squeeze(0).squeeze(0)
    return f_out, d_out, y_out, m_out


class BilateralAsymmetryNet(nn.Module):
    """Réseau complet d'asymétrie bilatérale `L <-> R` (`DINOv2 NB04` + option `Lite-SPM` + `LoRA`)."""

    def __init__(
        self,
        config: BilateralModelConfig,
        vit_model_override: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.config = config

        # 1. Backbone DINOv2 ViT-L/14 (reproduction stricte de vitdet_v3_backbone)
        self.backbone = DINOv2TimmMultiLevel(
            model_name=config.model_name,
            ckpt_path=config.dinov2_ckpt_path,
            use_lora=bool(config.use_lora),
            lora_start_block=int(config.lora_start_block),
            lora_rank=int(config.lora_rank),
            lora_alpha=float(config.lora_alpha),
            lora_dropout=float(config.lora_dropout),
            use_mlp_lora=False,  # Conservateur pour 208 cancers : Attn qkv/proj uniquement
            freeze_first_blocks=int(config.lora_start_block),
            train_pos_embed=False,
            drop_path_rate=0.15 if config.use_lora else 0.0,
            fuse_layers=(5, 11, 17, 23),
            use_grad_checkpoint=bool(config.use_grad_checkpoint),
            vit_model_override=vit_model_override,
        )
        # Par défaut, démarrer gelé si use_lora=False, ou activable via set_lora_trainable()
        self.backbone.set_progressive_freeze_stage(int(config.lora_start_block) if config.use_lora else None)

        # Combinaison légère (4 scalaires) des 4 niveaux DINOv2 (5, 11, 17, 23)
        self.level_weights = nn.Parameter(torch.tensor([0.0, 0.1, 0.3, 0.6], dtype=torch.float32))

        # 2. Étage 1 : Projection 1024 -> 128 + AvgPool2d(2, 2) -> stride 28
        self.proj = nn.Sequential(
            LayerNorm2d(int(config.embed_dim)),
            nn.Conv2d(int(config.embed_dim), int(config.proj_dim), kernel_size=1, bias=False),
            LayerNorm2d(int(config.proj_dim)),
            nn.GELU(),
        )

        # 2b. Lite-SPM haute fréquence 16-bit (Run 2)
        self.lite_spm = (
            LiteSpatialPriorModule(in_ch=3, out_ch=int(config.proj_dim), gate_init=float(config.spm_gate_init))
            if config.use_lite_spm
            else None
        )

        # 3. Étage 2 : Enrichissement spatial local (Run 1 & Run 2)
        self.spicule_block = (
            MultiScaleSpiculeBlock(int(config.proj_dim), groups=16) if config.use_spicule_block else None
        )

        # 4. Étage 3 : Cross-Attention bilatérale partagée + Scorer local -> Heatmap
        self.bilateral_xattn = SharedBilateralCrossAttention(
            dim=int(config.proj_dim),
            num_heads=int(config.num_heads),
            dropout=float(config.dropout),
            use_anatomy_bias=bool(config.use_anatomy_bias),
            use_kv_mask=bool(config.use_kv_mask),
            use_null_token=bool(config.use_null_token),
            lambda_d_init=float(config.lambda_d_init),
            lambda_y_init=float(config.lambda_y_init),
        )

        # Poids de fusion multi-échelle (s28 local + s56 régional)
        if config.use_multiscale:
            self.scale_logits = nn.Parameter(torch.tensor([0.5, 0.0], dtype=torch.float32))
        else:
            self.register_parameter("scale_logits", None)

        # Bonus de concordance physique 3D CC <-> MLO (amplification strictement positive via tanh(softplus(alpha_3d)))
        if config.use_cc_mlo_concordance:
            self.alpha_3d = nn.Parameter(torch.tensor(float(config.alpha_3d_init), dtype=torch.float32))
        else:
            self.register_parameter("alpha_3d", None)

        # Température douce du pooling examen LogSumExp(s_L, s_R)
        self.exam_lse_beta = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def set_lora_trainable(self, active: bool) -> None:
        """Active ou gèle les adaptateurs LoRA (Phase 1 LP vs Phase 2 FT)."""
        if not self.config.use_lora:
            self.backbone.set_progressive_freeze_stage(None)
            return
        self.backbone.set_progressive_freeze_stage(int(self.config.lora_start_block) if active else None)

    def extract_backbone_grid14(self, image_6ch: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extrait la grille DINOv2 `stride 14` `(1, C, H14, W14)` + renvoie `x_spm` `(1, 3, H, W)`."""
        if image_6ch.ndim == 3:
            image_6ch = image_6ch.unsqueeze(0)
        x_dino = image_6ch[:, :3]
        x_spm = image_6ch[:, 3:6] if image_6ch.shape[1] >= 6 else x_dino
        feats_tuple, _ = self.backbone(x_dino)
        w = torch.softmax(self.level_weights, dim=0)
        fused = sum(w[i] * feats_tuple[i] for i in range(len(feats_tuple)))
        return fused, x_spm

    def _encode_view_to_s28(
        self,
        grid14: torch.Tensor,
        x_spm: Optional[torch.Tensor],
        d_pnl_map: torch.Tensor,
        y_rel_map: torch.Tensor,
        kv_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Projette `stride 14 -> stride 28`, injecte `Lite-SPM` + `MultiScaleSpiculeBlock` et aligne les cartes."""
        z14 = self.proj(grid14)  # (1, 128, H14, W14)
        _, _, h14, w14 = z14.shape
        if h14 >= 2 and w14 >= 2:
            z28 = F.avg_pool2d(z14, kernel_size=2, stride=2, ceil_mode=True)
        else:
            z28 = z14

        h28, w28 = int(z28.shape[-2]), int(z28.shape[-1])
        if self.lite_spm is not None and x_spm is not None:
            z28 = z28 + self.lite_spm(x_spm, target_hw=(h28, w28))

        if self.spicule_block is not None:
            z28 = self.spicule_block(z28)

        # Alignement des cartes anatomiques sur (h28, w28)
        d28 = F.interpolate(
            d_pnl_map.unsqueeze(0).unsqueeze(0).float(), size=(h28, w28), mode="bilinear", align_corners=False
        ).squeeze(0).squeeze(0)
        y28 = F.interpolate(
            y_rel_map.unsqueeze(0).unsqueeze(0).float(), size=(h28, w28), mode="bilinear", align_corners=False
        ).squeeze(0).squeeze(0)
        m28 = (
            F.interpolate(
                kv_mask.unsqueeze(0).unsqueeze(0).float(), size=(h28, w28), mode="nearest"
            ).squeeze(0).squeeze(0) > 0.5
        ).float()

        # Token Dropout optionnel appliqué uniquement sur m28 (jamais de mise à zéro/rééchelonnage de z28)
        if self.training and self.config.token_dropout_prob > 0.0:
            keep = (torch.rand_like(m28) >= float(self.config.token_dropout_prob)).float()
            m28_drop = m28 * keep
            if bool((m28_drop > 0.5).any()):
                m28 = m28_drop

        # Jitter anatomique continu en entraînement (robustesse au positionnement)
        if self.training and self.config.use_anatomy_bias:
            if self.config.pnl_jitter_std > 0.0:
                d28 = (d28 + torch.randn((), device=d28.device) * float(self.config.pnl_jitter_std)).clamp(0.0, 3.5)
            if self.config.y_jitter_std > 0.0:
                y28 = (y28 + torch.randn((), device=y28.device) * float(self.config.y_jitter_std)).clamp(0.0, 1.0)

        return z28.squeeze(0), d28, y28, m28

    def _pool_heatmap_and_peak_dpnl(
        self,
        heatmap: torch.Tensor,  # (H, W)
        d_map: torch.Tensor,  # (H, W)
        mask: torch.Tensor,  # (H, W)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pooling focalisé (`Top-K Mean` / `LogSumExp`) + profondeur `d_PNL` du pic d'asymétrie."""
        flat_a = heatmap.reshape(-1)
        flat_d = d_map.reshape(-1)
        if self.config.use_kv_mask:
            valid = mask.reshape(-1) > 0.5
            if bool(valid.any()):
                vals = flat_a[valid]
                ds = flat_d[valid]
            else:
                vals = flat_a
                ds = flat_d
        else:
            vals = flat_a
            ds = flat_d

        if self.config.use_topk_pool:
            k = min(int(self.config.topk_patches), int(vals.numel()))
            top_vals, top_idx = torch.topk(vals.float(), k=max(1, k))
            score = top_vals.mean()
            w_peak = torch.softmax(top_vals * 2.0, dim=0)
            d_peak = (w_peak * ds[top_idx].float()).sum()
        else:
            tau = max(float(self.config.lse_tau), 0.1)
            score = (torch.logsumexp(vals.float() * tau, dim=0) - math.log(float(vals.numel()))) / tau
            w_peak = torch.softmax(vals.float() * tau, dim=0)
            d_peak = (w_peak * ds.float()).sum()
        return score.to(heatmap.dtype), d_peak

    def _compare_pair(
        self,
        z_l: torch.Tensor,
        d_l: torch.Tensor,
        y_l: torch.Tensor,
        m_l: torch.Tensor,
        z_r: torch.Tensor,
        d_r: torch.Tensor,
        y_r: torch.Tensor,
        m_r: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compare une paire bilatérale `(L, R)` à 1 ou 2 échelles (`s28` + `s56`)."""
        a_l_28, a_r_28 = self.bilateral_xattn(z_l, d_l, y_l, m_l, z_r, d_r, y_r, m_r)
        p_null_l_28, p_null_r_28 = self.bilateral_xattn.last_p_null_lr

        if self.config.use_multiscale and self.scale_logits is not None:
            zl56, dl56, yl56, ml56 = _downsample_maps_2x(z_l, d_l, y_l, m_l)
            zr56, dr56, yr56, mr56 = _downsample_maps_2x(z_r, d_r, y_r, m_r)
            a_l_56, a_r_56 = self.bilateral_xattn(zl56, dl56, yl56, ml56, zr56, dr56, yr56, mr56)
            a_l_56_up = F.interpolate(
                a_l_56.unsqueeze(0).unsqueeze(0), size=a_l_28.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze(0).squeeze(0)
            a_r_56_up = F.interpolate(
                a_r_56.unsqueeze(0).unsqueeze(0), size=a_r_28.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze(0).squeeze(0)
            sw = torch.softmax(self.scale_logits, dim=0)
            a_l = sw[0] * a_l_28 + sw[1] * a_l_56_up
            a_r = sw[0] * a_r_28 + sw[1] * a_r_56_up
        else:
            a_l, a_r = a_l_28, a_r_28

        # Appliquer un masquage visuel propre (hors masque = valeur min) pour l'interprétation
        s_l, d_peak_l = self._pool_heatmap_and_peak_dpnl(a_l, d_l, m_l)
        s_r, d_peak_r = self._pool_heatmap_and_peak_dpnl(a_r, d_r, m_r)
        return {
            "score_l": s_l,
            "score_r": s_r,
            "d_peak_l": d_peak_l,
            "d_peak_r": d_peak_r,
            "p_null_l": torch.tensor(p_null_l_28, device=s_l.device, dtype=torch.float32),
            "p_null_r": torch.tensor(p_null_r_28, device=s_r.device, dtype=torch.float32),
            "heatmap_l": a_l,
            "heatmap_r": a_r,
        }

    @torch.no_grad()
    def get_internal_telemetry(self) -> Dict[str, Any]:
        """Retourne un instantané JSON-sérialisable des priors, poids et gates internes (pour analyse v2)."""
        lw = torch.softmax(self.level_weights.detach().float(), dim=0).cpu().tolist()
        sw = (
            torch.softmax(self.scale_logits.detach().float(), dim=0).cpu().tolist()
            if self.scale_logits is not None
            else None
        )
        lam_d = (
            F.softplus(self.bilateral_xattn.raw_lambda_d.detach().float()).cpu().tolist()
            if self.bilateral_xattn.raw_lambda_d is not None
            else None
        )
        lam_y = (
            F.softplus(self.bilateral_xattn.raw_lambda_y.detach().float()).cpu().tolist()
            if self.bilateral_xattn.raw_lambda_y is not None
            else None
        )
        null_heads = (
            self.bilateral_xattn.null_logit_bias.detach().float().reshape(-1).cpu().tolist()
            if self.bilateral_xattn.null_logit_bias is not None
            else None
        )
        beta_val = float(F.softplus(self.exam_lse_beta.detach().float()).clamp(min=0.5, max=10.0).item())
        bonus_3d_val = (
            round(float(torch.tanh(F.softplus(self.alpha_3d.detach().float())).item()), 4)
            if self.alpha_3d is not None
            else None
        )
        spm_gate_val = (
            round(float(self.lite_spm.gate.detach().float().abs().mean().item()), 4)
            if self.lite_spm is not None
            else None
        )
        return {
            "level_weights": [round(float(x), 4) for x in lw],
            "scale_weights": [round(float(x), 4) for x in sw] if sw is not None else None,
            "lambda_d_heads": [round(float(x), 3) for x in lam_d] if lam_d is not None else None,
            "lambda_y_heads": [round(float(x), 3) for x in lam_y] if lam_y is not None else None,
            "null_bias_heads": [round(float(x), 3) for x in null_heads] if null_heads is not None else None,
            "null_bias_mean": round(float(sum(null_heads) / len(null_heads)), 4) if null_heads else None,
            "bonus_3d": bonus_3d_val,
            "spm_gate_abs_mean": spm_gate_val,
            "exam_lse_beta": round(beta_val, 4),
        }

    def forward_from_features(
        self,
        views_feats: Mapping[str, Mapping[str, torch.Tensor]],
        return_heatmaps: bool = False,
    ) -> Dict[str, Any]:
        """Forward directement depuis des grilles `grid14` (déploiement sur features pré-extraites)."""
        enc: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for vkey in ("L_CC", "R_CC", "L_MLO", "R_MLO"):
            vd = views_feats[vkey]
            enc[vkey] = self._encode_view_to_s28(
                grid14=vd["grid14"],
                x_spm=vd.get("x_spm"),
                d_pnl_map=vd["d_pnl_map"],
                y_rel_map=vd["y_rel_map"],
                kv_mask=vd["kv_eroded_mask"],
            )

        cc_res = self._compare_pair(*enc["L_CC"], *enc["R_CC"])
        mlo_res = self._compare_pair(*enc["L_MLO"], *enc["R_MLO"])

        s_l = 0.5 * (cc_res["score_l"] + mlo_res["score_l"])
        s_r = 0.5 * (cc_res["score_r"] + mlo_res["score_r"])

        conc_bonus_l = torch.zeros((), device=s_l.device, dtype=torch.float32)
        conc_bonus_r = torch.zeros((), device=s_r.device, dtype=torch.float32)
        if self.config.use_cc_mlo_concordance and self.alpha_3d is not None:
            sigma = max(float(self.config.concordance_sigma_dm), 1e-3)
            gate_l = torch.sigmoid(cc_res["score_l"].float()) * torch.sigmoid(mlo_res["score_l"].float())
            gate_r = torch.sigmoid(cc_res["score_r"].float()) * torch.sigmoid(mlo_res["score_r"].float())
            conc_l = gate_l * torch.exp(-torch.abs(cc_res["d_peak_l"].float() - mlo_res["d_peak_l"].float()) / sigma)
            conc_r = gate_r * torch.exp(-torch.abs(cc_res["d_peak_r"].float() - mlo_res["d_peak_r"].float()) / sigma)
            # Amplification strictement positive bornée dans (0, 1) (jamais de pénalité < 0)
            bonus_scale = torch.tanh(torch.nn.functional.softplus(self.alpha_3d.float()))
            b_l = bonus_scale * conc_l
            b_r = bonus_scale * conc_r
            conc_bonus_l = b_l.detach()
            conc_bonus_r = b_r.detach()
            s_l = s_l + b_l.to(s_l.dtype)
            s_r = s_r + b_r.to(s_r.dtype)

        beta = F.softplus(self.exam_lse_beta).clamp(min=0.5, max=10.0)
        stacked_lr = torch.stack([s_l, s_r], dim=0).float()
        s_exam = (torch.logsumexp(stacked_lr * beta, dim=0) - math.log(2.0)) / beta

        z0 = torch.zeros((), device=s_l.device, dtype=torch.float32)
        out: Dict[str, Any] = {
            "logit_exam": s_exam.to(s_l.dtype),
            "logit_left": s_l,
            "logit_right": s_r,
            "logit_L_CC": cc_res["score_l"],
            "logit_R_CC": cc_res["score_r"],
            "logit_L_MLO": mlo_res["score_l"],
            "logit_R_MLO": mlo_res["score_r"],
            "d_peak_L_CC_dm": cc_res["d_peak_l"].detach(),
            "d_peak_R_CC_dm": cc_res["d_peak_r"].detach(),
            "d_peak_L_MLO_dm": mlo_res["d_peak_l"].detach(),
            "d_peak_R_MLO_dm": mlo_res["d_peak_r"].detach(),
            "p_null_L_CC": cc_res.get("p_null_l", z0).detach(),
            "p_null_R_CC": cc_res.get("p_null_r", z0).detach(),
            "p_null_L_MLO": mlo_res.get("p_null_l", z0).detach(),
            "p_null_R_MLO": mlo_res.get("p_null_r", z0).detach(),
            "conc_bonus_L": conc_bonus_l,
            "conc_bonus_R": conc_bonus_r,
            "delta_dpnl_L_dm": torch.abs(cc_res["d_peak_l"] - mlo_res["d_peak_l"]).detach(),
            "delta_dpnl_R_dm": torch.abs(cc_res["d_peak_r"] - mlo_res["d_peak_r"]).detach(),
        }
        if return_heatmaps:
            out["heatmaps"] = {
                "L_CC": cc_res["heatmap_l"],
                "R_CC": cc_res["heatmap_r"],
                "L_MLO": mlo_res["heatmap_l"],
                "R_MLO": mlo_res["heatmap_r"],
            }
        return out

    def forward(
        self,
        views: Mapping[str, Mapping[str, torch.Tensor]],
        return_heatmaps: bool = False,
    ) -> Dict[str, Any]:
        """Forward end-to-end depuis un examen 4 vues (`L_CC, R_CC, L_MLO, R_MLO`)."""
        views_feats: Dict[str, Dict[str, torch.Tensor]] = {}
        for vkey in ("L_CC", "R_CC", "L_MLO", "R_MLO"):
            vd = views[vkey]
            grid14, x_spm = self.extract_backbone_grid14(vd["image_6ch"])
            views_feats[vkey] = {
                "grid14": grid14,
                "x_spm": x_spm,
                "d_pnl_map": vd["d_pnl_map"],
                "y_rel_map": vd["y_rel_map"],
                "kv_eroded_mask": vd["kv_eroded_mask"],
            }
        return self.forward_from_features(views_feats, return_heatmaps=return_heatmaps)


class BilateralAsymmetryLoss(nn.Module):
    """Perte composite : BCE examen + BCE latérale `(y_L, y_R)` + Ranking intra-patiente `s_ipsi > s_contra`."""

    def __init__(
        self,
        lambda_side: float = 0.75,
        lambda_rank: float = 0.50,
        rank_margin: float = 1.0,
        pos_weight_exam: float = 1.5,
        pos_weight_side: float = 2.0,
        label_smoothing: float = 0.02,
    ):
        super().__init__()
        self.lambda_side = float(lambda_side)
        self.lambda_rank = float(lambda_rank)
        self.rank_margin = float(rank_margin)
        self.pos_weight_exam = float(pos_weight_exam)
        self.pos_weight_side = float(pos_weight_side)
        self.label_smoothing = float(label_smoothing)

    def _bce(self, logit: torch.Tensor, target: float, pos_weight: float) -> torch.Tensor:
        eps = self.label_smoothing
        t = target * (1.0 - eps) + 0.5 * eps
        tgt = torch.tensor(t, device=logit.device, dtype=torch.float32)
        pw = torch.tensor(pos_weight, device=logit.device, dtype=torch.float32)
        return F.binary_cross_entropy_with_logits(logit.float(), tgt, pos_weight=pw)

    def forward(
        self,
        outputs: Mapping[str, torch.Tensor],
        y_exam: int,
        y_left: int,
        y_right: int,
    ) -> Dict[str, torch.Tensor]:
        l_exam = self._bce(outputs["logit_exam"], float(y_exam), self.pos_weight_exam)
        l_left = self._bce(outputs["logit_left"], float(y_left), self.pos_weight_side)
        l_right = self._bce(outputs["logit_right"], float(y_right), self.pos_weight_side)
        l_side = 0.5 * (l_left + l_right)

        # Marge intra-patiente uniquement sur cancers strictement unilatéraux (annule âge & constructeur)
        if self.lambda_rank > 0.0 and (int(y_left) != int(y_right)):
            if int(y_left) == 1:
                diff = outputs["logit_left"].float() - outputs["logit_right"].float()
            else:
                diff = outputs["logit_right"].float() - outputs["logit_left"].float()
            l_rank = F.relu(self.rank_margin - diff)
        else:
            l_rank = torch.zeros((), device=outputs["logit_exam"].device, dtype=torch.float32)

        total = l_exam + self.lambda_side * l_side + self.lambda_rank * l_rank
        return {
            "loss": total,
            "loss_exam": l_exam.detach(),
            "loss_side": l_side.detach(),
            "loss_rank": l_rank.detach(),
        }


def count_parameters_breakdown(model: BilateralAsymmetryNet) -> Dict[str, int]:
    """Retourne le décompte exact des paramètres entraînables par composant."""
    groups = {"backbone_lora": 0, "lite_spm": 0, "head": 0, "total_trainable": 0, "total_all": 0}
    for name, p in model.named_parameters():
        n = int(p.numel())
        groups["total_all"] += n
        if not p.requires_grad:
            continue
        groups["total_trainable"] += n
        if name.startswith("backbone.model."):
            groups["backbone_lora"] += n
        elif name.startswith("lite_spm."):
            groups["lite_spm"] += n
        else:
            groups["head"] += n
    return groups
