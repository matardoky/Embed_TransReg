"""Backbone autonome 08f v3 (DINOv2 ViT-L/14 + LoRA hybride + SPM v3 + Unpack-then-Align MultiScaleFPN).

Fournit :
- parité exacte avec `08f_detection_dinov2_vitdet_faster_rcnn_v3.ipynb` (sans parsing `.ipynb` fragile) ;
- méthode `set_progressive_freeze_stage(min_lora_block)` pour le dégel progressif LoRA en 3 paliers
  (`None` = LP 100 % gelé -> `16` = LoRA profonds 16..23 -> `5` = LoRA complets 5..23) ;
- imports `detectron2` et `timm` paresseux pour permettre les tests unitaires PyTorch CPU purs.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt


def _sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as _f:
        for ch in iter(lambda: _f.read(8 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()[:16]


class LayerNorm2d(nn.Module):
    """LayerNorm channel-first identique à `detectron2.layers.get_norm('LN', C)` (sans dépendance D2)."""

    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


def _make_ln2d(channels: int) -> nn.Module:
    try:
        from detectron2.layers import get_norm
        return get_norm("LN", channels)
    except ImportError:
        return LayerNorm2d(channels)


class LoRALinear(nn.Module):
    """Adaptateur LoRA sur couches linéaires ViT (attn qkv/proj et mlp fc1/fc2)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = float(alpha) / float(r)
        self.drop = nn.Dropout(float(dropout))
        self.lora_A = nn.Parameter(torch.empty(int(r), base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, int(r)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * self.scale
        return base_out + lora_out.to(base_out.dtype)


class MultiScaleSpiculeBlock(nn.Module):
    """Branche parallèle d=1 (bords fins) + d=2 dilatée (spicules / distorsions architecturales)."""

    def __init__(self, channels: int, groups: int = 16):
        super().__init__()
        c = int(channels)
        assert c % 2 == 0, f"channels must be even, got {c}"
        half = c // 2
        g = min(int(groups), c)
        while c % g != 0 and g > 1:
            g -= 1
        self.b1 = nn.Conv2d(c, half, kernel_size=3, padding=1, dilation=1, bias=False)
        self.b2 = nn.Conv2d(c, half, kernel_size=3, padding=2, dilation=2, bias=False)
        self.gn1 = nn.GroupNorm(g, c)
        self.act1 = nn.GELU()
        self.pw = nn.Conv2d(c, c, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(g, c)
        self.act2 = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x)], dim=1)
        h = self.act1(self.gn1(h))
        h = self.gn2(self.pw(h))
        return self.act2(x + h)


class SpatialPriorModule(nn.Module):
    """SPM v3 haute fréquence (strides 4, 8, 16 uniquement — sans s32->p5) sur Multi-Window 16-bit."""

    def __init__(self, in_ch: int = 3, out_ch: int = 256, gate_init: float = 0.10):
        super().__init__()
        self.s4 = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.s4_res = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
        )
        self.s8_down = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 128), nn.GELU(),
        )
        self.s8_ms = MultiScaleSpiculeBlock(128, groups=16)

        self.s16_down = nn.Sequential(
            nn.Conv2d(128, 192, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(16, 192), nn.GELU(),
        )
        self.s16_ms = MultiScaleSpiculeBlock(192, groups=16)

        self.proj2 = nn.Sequential(nn.Conv2d(64, out_ch, 1, bias=False), _make_ln2d(out_ch))
        self.proj3 = nn.Sequential(nn.Conv2d(128, out_ch, 1, bias=False), _make_ln2d(out_ch))
        self.proj4 = nn.Sequential(nn.Conv2d(192, out_ch, 1, bias=False), _make_ln2d(out_ch))

        self.g2 = nn.Parameter(torch.full((1, out_ch, 1, 1), float(gate_init)))
        self.g3 = nn.Parameter(torch.full((1, out_ch, 1, 1), float(gate_init)))
        self.g4 = nn.Parameter(torch.full((1, out_ch, 1, 1), float(gate_init)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c2 = self.s4(x)
        c2 = c2 + self.s4_res(c2)
        c3 = self.s8_ms(self.s8_down(c2))
        c4 = self.s16_ms(self.s16_down(c3))
        return (
            self.g2 * self.proj2(c2),
            self.g3 * self.proj3(c3),
            self.g4 * self.proj4(c4),
        )


class ResidualFPNBlock(nn.Module):
    """Bloc de fusion FPN non-linéaire à variance bornée et sortie signée (RPN/ROIAlign)."""

    def __init__(self, channels: int = 256, layer_scale_init: float = 0.20):
        super().__init__()
        self.pre_norm = _make_ln2d(channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm1 = _make_ln2d(channels)
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = _make_ln2d(channels)
        self.gamma = nn.Parameter(torch.full((1, channels, 1, 1), float(layer_scale_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_n = self.pre_norm(x)
        h = self.norm2(self.conv2(self.act(self.norm1(self.conv1(x_n)))))
        return x_n + self.gamma * h


def _align_from_grid14(
    feat: torch.Tensor,
    out_h: int,
    out_w: int,
    h_14: int,
    w_14: int,
    target_stride: float,
) -> torch.Tensor:
    """Aligne une carte dépliée sur grille native 14x14 vers les centres exacts (v+0.5)*target_stride."""
    b = feat.shape[0]
    gy = (2.0 * ((torch.arange(out_h, device=feat.device, dtype=torch.float32) + 0.5) * float(target_stride)) / float(h_14)) - 1.0
    gx = (2.0 * ((torch.arange(out_w, device=feat.device, dtype=torch.float32) + 0.5) * float(target_stride)) / float(w_14)) - 1.0
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    sg = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    return F.grid_sample(
        feat.float(),
        sg,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    ).to(feat.dtype).contiguous()


def _inject_hybrid_lora(
    blocks: nn.ModuleList,
    lora_start_block: int,
    lora_rank: int,
    lora_alpha: float,
    lora_dropout: float,
    use_mlp_lora: bool,
    mlp_lora_start_block: int,
    mlp_lora_rank: int,
    mlp_lora_alpha: float,
    mlp_lora_dropout: float,
) -> None:
    """Injecte LoRA hybride (Attn dès `lora_start_block` + MLP dès `mlp_lora_start_block`)."""
    depth = len(blocks)
    start = max(0, min(int(lora_start_block), depth))
    for idx in range(start, depth):
        blk = blocks[idx]
        blk.attn.qkv = LoRALinear(blk.attn.qkv, r=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
        blk.attn.proj = LoRALinear(blk.attn.proj, r=lora_rank, alpha=lora_alpha, dropout=lora_dropout)
        if use_mlp_lora and idx >= int(mlp_lora_start_block):
            for mlp_attr in ("fc1", "fc2"):
                sub = getattr(blk.mlp, mlp_attr, None)
                if isinstance(sub, nn.Linear):
                    setattr(
                        blk.mlp,
                        mlp_attr,
                        LoRALinear(sub, r=mlp_lora_rank, alpha=mlp_lora_alpha, dropout=mlp_lora_dropout),
                    )


class DINOv2TimmMultiLevel(nn.Module):
    """Backbone DINOv2 ViT-L/14 natif (08f v3) avec dégel progressif LoRA par palier."""

    def __init__(
        self,
        model_name: str = "vit_large_patch14_dinov2.lvd142m",
        ckpt_path: str = "",
        use_lora: bool = True,
        lora_start_block: int = 5,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        use_mlp_lora: bool = True,
        mlp_lora_start_block: int = 16,
        mlp_lora_rank: int = 8,
        mlp_lora_alpha: float = 16.0,
        mlp_lora_dropout: float = 0.10,
        freeze_first_blocks: int = 18,
        train_pos_embed: bool = False,
        drop_path_rate: float = 0.25,
        fuse_layers: Sequence[int] = (5, 11, 17, 23),
        use_grad_checkpoint: bool = True,
        vit_model_override: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.model_name = str(model_name)
        self.use_lora = bool(use_lora)
        self.lora_start_block = max(0, int(lora_start_block))
        self.use_mlp_lora = bool(use_mlp_lora)
        self.mlp_lora_start_block = max(0, int(mlp_lora_start_block))
        self.freeze_first_blocks = max(0, int(freeze_first_blocks))
        self.train_pos_embed = bool(train_pos_embed)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.lp_frozen = False

        if vit_model_override is not None:
            self.model = vit_model_override
        else:
            import timm

            self.model = timm.create_model(
                self.model_name,
                pretrained=(not bool(ckpt_path and os.path.isfile(ckpt_path))),
                img_size=518,
                dynamic_img_size=True,
                num_classes=0,
                drop_path_rate=float(drop_path_rate),
            )
            if ckpt_path and os.path.isfile(ckpt_path):
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                sd = (
                    ck["teacher_backbone_state_dict"]
                    if (isinstance(ck, dict) and "teacher_backbone_state_dict" in ck)
                    else (ck["model"] if (isinstance(ck, dict) and "model" in ck) else ck)
                )
                self.model.load_state_dict(sd, strict=True)
                print(f"✅ DINOv2 NB04 chargé strict=True : {ckpt_path} (SHA256={_sha256_short(ckpt_path)})")

        self.native_patch_size = int(self.model.patch_embed.patch_size[0])
        if hasattr(self.model.patch_embed, "dynamic_img_pad"):
            self.model.patch_embed.dynamic_img_pad = False
        self.embed_dim = int(self.model.embed_dim)
        self.depth = len(self.model.blocks)
        self.num_prefix_tokens = int(getattr(self.model, "num_prefix_tokens", 1))

        valid_layers = tuple(sorted({int(i) for i in fuse_layers if 0 <= int(i) < self.depth}))
        assert len(valid_layers) == 4, f"❌ Attendu 4 couches dans FUSE_LAYERS pour p2..p5, reçu : {valid_layers}"
        self.fuse_layers = valid_layers
        self._fuse_set = set(valid_layers)

        for p in self.model.parameters():
            p.requires_grad = False

        if self.use_lora:
            self.first_trainable_block = min(self.lora_start_block, self.depth)
            _inject_hybrid_lora(
                blocks=self.model.blocks,
                lora_start_block=self.lora_start_block,
                lora_rank=lora_rank,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
                use_mlp_lora=self.use_mlp_lora,
                mlp_lora_start_block=self.mlp_lora_start_block,
                mlp_lora_rank=mlp_lora_rank,
                mlp_lora_alpha=mlp_lora_alpha,
                mlp_lora_dropout=mlp_lora_dropout,
            )
        else:
            self.first_trainable_block = min(self.freeze_first_blocks, self.depth)
            for idx in range(self.first_trainable_block, self.depth):
                for p in self.model.blocks[idx].parameters():
                    p.requires_grad = True

        self.current_min_block: Optional[int] = self.first_trainable_block
        if self.train_pos_embed and isinstance(getattr(self.model, "pos_embed", None), nn.Parameter):
            self.model.pos_embed.requires_grad = True
        for p in self.model.norm.parameters():
            p.requires_grad = True

        self.level_norms = nn.ModuleDict(
            {
                str(lidx): nn.LayerNorm(self.embed_dim)
                for lidx in self.fuse_layers
                if lidx != (self.depth - 1)
            }
        )

    def _sync_frozen_eval_mode(self) -> None:
        """Coupe DropPath/Dropout sur les parties figées de DINOv2 (100 % en LP, blocs 0..grad_from-1 en FT)."""
        if not self.training:
            return
        if self.lp_frozen or self.current_min_block is None:
            self.model.eval()
            return
        if not self.train_pos_embed:
            self.model.patch_embed.eval()
            if hasattr(self.model, "patch_drop"):
                self.model.patch_drop.eval()
            if hasattr(self.model, "norm_pre"):
                self.model.norm_pre.eval()
            grad_from = int(self.current_min_block)
            for idx in range(min(grad_from, self.depth)):
                self.model.blocks[idx].eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            self._sync_frozen_eval_mode()
        return self

    def set_progressive_freeze_stage(self, min_lora_block: Optional[int]) -> None:
        """Contrôle le dégel LP-FT en 2 phases (miroir exact de `08f v3`) sans dégeler pos_embed ni les poids de base.

        - min_lora_block = None : Phase 1 (LP) -> 100 % de DINOv2 sous torch.no_grad() + .eval() (DropPath OFF)
        - min_lora_block = 5    : Phase 2 (FT) -> LoRA attn 5..23 + MLP 16..23 actifs, blocs 0..4 sous torch.no_grad() + .eval()
        """
        if min_lora_block is None:
            self.lp_frozen = True
            self.current_min_block = None
            for idx in range(self.depth):
                for p in self.model.blocks[idx].parameters():
                    p.requires_grad = False
            for p in self.model.norm.parameters():
                p.requires_grad = False
            if isinstance(getattr(self.model, "pos_embed", None), nn.Parameter):
                self.model.pos_embed.requires_grad = False
            if self.training:
                self.train(True)
            return

        eff_start = max(self.first_trainable_block, min(int(min_lora_block), self.depth))
        self.lp_frozen = False
        self.current_min_block = eff_start

        if isinstance(getattr(self.model, "pos_embed", None), nn.Parameter):
            self.model.pos_embed.requires_grad = bool(self.train_pos_embed)
        for p in self.model.norm.parameters():
            p.requires_grad = True

        for idx in range(self.depth):
            blk = self.model.blocks[idx]
            is_active = idx >= eff_start
            for name, p in blk.named_parameters():
                if self.use_lora:
                    p.requires_grad = bool(is_active and ("lora_A" in name or "lora_B" in name))
                else:
                    p.requires_grad = bool(is_active)
        if self.training:
            self.train(True)

    def forward(self, x_dino: torch.Tensor):
        b, _, h_in, w_in = x_dino.shape
        p = self.native_patch_size
        pad_h = (p - (h_in % p)) % p
        pad_w = (p - (w_in % p)) % p
        x_in = F.pad(x_dino, (0, pad_w, 0, pad_h)) if (pad_h > 0 or pad_w > 0) else x_dino
        hp = x_in.shape[2] // p
        wp = x_in.shape[3] // p

        feats_by_idx: Dict[int, torch.Tensor] = {}
        if self.lp_frozen or self.current_min_block is None:
            with torch.no_grad():
                tok = self.model.patch_embed(x_in)
                tok = self.model._pos_embed(tok)
                if hasattr(self.model, "patch_drop"):
                    tok = self.model.patch_drop(tok)
                if hasattr(self.model, "norm_pre"):
                    tok = self.model.norm_pre(tok)
                for idx, blk in enumerate(self.model.blocks):
                    tok = blk(tok)
                    if idx in self._fuse_set:
                        feats_by_idx[idx] = tok
        else:
            grad_from = 0 if self.train_pos_embed else int(self.current_min_block)
            with torch.no_grad():
                tok = self.model.patch_embed(x_in)
            if self.train_pos_embed:
                tok = self.model._pos_embed(tok)
                if hasattr(self.model, "patch_drop"):
                    tok = self.model.patch_drop(tok)
                if hasattr(self.model, "norm_pre"):
                    tok = self.model.norm_pre(tok)
            else:
                with torch.no_grad():
                    tok = self.model._pos_embed(tok)
                    if hasattr(self.model, "patch_drop"):
                        tok = self.model.patch_drop(tok)
                    if hasattr(self.model, "norm_pre"):
                        tok = self.model.norm_pre(tok)
                    for idx in range(grad_from):
                        tok = self.model.blocks[idx](tok)
                        if idx in self._fuse_set:
                            feats_by_idx[idx] = tok
                tok = tok.detach()

            for idx in range(grad_from, self.depth):
                blk = self.model.blocks[idx]
                if self.training and self.use_grad_checkpoint:
                    tok = torch_ckpt(blk, tok, use_reentrant=False)
                else:
                    tok = blk(tok)
                if idx in self._fuse_set:
                    feats_by_idx[idx] = tok

        grids_14 = []
        for lidx in self.fuse_layers:
            seq = feats_by_idx[lidx][:, self.num_prefix_tokens:, :]
            if lidx == (self.depth - 1):
                if self.lp_frozen or self.current_min_block is None:
                    with torch.no_grad():
                        seq = self.model.norm(seq)
                else:
                    seq = self.model.norm(seq)
            else:
                seq = self.level_norms[str(lidx)](seq)
            grids_14.append(seq.transpose(1, 2).reshape(b, self.embed_dim, hp, wp).contiguous())
        return grids_14, (h_in, w_in, hp, wp, p)


try:
    from detectron2.modeling import Backbone as _Detectron2Backbone
except ImportError:
    _Detectron2Backbone = nn.Module


class DINOv2MultiScaleFPN(_Detectron2Backbone):
    """Pyramide v3 Unpack-then-Align (`p2..p6`) compatible Detectron2 Backbone & PyTorch pur."""

    def __init__(self, vit_net: DINOv2TimmMultiLevel, out_channels: int = 256, use_spm: bool = True):
        super().__init__()
        self.vit_net = vit_net
        self.out_channels = int(out_channels)
        self.use_spm = bool(use_spm)
        c = vit_net.embed_dim
        oc = self.out_channels

        self.lat2 = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, kernel_size=2, stride=2),
            _make_ln2d(c // 2),
            nn.GELU(),
            nn.ConvTranspose2d(c // 2, oc, kernel_size=2, stride=2),
            _make_ln2d(oc),
        )
        self.lat3 = nn.Sequential(
            nn.ConvTranspose2d(c, c // 2, kernel_size=2, stride=2),
            _make_ln2d(c // 2),
            nn.GELU(),
            nn.Conv2d(c // 2, oc, kernel_size=1, bias=False),
            _make_ln2d(oc),
        )
        self.lat4 = nn.Sequential(
            nn.Conv2d(c, oc, kernel_size=1, bias=False),
            _make_ln2d(oc),
        )
        self.lat5_pre = nn.Sequential(
            nn.Conv2d(c, oc, kernel_size=1, bias=False),
            _make_ln2d(oc),
            nn.GELU(),
        )
        self.lat5_down = nn.Sequential(
            nn.Conv2d(oc, oc, kernel_size=2, stride=2, bias=False),
            _make_ln2d(oc),
        )

        self.spm = SpatialPriorModule(in_ch=3, out_ch=oc, gate_init=0.10) if self.use_spm else None

        self.td_gate4 = nn.Parameter(torch.full((1, oc, 1, 1), 0.50))
        self.td_gate3 = nn.Parameter(torch.full((1, oc, 1, 1), 0.50))
        self.td_gate2 = nn.Parameter(torch.full((1, oc, 1, 1), 0.50))

        self.ref5 = ResidualFPNBlock(oc, layer_scale_init=0.20)
        self.ref4 = ResidualFPNBlock(oc, layer_scale_init=0.20)
        self.ref3 = ResidualFPNBlock(oc, layer_scale_init=0.20)
        self.ref2 = ResidualFPNBlock(oc, layer_scale_init=0.20)

        self._out_features = ["p2", "p3", "p4", "p5", "p6"]
        self._out_feature_channels = {k: oc for k in self._out_features}
        self._out_feature_strides = {"p2": 4, "p3": 8, "p4": 16, "p5": 32, "p6": 64}

    @property
    def size_divisibility(self) -> int:
        return 32

    @property
    def padding_constraints(self) -> Dict[str, int]:
        return {"size_divisibility": self.size_divisibility, "square_size": 0}

    def set_progressive_freeze_stage(self, min_lora_block: Optional[int]) -> None:
        self.vit_net.set_progressive_freeze_stage(min_lora_block)

    def set_lp_frozen(self, flag: bool) -> None:
        self.set_progressive_freeze_stage(None if flag else self.vit_net.first_trainable_block)

    def output_shape(self) -> Dict[str, Any]:
        from detectron2.layers import ShapeSpec

        return {
            name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
            for name in self._out_features
        }

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x_dino = x[:, :3]
        x_spm = x[:, 3:6] if x.shape[1] >= 6 else x_dino

        (g2_14, g3_14, g4_14, g5_14), (h_in, w_in, hp, wp, p) = self.vit_net(x_dino)
        h_14, w_14 = hp * p, wp * p

        h2, w2 = max(1, math.ceil(h_in / 4)), max(1, math.ceil(w_in / 4))
        h3, w3 = max(1, math.ceil(h_in / 8)), max(1, math.ceil(w_in / 8))
        h4, w4 = max(1, math.ceil(h_in / 16)), max(1, math.ceil(w_in / 16))
        h5, w5 = max(1, math.ceil(h_in / 32)), max(1, math.ceil(w_in / 32))

        f2 = _align_from_grid14(self.lat2(g2_14), h2, w2, h_14, w_14, 4.0)
        f3 = _align_from_grid14(self.lat3(g3_14), h3, w3, h_14, w_14, 8.0)
        f4 = _align_from_grid14(self.lat4(g4_14), h4, w4, h_14, w_14, 16.0)
        f5_16 = _align_from_grid14(self.lat5_pre(g5_14), h4, w4, h_14, w_14, 16.0)
        if f5_16.shape[-2:] != (h5 * 2, w5 * 2):
            f5_16 = F.pad(f5_16, (0, max(0, w5 * 2 - f5_16.shape[-1]), 0, max(0, h5 * 2 - f5_16.shape[-2])))
        f5 = self.lat5_down(f5_16)

        if self.spm is not None:
            s2, s3, s4 = self.spm(x_spm)
            if s2.shape[-2:] != f2.shape[-2:]:
                s2 = F.interpolate(s2, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            if s3.shape[-2:] != f3.shape[-2:]:
                s3 = F.interpolate(s3, size=f3.shape[-2:], mode="bilinear", align_corners=False)
            if s4.shape[-2:] != f4.shape[-2:]:
                s4 = F.interpolate(s4, size=f4.shape[-2:], mode="bilinear", align_corners=False)
            f2 = f2 + s2
            f3 = f3 + s3
            f4 = f4 + s4

        p5 = self.ref5(f5)
        p4 = self.ref4(f4 + self.td_gate4 * F.interpolate(p5, size=f4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.ref3(f3 + self.td_gate3 * F.interpolate(p4, size=f3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.ref2(f2 + self.td_gate2 * F.interpolate(p3, size=f2.shape[-2:], mode="bilinear", align_corners=False))
        p6 = F.max_pool2d(p5, kernel_size=1, stride=2, padding=0)
        return {"p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6}


def register_vitdet_v3_backbone() -> None:
    """Enregistre `build_dinov2_vitdet_fpn_backbone` une seule fois dans Detectron2."""
    from detectron2.modeling import BACKBONE_REGISTRY

    if "build_dinov2_vitdet_fpn_backbone" in BACKBONE_REGISTRY:
        return

    @BACKBONE_REGISTRY.register()
    def build_dinov2_vitdet_fpn_backbone(cfg, input_shape):
        vc = cfg.MODEL.VITDET
        vit_net = DINOv2TimmMultiLevel(
            model_name=vc.MODEL_NAME,
            ckpt_path=vc.CKPT_PATH,
            use_lora=bool(vc.USE_LORA),
            lora_start_block=int(vc.LORA_START_BLOCK),
            lora_rank=int(vc.LORA_RANK),
            lora_alpha=float(vc.LORA_ALPHA),
            lora_dropout=float(vc.LORA_DROPOUT),
            use_mlp_lora=bool(vc.USE_MLP_LORA),
            mlp_lora_start_block=int(vc.MLP_LORA_START_BLOCK),
            mlp_lora_rank=int(vc.MLP_LORA_RANK),
            mlp_lora_alpha=float(vc.MLP_LORA_ALPHA),
            mlp_lora_dropout=float(vc.MLP_LORA_DROPOUT),
            freeze_first_blocks=int(vc.FREEZE_FIRST_BLOCKS),
            train_pos_embed=bool(vc.TRAIN_POS_EMBED),
            drop_path_rate=float(vc.DROP_PATH_RATE),
            fuse_layers=tuple(vc.FUSE_LAYERS),
            use_grad_checkpoint=bool(vc.USE_GRAD_CHECKPOINT),
        )
        return DINOv2MultiScaleFPN(
            vit_net=vit_net,
            out_channels=int(cfg.MODEL.FPN.OUT_CHANNELS),
            use_spm=bool(vc.USE_SPM),
        )


DETECTOR_PRESETS: Dict[str, Tuple[int, int]] = {
    # (num_conv, fc_dim) pour FastRCNNConvFCHead + LN (100 % natif Detectron2)
    "vitdet_4conv_fc512": (4, 512),  # Défaut recommandé : champ réceptif complet 9x9 sur RoI 7x7 (~26.4M params)
    "vitdet_4conv_fc256": (4, 256),  # Ablation anti-overfitting : garde 4 conv spatiales, fc1 ÷2 (~16.7M params)
    "mamm_cascade": (2, 256),        # Tête allégée : 2 conv 3x3 + 1 FC 256 (~13.2M params)
    "08f_v3": (4, 512),              # Alias rétro-compatible pour anciens checkpoints / configs
}


def resolve_detector_preset(preset: str) -> Tuple[int, int]:
    """Résout un nom de préréglage détecteur en `(num_conv, fc_dim)`."""
    key = str(preset or "vitdet_4conv_fc512").lower()
    if key not in DETECTOR_PRESETS:
        valid = ", ".join(repr(k) for k in ("vitdet_4conv_fc512", "vitdet_4conv_fc256", "mamm_cascade"))
        raise ValueError(f"detector_preset inconnu : {key!r} (attendu {valid})")
    return DETECTOR_PRESETS[key]


def build_vitdet_v3_cfg(params_cfg: Dict[str, Any]):
    """Construit la config Detectron2 ViTDet + Cascade R-CNN (`800x1333`, `IoUs 0.45/0.58/0.70`)."""
    from detectron2 import model_zoo
    from detectron2.config import CfgNode as CN, get_cfg

    register_vitdet_v3_backbone()

    cfg = get_cfg()
    cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))

    cfg.MODEL.VITDET = CN()
    cfg.MODEL.VITDET.MODEL_NAME = str(params_cfg.get("dinov2_model_name", "vit_large_patch14_dinov2.lvd142m"))
    cfg.MODEL.VITDET.CKPT_PATH = str(params_cfg.get("dinov2_ckpt_path", ""))
    cfg.MODEL.VITDET.USE_LORA = bool(params_cfg.get("use_lora", True))
    cfg.MODEL.VITDET.LORA_START_BLOCK = int(params_cfg.get("lora_start_block", 5))
    cfg.MODEL.VITDET.LORA_RANK = int(params_cfg.get("lora_rank", 16))
    cfg.MODEL.VITDET.LORA_ALPHA = float(params_cfg.get("lora_alpha", 32.0))
    cfg.MODEL.VITDET.LORA_DROPOUT = float(params_cfg.get("lora_dropout", 0.05))
    cfg.MODEL.VITDET.USE_MLP_LORA = bool(params_cfg.get("use_mlp_lora", True))
    cfg.MODEL.VITDET.MLP_LORA_START_BLOCK = int(params_cfg.get("mlp_lora_start_block", 16))
    cfg.MODEL.VITDET.MLP_LORA_RANK = int(params_cfg.get("mlp_lora_rank", 8))
    cfg.MODEL.VITDET.MLP_LORA_ALPHA = float(params_cfg.get("mlp_lora_alpha", 16.0))
    cfg.MODEL.VITDET.MLP_LORA_DROPOUT = float(params_cfg.get("mlp_lora_dropout", 0.10))
    cfg.MODEL.VITDET.FREEZE_FIRST_BLOCKS = int(params_cfg.get("freeze_first_blocks", 18))
    cfg.MODEL.VITDET.TRAIN_POS_EMBED = bool(params_cfg.get("train_pos_embed", False))
    cfg.MODEL.VITDET.DROP_PATH_RATE = float(params_cfg.get("drop_path_rate", 0.25))
    cfg.MODEL.VITDET.FUSE_LAYERS = [int(i) for i in params_cfg.get("fuse_layers", (5, 11, 17, 23))]
    cfg.MODEL.VITDET.USE_SPM = bool(params_cfg.get("use_spm", True))
    cfg.MODEL.VITDET.USE_GRAD_CHECKPOINT = bool(params_cfg.get("use_grad_checkpoint", True))

    cfg.MODEL.DEVICE = str(params_cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    cfg.MODEL.BACKBONE.NAME = "build_dinov2_vitdet_fpn_backbone"
    cfg.MODEL.BACKBONE.FREEZE_AT = 0
    cfg.MODEL.FPN.OUT_CHANNELS = 256

    cfg.MODEL.RPN.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
    cfg.MODEL.RPN.CONV_DIMS = [-1, -1]
    # RPN toujours aligné sur 08f v3 / SymRoI-XAttn (smooth_l1, poids 1.0)
    cfg.MODEL.RPN.BBOX_REG_LOSS_TYPE = "smooth_l1"
    cfg.MODEL.RPN.BBOX_REG_LOSS_WEIGHT = 1.0

    # Parité stricte 08f v3 : smooth_l1 (1.0) par défaut ; si giou/diou/ciou demandé, poids auto 10.0
    reg_type = str(params_cfg.get("bbox_reg_loss_type", "smooth_l1")).lower()
    if "bbox_reg_loss_weight" in params_cfg:
        reg_w = float(params_cfg["bbox_reg_loss_weight"])
    else:
        reg_w = 10.0 if reg_type in ("giou", "diou", "ciou") else 1.0

    # Préréglage détecteur (100 % natif Detectron2 FastRCNNConvFCHead + LN) :
    # - "vitdet_4conv_fc512" (défaut recommandé) : 4 conv 3x3 + 1 FC 512 + LN (~26.4M params),
    #   champ réceptif complet sur la grille RoI 7x7 (spicules/distorsions) et stabilité LN ViTDet.
    # - "vitdet_4conv_fc256" (ablation anti-overfitting) : 4 conv 3x3 + 1 FC 256 + LN (~16.7M params).
    # - "mamm_cascade" (allégé) : 2 conv 3x3 + 1 FC 256 + LN (~13.2M params).
    default_num_conv, default_fc_dim = resolve_detector_preset(
        str(params_cfg.get("detector_preset", "vitdet_4conv_fc512"))
    )
    cfg.MODEL.ANCHOR_GENERATOR.SIZES = [[24, 32], [48, 64], [96, 128], [192, 256], [384, 512]]
    cfg.MODEL.ANCHOR_GENERATOR.ASPECT_RATIOS = [[0.5, 1.0, 2.0]]

    cascade_ious = tuple(float(v) for v in params_cfg.get("cascade_ious", (0.45, 0.58, 0.70)))
    from src.multiview_4v.roi_xattn import register_roixattn_cascade_roi_heads

    register_roixattn_cascade_roi_heads()
    cfg.MODEL.ROI_HEADS.NAME = "RoIXAttnCascadeROIHeads"
    cfg.MODEL.ROI_XATTN = CN()
    cfg.MODEL.ROI_XATTN.PROJ_DIM = int(params_cfg.get("xattn_proj_dim", 128))
    cfg.MODEL.ROI_XATTN.NUM_HEADS = int(params_cfg.get("xattn_num_heads", 4))
    cfg.MODEL.ROI_XATTN.LAMBDA_D_INIT = float(params_cfg.get("xattn_lambda_d_init", 5.0))
    cfg.MODEL.ROI_XATTN.LAMBDA_R_INIT = float(params_cfg.get("xattn_lambda_r_init", 3.0))
    cfg.MODEL.ROI_XATTN.HEAD_STAGGER = bool(params_cfg.get("xattn_head_stagger", True))
    cfg.MODEL.ROI_XATTN.R_SMOOTH_BETA = float(params_cfg.get("xattn_r_smooth_beta", 0.15))
    cfg.MODEL.ROI_XATTN.PNL_JITTER_STD = float(params_cfg.get("pnl_jitter_std", 0.0))
    cfg.MODEL.ROI_HEADS.IN_FEATURES = ["p2", "p3", "p4", "p5"]
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = int(params_cfg.get("num_classes", 1))
    cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS = [cascade_ious[0]]
    cfg.MODEL.ROI_HEADS.IOU_LABELS = [0, 1]
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = float(params_cfg.get("score_thresh_test", 0.01))
    cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = float(params_cfg.get("nms_thresh_test", 0.35))

    cfg.MODEL.ROI_BOX_CASCADE_HEAD.IOUS = cascade_ious
    cfg.MODEL.ROI_BOX_HEAD.CLS_AGNOSTIC_BBOX_REG = True
    cfg.MODEL.ROI_BOX_HEAD.NAME = "FastRCNNConvFCHead"
    cfg.MODEL.ROI_BOX_HEAD.NUM_CONV = int(params_cfg.get("roi_head_num_conv", default_num_conv))
    cfg.MODEL.ROI_BOX_HEAD.CONV_DIM = 256
    cfg.MODEL.ROI_BOX_HEAD.NUM_FC = int(params_cfg.get("roi_head_num_fc", 1))
    cfg.MODEL.ROI_BOX_HEAD.FC_DIM = int(params_cfg.get("roi_head_fc_dim", default_fc_dim))
    cfg.MODEL.ROI_BOX_HEAD.NORM = "LN"
    cfg.MODEL.ROI_BOX_HEAD.BBOX_REG_LOSS_TYPE = reg_type
    cfg.MODEL.ROI_BOX_HEAD.BBOX_REG_LOSS_WEIGHT = reg_w

    cfg.MODEL.WEIGHTS = ""
    cfg.MODEL.PIXEL_MEAN = [float(x) for x in params_cfg.get("pixel_mean", [71.4, 71.4, 71.4, 127.5, 127.5, 127.5])]
    cfg.MODEL.PIXEL_STD = [float(x) for x in params_cfg.get("pixel_std", [67.575, 67.575, 67.575, 127.5, 127.5, 127.5])]

    cfg.INPUT.FORMAT = "RGB"
    cfg.INPUT.RANDOM_FLIP = "none"  # Géré explicitement en synchro avec les cartes PNL/mamelon
    if "min_size_train" in params_cfg:
        cfg.INPUT.MIN_SIZE_TRAIN = tuple(int(s) for s in params_cfg["min_size_train"])
    if "max_size_train" in params_cfg:
        cfg.INPUT.MAX_SIZE_TRAIN = int(params_cfg["max_size_train"])
    if "min_size_test" in params_cfg:
        cfg.INPUT.MIN_SIZE_TEST = int(params_cfg["min_size_test"])
    if "max_size_test" in params_cfg:
        cfg.INPUT.MAX_SIZE_TEST = int(params_cfg["max_size_test"])
    cfg.DATALOADER.FILTER_EMPTY_ANNOTATIONS = False
    cfg.SEED = int(params_cfg.get("seed", 42))
    return cfg


def build_vitdet_v3_base_detector(params_cfg: Dict[str, Any]) -> Tuple[nn.Module, Any]:
    """Instancie le détecteur ViTDet + Cascade R-CNN initialisé depuis `DINOv2 NB 04`."""
    from detectron2.modeling import build_model

    cfg = build_vitdet_v3_cfg(params_cfg)
    model = build_model(cfg)
    return model, cfg


# Alias rétro-compatible pour imports existants
build_08f_v3_base_detector = build_vitdet_v3_base_detector
