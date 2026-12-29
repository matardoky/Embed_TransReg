"""`SymRoI-XAttn` — Architecture bi-vue `CC <-> MLO` minimale sur Detectron2 `CascadeROIHeads`.

Choix dimensionnés pour EMBED (`2 044` paires, DINOv2 ViT-L/14 SSL + FPN + Cascade R-CNN) :
- **100 % bi-vue** : backbone, FPN `p2..p6` et RPN strictement siamois et partagés entre `CC` et `MLO`.
- **Pool compagnon `top-64` raffiné par l'étage `s1`** : propositions RPN (`≤ 1000`) régressées et scorées par `s1`
  (`fg_logit = z_fg - z_bg`), filtrées par `kv_eroded_mask` aux centres `s1`, dédupliquées par NMS (`0.55`) puis tronquées
  à `top-64`, garantissant l'alignement spatial dans `qk_proj` aux étages `s2` et `s3`.
- **Cross-attention symétrique `RoI <-> RoI`** aux étages `s2` et `s3` (`~134k` params au total pour `FC_DIM=256`) :
  projection `qk_proj` partagée (`sim(CC, MLO) == sim(MLO, CC)`), `v_proj`, `LayerNorm`, stop-gradient compagnon `top-64`.
- **A priori géométrique multi-échelles par tête `-λ_{d,h} · |Δd_PNL| - λ_{r,h} · φ_β(|Δr_nipple|)`** :
  initialisation étagée des 4 têtes (`λ_d = [8.0, 5.0, 3.5, 2.0]`, `λ_r = [4.5, 3.0, 1.5, 0.5]`), pénalité Smooth-L1
  (`β = 0.15`) absorbant la parallaxe projective de `r_nipple` en périphérie, et jeton `null` calibré (`log(8)`, hors *weight decay*).
- **Zéro fuite mono-vue** : `zero_cls` ne reçoit que `[ctx, q * ctx, p_match, exp_dd, exp_dr]` (si aucun compagnon ne matche,
  le vecteur tend vers une constante indépendante de `h_t` -> impossible de tricher en mono-vue).
- **Boîtes 100 % natives Detectron2 (`smooth_l1`)** ; aucune perte auxiliaire fragile.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCH_NAME = "sym_roi_xattn"


def sample_boxes_anatomy(
    boxes_xyxy: torch.Tensor,
    resized_hw: Tuple[int, int],
    anat: Dict[str, Any],
    use_kv_mask: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Échantillonne `(d_pnl, r_nipple, valid_mask)` aux centres des boîtes."""
    device = boxes_xyxy.device
    if int(boxes_xyxy.shape[0]) == 0:
        empty_f = torch.zeros((0,), dtype=torch.float32, device=device)
        return empty_f, empty_f.clone(), torch.zeros((0,), dtype=torch.bool, device=device)
    d_map = np.ascontiguousarray(anat["d_pnl_map"], dtype=np.float32)
    r_map = np.ascontiguousarray(anat["r_nipple_map"], dtype=np.float32)
    m_map = np.ascontiguousarray(anat["kv_eroded_mask" if use_kv_mask else "parenchyma_mask"], dtype=np.float32)
    sh, sw = d_map.shape[:2]
    nh, nw = max(int(resized_hw[0]), 1), max(int(resized_hw[1]), 1)

    b = boxes_xyxy.detach().float()
    ix = torch.round(0.5 * (b[:, 0] + b[:, 2]) * (float(sw) / float(nw))).long().clamp_(0, sw - 1)
    iy = torch.round(0.5 * (b[:, 1] + b[:, 3]) * (float(sh) / float(nh))).long().clamp_(0, sh - 1)

    d_t = torch.from_numpy(d_map).to(device=device, dtype=torch.float32, non_blocking=True)
    r_t = torch.from_numpy(r_map).to(device=device, dtype=torch.float32, non_blocking=True)
    m_t = torch.from_numpy(m_map).to(device=device, dtype=torch.float32, non_blocking=True)
    return d_t[iy, ix], r_t[iy, ix], m_t[iy, ix] >= 0.5


class _BoxListProxy:
    """Proxy minimal compatible avec `detectron2.structures.Boxes` pour tests CPU sans Detectron2."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor

    def __len__(self) -> int:
        return int(self.tensor.shape[0])


class _ProposalsProxy:
    """Proxy minimal d'`Instances` exposant `proposal_boxes` et `__len__` pour `predict_boxes`."""

    def __init__(self, boxes_tensor: torch.Tensor):
        self.proposal_boxes = _BoxListProxy(boxes_tensor)

    def __len__(self) -> int:
        return int(self.proposal_boxes.tensor.shape[0])


def _nms_topk_boxes(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    iou_thr: float,
    top_k: int,
) -> torch.Tensor:
    """Déduplique par NMS en ordre décroissant de score puis tronque à `top_k`."""
    k_max = max(1, int(top_k))
    n = int(boxes.shape[0])
    if n <= 1:
        return torch.arange(n, device=boxes.device, dtype=torch.long)[:k_max]
    try:
        from torchvision.ops import nms as _tv_nms

        return _tv_nms(boxes.float(), scores.float(), float(iou_thr))[:k_max]
    except Exception:
        order = torch.argsort(scores.float(), descending=True)
        b = boxes.float()
        areas = (b[:, 2] - b[:, 0]).clamp(min=0.0) * (b[:, 3] - b[:, 1]).clamp(min=0.0)
        keep_list: List[int] = []
        while order.numel() > 0 and len(keep_list) < k_max:
            i = int(order[0].item())
            keep_list.append(i)
            if order.numel() == 1:
                break
            rest = order[1:]
            xx1 = torch.maximum(b[i, 0], b[rest, 0])
            yy1 = torch.maximum(b[i, 1], b[rest, 1])
            xx2 = torch.minimum(b[i, 2], b[rest, 2])
            yy2 = torch.minimum(b[i, 3], b[rest, 3])
            inter = (xx2 - xx1).clamp(min=0.0) * (yy2 - yy1).clamp(min=0.0)
            iou = inter / (areas[i] + areas[rest] - inter).clamp(min=1e-6)
            order = rest[iou <= float(iou_thr)]
        return torch.tensor(keep_list, device=boxes.device, dtype=torch.long)


def _build_staggered_gamma_init(
    num_heads: int,
    mults_4h: Tuple[float, float, float, float],
    param_scale: float,
    enabled: bool = True,
) -> torch.Tensor:
    """Construit l'initialisation `gamma` telle que `lambda_init * exp(scale * gamma) = lambda_init * mult_h`."""
    h = int(num_heads)
    if (not enabled) or h <= 1:
        return torch.zeros(h, dtype=torch.float32)
    if h == 4:
        mults = torch.tensor(mults_4h, dtype=torch.float32)
    else:
        mults = torch.exp(
            torch.linspace(math.log(float(mults_4h[0])), math.log(float(mults_4h[-1])), steps=h, dtype=torch.float32)
        )
    return torch.log(mults) / float(param_scale)


class RoIXAttnHead(nn.Module):
    """Tête de cross-attention symétrique `RoI <-> RoI` (~67k params pour `in_dim=256`)."""

    LAMBDA_PARAM_SCALE = 3.0
    # Pour lambda_d_init=5.0 -> [8.0, 5.0, 3.5, 2.0] ; pour lambda_r_init=3.0 -> [4.5, 3.0, 1.5, 0.5]
    DEFAULT_HEAD_MULTS_D: Tuple[float, float, float, float] = (1.6, 1.0, 0.7, 0.4)
    DEFAULT_HEAD_MULTS_R: Tuple[float, float, float, float] = (1.5, 1.0, 0.5, 1.0 / 6.0)

    def __init__(
        self,
        in_dim: int = 256,
        proj_dim: int = 128,
        num_heads: int = 4,
        lambda_d_init: float = 5.0,
        lambda_r_init: float = 3.0,
        null_bias_init: float = math.log(8.0),
        pnl_jitter_std: float = 0.0,
        head_stagger: bool = True,
        r_smooth_beta: float = 0.15,
    ):
        super().__init__()
        if proj_dim % num_heads != 0:
            raise ValueError(f"proj_dim={proj_dim} doit être divisible par num_heads={num_heads}")
        self.num_heads = int(num_heads)
        self.head_dim = int(proj_dim) // int(num_heads)
        self.lambda_d_init = float(lambda_d_init)
        self.lambda_r_init = float(lambda_r_init)
        self.pnl_jitter_std = max(0.0, float(pnl_jitter_std))
        self.head_stagger = bool(head_stagger)
        self.r_smooth_beta = max(0.0, float(r_smooth_beta))

        # Projection Q/K partagée (symétrie CC <-> MLO, -33 % de paramètres)
        self.qk_proj = nn.Linear(in_dim, proj_dim, bias=False)
        self.v_proj = nn.Linear(in_dim, proj_dim, bias=False)
        self.qk_norm = nn.LayerNorm(proj_dim)
        self.v_norm = nn.LayerNorm(proj_dim)

        # Jeton « aucune correspondance » + biais géométriques étagés par tête (tous hors weight decay)
        self.null_key = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
        self.null_bias = nn.Parameter(torch.full((self.num_heads,), float(null_bias_init)))
        self.gamma_d = nn.Parameter(
            _build_staggered_gamma_init(
                self.num_heads, self.DEFAULT_HEAD_MULTS_D, self.LAMBDA_PARAM_SCALE, enabled=self.head_stagger
            )
        )
        self.gamma_r = nn.Parameter(
            _build_staggered_gamma_init(
                self.num_heads, self.DEFAULT_HEAD_MULTS_R, self.LAMBDA_PARAM_SCALE, enabled=self.head_stagger
            )
        )

        # Entrée strictement cross-vue : [ctx, q * ctx, p_match, exp_dd, exp_dr] (zéro fuite mono-vue)
        self.zero_cls = nn.Linear(2 * proj_dim + 3, 1, bias=True)
        nn.init.zeros_(self.zero_cls.weight)
        nn.init.zeros_(self.zero_cls.bias)

    def distance_lambda_d(self) -> torch.Tensor:
        return self.lambda_d_init * torch.exp(self.LAMBDA_PARAM_SCALE * self.gamma_d.float())

    def distance_lambda_r(self) -> torch.Tensor:
        return self.lambda_r_init * torch.exp(self.LAMBDA_PARAM_SCALE * self.gamma_r.float())

    def radial_distance_penalty(self, diff_r: torch.Tensor) -> torch.Tensor:
        """Pénalité Smooth-L1 sur `|Δr_nipple|` : quadratique douce pour `|Δr| < β` (parallaxe), linéaire au-delà."""
        if self.r_smooth_beta <= 0.0:
            return diff_r
        return F.smooth_l1_loss(diff_r, torch.zeros_like(diff_r), beta=self.r_smooth_beta, reduction="none")

    def forward(
        self,
        h_t: torch.Tensor,
        d_t: torch.Tensor,
        r_t: torch.Tensor,
        h_c: Optional[torch.Tensor],
        d_c: Optional[torch.Tensor],
        r_c: Optional[torch.Tensor],
        eval_alpha_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        scale = 1.0 if self.training else float(1.0 if eval_alpha_scale is None else eval_alpha_scale)
        n_t = int(h_t.shape[0])
        if n_t == 0 or h_c is None or int(h_c.shape[0]) == 0 or d_c is None or r_c is None or scale == 0.0:
            return torch.zeros((n_t,), dtype=h_t.dtype, device=h_t.device), {"empty": True}

        n_c = int(h_c.shape[0])
        H, D = self.num_heads, self.head_dim
        # fp32 effectif même sous AMP fp16 (T4) / bf16 (L4)
        with torch.amp.autocast(device_type=h_t.device.type, enabled=False):
            q = self.qk_norm(self.qk_proj(h_t.float()))
            k = self.qk_norm(self.qk_proj(h_c.float())).view(n_c, H, D).transpose(0, 1)  # (H, N_c, D)
            v = self.v_norm(self.v_proj(h_c.float())).view(n_c, H, D).transpose(0, 1)
            qh = q.view(n_t, H, D).transpose(0, 1)                                      # (H, N_t, D)

            d_tf, r_tf = d_t.float(), r_t.float()
            d_cf, r_cf = d_c.float(), r_c.float()
            if self.training and self.pnl_jitter_std > 0.0:
                std = float(self.pnl_jitter_std)
                # Bornes [0.0, 3.0] / [0.0, 3.5] alignées sur anatomy_pnl.py (ne tronque pas les grands seins en mode mm : 30/35 cm)
                d_tf = (d_tf + torch.randn_like(d_tf) * std).clamp_(0.0, 3.0)
                r_tf = (r_tf + torch.randn_like(r_tf) * std).clamp_(0.0, 3.5)
                d_cf = (d_cf + torch.randn_like(d_cf) * std).clamp_(0.0, 3.0)
                r_cf = (r_cf + torch.randn_like(r_cf) * std).clamp_(0.0, 3.5)

            diff_d = (d_tf.unsqueeze(1) - d_cf.unsqueeze(0)).abs()                      # (N_t, N_c)
            diff_r = (r_tf.unsqueeze(1) - r_cf.unsqueeze(0)).abs()                      # (N_t, N_c)
            pen_r = self.radial_distance_penalty(diff_r)                                # (N_t, N_c)
            lam_d = self.distance_lambda_d().view(H, 1, 1)
            lam_r = self.distance_lambda_r().view(H, 1, 1)
            logits = (
                torch.matmul(qh, k.transpose(1, 2)) / math.sqrt(D)
                - lam_d * diff_d.unsqueeze(0)
                - lam_r * pen_r.unsqueeze(0)
            )
            null = (qh * self.null_key.float().unsqueeze(1)).sum(-1, keepdim=True) / math.sqrt(D)
            null = null + self.null_bias.float().view(H, 1, 1)

            attn = torch.softmax(torch.cat([logits, null], dim=-1), dim=-1)
            attn_c = attn[..., :n_c]                                                    # (H, N_t, N_c)

            ctx = torch.matmul(attn_c, v).transpose(0, 1).reshape(n_t, H * D)
            attn_mean = attn_c.mean(0)                                                  # (N_t, N_c)
            p_match = attn_mean.sum(-1)
            # Distances attendues bornées et monotones : tendent vers 1.0 si aucun compagnon ne matche
            exp_dd = (attn_mean * diff_d).sum(-1) + (1.0 - p_match)
            exp_dr = (attn_mean * diff_r).sum(-1) + (1.0 - p_match)

            feat = torch.cat(
                [ctx, q * ctx, p_match.unsqueeze(-1), exp_dd.unsqueeze(-1), exp_dr.unsqueeze(-1)], dim=-1
            )
            delta_logit = self.zero_cls(feat.to(self.zero_cls.weight.dtype)).squeeze(-1).float() * scale

        return delta_logit.to(h_t.dtype), {
            "empty": False,
            "delta_s": delta_logit,
            "has_in": torch.ones_like(delta_logit, dtype=torch.bool),
            "delta_logit_abs_mean": float(delta_logit.detach().abs().mean().item()),
            "match_prob": p_match.detach(),
            "top_comp_idx": attn_mean.detach().argmax(dim=-1),
        }


class RoIXAttnCascadeBridge(nn.Module):
    """Têtes indépendantes `SymRoI-XAttn` pour les étages `s2` et `s3` du Cascade R-CNN."""

    def __init__(
        self,
        num_active_stages: int = 2,
        in_dim: int = 256,
        proj_dim: int = 128,
        num_heads: int = 4,
        lambda_d_init: float = 5.0,
        lambda_r_init: float = 3.0,
        pnl_jitter_std: float = 0.0,
        head_stagger: bool = True,
        r_smooth_beta: float = 0.15,
    ):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                RoIXAttnHead(
                    in_dim,
                    proj_dim,
                    num_heads,
                    lambda_d_init,
                    lambda_r_init,
                    pnl_jitter_std=pnl_jitter_std,
                    head_stagger=head_stagger,
                    r_smooth_beta=r_smooth_beta,
                )
                for _ in range(max(1, int(num_active_stages)))
            ]
        )
        self.eval_alpha_scale: float = 1.0

    def forward_stage(
        self,
        stage_offset: int,
        h_t: torch.Tensor,
        d_t: torch.Tensor,
        r_t: torch.Tensor,
        h_c: Optional[torch.Tensor],
        d_c: Optional[torch.Tensor],
        r_c: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return self.heads[int(stage_offset)](h_t, d_t, r_t, h_c, d_c, r_c, eval_alpha_scale=self.eval_alpha_scale)

    def gate_summary(self) -> Dict[str, Any]:
        z = [float(h.zero_cls.weight.detach().float().norm().item()) for h in self.heads]
        p = [float(h.qk_proj.weight.detach().float().norm().item()) for h in self.heads]
        ld_heads = [[round(float(v), 3) for v in h.distance_lambda_d().detach().cpu().tolist()] for h in self.heads]
        lr_heads = [[round(float(v), 3) for v in h.distance_lambda_r().detach().cpu().tolist()] for h in self.heads]
        ld = [float(h.distance_lambda_d().detach().mean().item()) for h in self.heads]
        lr = [float(h.distance_lambda_r().detach().mean().item()) for h in self.heads]
        nb = [float(h.null_bias.detach().float().mean().item()) for h in self.heads]
        return {
            "arch": ARCH_NAME,
            "w_norm_s2": round(z[0], 5),
            "w_norm_s3": round(z[1] if len(z) > 1 else z[0], 5),
            "w_norm_zero_cls": round(max(z), 5),
            "w_norm_proj": round(sum(p) / len(p), 5),
            "lambda_d_s2": round(ld[0], 3),
            "lambda_d_s3": round(ld[1] if len(ld) > 1 else ld[0], 3),
            "lambda_r_s2": round(lr[0], 3),
            "lambda_r_s3": round(lr[1] if len(lr) > 1 else lr[0], 3),
            "lambda_d_heads_s2": ld_heads[0],
            "lambda_d_heads_s3": ld_heads[1] if len(ld_heads) > 1 else ld_heads[0],
            "lambda_r_heads_s2": lr_heads[0],
            "lambda_r_heads_s3": lr_heads[1] if len(lr_heads) > 1 else lr_heads[0],
            "lambda_s2": round(ld[0] + lr[0], 3),
            "lambda_s3": round((ld[1] + lr[1]) if len(ld) > 1 else (ld[0] + lr[0]), 3),
            "null_bias_s2": round(nb[0], 3),
            "null_bias_s3": round(nb[1] if len(nb) > 1 else nb[0], 3),
        }


def register_roixattn_cascade_roi_heads() -> None:
    """Enregistre `RoIXAttnCascadeROIHeads` une seule fois dans le registre Detectron2."""
    from detectron2.modeling import ROI_HEADS_REGISTRY
    from detectron2.modeling.roi_heads.cascade_rcnn import CascadeROIHeads
    try:
        from detectron2.modeling.roi_heads.cascade_rcnn import _ScaleGradient
    except ImportError:
        _ScaleGradient = None

    if "RoIXAttnCascadeROIHeads" in ROI_HEADS_REGISTRY:
        return

    @ROI_HEADS_REGISTRY.register()
    class RoIXAttnCascadeROIHeads(CascadeROIHeads):
        """Extension minimale de `CascadeROIHeads` : boîtes intactes, `Cls` enrichi par `SymRoI-XAttn`."""

        def __init__(self, cfg, input_shape):
            super().__init__(cfg, input_shape)
            xcfg = cfg.MODEL.ROI_XATTN
            self.roi_xattn = RoIXAttnCascadeBridge(
                num_active_stages=max(1, self.num_cascade_stages - 1),
                in_dim=int(cfg.MODEL.ROI_BOX_HEAD.FC_DIM),
                proj_dim=int(xcfg.PROJ_DIM),
                num_heads=int(xcfg.NUM_HEADS),
                lambda_d_init=float(xcfg.LAMBDA_D_INIT),
                lambda_r_init=float(xcfg.LAMBDA_R_INIT),
                pnl_jitter_std=float(getattr(xcfg, "PNL_JITTER_STD", 0.0)),
                head_stagger=bool(getattr(xcfg, "HEAD_STAGGER", True)),
                r_smooth_beta=float(getattr(xcfg, "R_SMOOTH_BETA", 0.15)),
            )
            self._xattn_ctx: Optional[Dict[str, Any]] = None
            self._last_eval_diag: Optional[Dict[str, Any]] = None
            self._last_eval_stages: Dict[str, Dict[str, Any]] = {}

        def _forward_box(self, features, proposals, targets=None):
            self._last_eval_diag = None
            self._last_eval_stages = {}
            return super()._forward_box(features, proposals, targets)

        def _run_stage(self, features, proposals, stage):
            from detectron2.structures import Boxes

            box_features = self.box_pooler(features, [x.proposal_boxes for x in proposals])
            if self.training and _ScaleGradient is not None:
                box_features = _ScaleGradient.apply(box_features, 1.0 / self.num_cascade_stages)
            box_features = self.box_head[stage](box_features)
            scores, proposal_deltas = self.box_predictor[stage](box_features)

            ctx = self._xattn_ctx
            if (
                stage >= 1
                and ctx is not None
                and len(proposals) == 1
                and (self.training or float(self.roi_xattn.eval_alpha_scale) != 0.0)
            ):
                comp_boxes_t: torch.Tensor = ctx["comp_boxes"]
                if comp_boxes_t.shape[0] > 0 and box_features.shape[0] > 0:
                    comp_feat_list = [ctx["comp_features"][f] for f in self.box_in_features]
                    with torch.no_grad():
                        h_c = self.box_head[stage](self.box_pooler(comp_feat_list, [Boxes(comp_boxes_t)]))
                    t_boxes = proposals[0].proposal_boxes.tensor
                    d_t, r_t, _ = sample_boxes_anatomy(
                        t_boxes, ctx["target_resized_hw"], ctx["target_anatomy"], use_kv_mask=False
                    )
                    delta_logit, aux = self.roi_xattn.forward_stage(
                        stage - 1, box_features, d_t, r_t, h_c, ctx["comp_d_pnl"], ctx["comp_r_nipple"]
                    )
                    if not aux.get("empty", True):
                        scores = scores.clone()
                        scores[:, 0] = scores[:, 0] + delta_logit.to(scores.dtype)
                        if (not self.training) and bool(ctx.get("collect_diag", False)):
                            stage_diag = {
                                "roi_boxes_rs": t_boxes.detach().float().cpu(),
                                "delta_s": aux["delta_s"].detach().float().cpu(),
                                "has_in": aux["has_in"].detach().cpu(),
                                "delta_logit_abs_mean": float(aux["delta_logit_abs_mean"]),
                                "resized_hw": tuple(int(v) for v in ctx["target_resized_hw"]),
                                "top_comp_idx": aux["top_comp_idx"].cpu(),
                                "match_prob": aux["match_prob"].float().cpu(),
                                "comp_boxes_rs": comp_boxes_t.detach().float().cpu(),
                            }
                            self._last_eval_stages[f"s{stage + 1}"] = stage_diag
                            if stage == (self.num_cascade_stages - 1):
                                self._last_eval_diag = {**stage_diag, "stages": dict(self._last_eval_stages)}
            return scores, proposal_deltas


class SiameseRoIXAttnDetector(nn.Module):
    """Détecteur siamois 100 % bi-vue (`CC <-> MLO`) : Backbone/FPN/RPN Detectron2 + `RoIXAttnCascadeROIHeads`."""

    def __init__(
        self,
        base_detector: nn.Module,
        comp_top_k: int = 64,
        comp_s1_max_proposals: int = 1000,
        comp_nms_thresh: float = 0.55,
        companion_drop_prob: float = 0.0,
    ):
        super().__init__()
        self.base_detector = base_detector
        self.comp_top_k = max(1, int(comp_top_k))
        self.comp_s1_max_proposals = max(self.comp_top_k, int(comp_s1_max_proposals))
        self.comp_nms_thresh = float(comp_nms_thresh)
        self.companion_drop_prob = max(0.0, min(float(companion_drop_prob), 1.0))
        self.current_stage_idx = 1

    def _should_drop_companion(self) -> bool:
        """Drop-View stochastique léger actif uniquement en Phase 2 (FT) pour co-calibrer le mode mono-vue."""
        return (
            self.training
            and self.current_stage_idx >= 2
            and self.companion_drop_prob > 0.0
            and float(torch.rand(1).item()) < self.companion_drop_prob
        )

    @property
    def bridge(self) -> RoIXAttnCascadeBridge:
        return self.base_detector.roi_heads.roi_xattn

    @property
    def device(self) -> torch.device:
        return next(self.bridge.parameters()).device

    def configure_training_stage(self, stage_idx: int) -> Dict[str, int]:
        """Protocole LP-FT en 2 phases : Phase 1 = DINOv2 gelé, Phase 2 = LoRA 5..23 + MLP 16..23."""
        assert stage_idx in (1, 2), f"stage_idx invalide : {stage_idx} (attendu 1=LP ou 2=FT)"
        self.current_stage_idx = stage_idx

        bb = self.base_detector.backbone
        for mod in (bb.spm, bb.lat2, bb.lat3, bb.lat4, bb.lat5_pre, bb.lat5_down, bb.ref2, bb.ref3, bb.ref4, bb.ref5, bb.vit_net.level_norms):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True
        for gn in ("td_gate2", "td_gate3", "td_gate4"):
            if hasattr(bb, gn):
                getattr(bb, gn).requires_grad = True
        for mod in (self.base_detector.proposal_generator, self.base_detector.roi_heads):
            for p in mod.parameters():
                p.requires_grad = True
        bb.set_progressive_freeze_stage(None if stage_idx == 1 else 5)

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.parameters())
        return {"trainable": int(n_train), "total": int(n_total)}

    def _run_backbone_single(self, view: Dict[str, Any], no_grad: bool = False):
        inp = {"image": view["image"].to(self.device), "height": view["height"], "width": view["width"]}
        if no_grad:
            bb = self.base_detector.backbone
            bb_was_training = bool(getattr(bb, "training", False))
            if bb_was_training and hasattr(bb, "eval"):
                bb.eval()
            try:
                with torch.no_grad():
                    images = self.base_detector.preprocess_image([inp])
                    feats = bb(images.tensor)
            finally:
                if bb_was_training and hasattr(bb, "train"):
                    bb.train(True)
        else:
            images = self.base_detector.preprocess_image([inp])
            feats = self.base_detector.backbone(images.tensor)
        return images, feats

    def _run_backbone_pair(self, view_a: Dict[str, Any], view_b: Dict[str, Any], no_grad: bool = False):
        """Passe le backbone en batch B=2 lorsque les deux vues ont la même forme spatiale."""
        if view_a["image"].shape[-2:] == view_b["image"].shape[-2:]:
            inps = [
                {"image": view_a["image"].to(self.device), "height": view_a["height"], "width": view_a["width"]},
                {"image": view_b["image"].to(self.device), "height": view_b["height"], "width": view_b["width"]},
            ]
            if no_grad:
                with torch.no_grad():
                    images_ab = self.base_detector.preprocess_image(inps)
                    feats_ab = self.base_detector.backbone(images_ab.tensor)
            else:
                images_ab = self.base_detector.preprocess_image(inps)
                feats_ab = self.base_detector.backbone(images_ab.tensor)
            feat_a = {k: v[0:1] for k, v in feats_ab.items()}
            feat_b = {k: v[1:2] for k, v in feats_ab.items()}
            img_a = type(images_ab)(images_ab.tensor[0:1], [images_ab.image_sizes[0]])
            img_b = type(images_ab)(images_ab.tensor[1:2], [images_ab.image_sizes[1]])
            return img_a, feat_a, img_b, feat_b
        img_a, feat_a = self._run_backbone_single(view_a, no_grad=no_grad)
        img_b, feat_b = self._run_backbone_single(view_b, no_grad=no_grad)
        return img_a, feat_a, img_b, feat_b

    def _refine_comp_proposals_s1(
        self,
        boxes: torch.Tensor,
        rpn_scores: Optional[torch.Tensor],
        comp_features: Dict[str, torch.Tensor],
        resized_hw: Tuple[int, int],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Raffine et score les propositions compagnes via l'étage `s1` (`stage 0`) sous `torch.no_grad()`.

        Retombe proprement sur `(boxes, rpn_scores)` si `roi_heads` est un stub minimal de test sans `s1`.
        """
        if int(boxes.shape[0]) == 0:
            return boxes, rpn_scores

        # Plafonne l'entrée pré-s1 à `comp_s1_max_proposals` (défaut 1000 = POST_NMS_TOPK_TEST -> parité train/eval)
        if int(boxes.shape[0]) > self.comp_s1_max_proposals:
            if rpn_scores is not None:
                pre_idx = torch.topk(rpn_scores.float(), k=self.comp_s1_max_proposals).indices
            else:
                pre_idx = slice(None, self.comp_s1_max_proposals)
            boxes = boxes[pre_idx]
            if rpn_scores is not None:
                rpn_scores = rpn_scores[pre_idx]

        rh = getattr(self.base_detector, "roi_heads", None)
        has_s1 = (
            rh is not None
            and hasattr(rh, "box_in_features")
            and hasattr(rh, "box_pooler")
            and hasattr(rh, "box_head")
            and hasattr(rh, "box_predictor")
            and len(rh.box_head) > 0
            and len(rh.box_predictor) > 0
            and all(f in comp_features for f in rh.box_in_features)
        )
        if not has_s1:
            return boxes, rpn_scores

        boxes_f = boxes.detach().float()
        try:
            from detectron2.structures import Boxes as _D2Boxes

            pool_boxes: List[Any] = [_D2Boxes(boxes_f)]
        except ImportError:
            pool_boxes = [_BoxListProxy(boxes_f)]

        comp_feat_list = [comp_features[f] for f in rh.box_in_features]
        with torch.no_grad():
            h_s1 = rh.box_head[0](rh.box_pooler(comp_feat_list, pool_boxes))
            s1_scores, s1_deltas = rh.box_predictor[0](h_s1)
            # Log-odds foreground exact (scores[:, 0] - scores[:, 1] en détection 1 classe)
            fg_scores = s1_scores[:, :-1].float().max(dim=-1).values - s1_scores[:, -1].float()
            b2b = getattr(rh.box_predictor[0], "box2box_transform", None)
            if b2b is not None:
                boxes_s1 = b2b.apply_deltas(s1_deltas.float(), boxes_f)[:, :4]
            else:
                boxes_s1 = rh.box_predictor[0].predict_boxes(
                    (s1_scores.float(), s1_deltas.float()), [_ProposalsProxy(boxes_f)]
                )[0][:, :4]

        nh, nw = max(int(resized_hw[0]), 1), max(int(resized_hw[1]), 1)
        boxes_s1 = boxes_s1.detach().float().clone()
        boxes_s1[:, 0].clamp_(0.0, float(nw))
        boxes_s1[:, 2].clamp_(0.0, float(nw))
        boxes_s1[:, 1].clamp_(0.0, float(nh))
        boxes_s1[:, 3].clamp_(0.0, float(nh))
        keep_geom = (
            torch.isfinite(boxes_s1).all(dim=-1)
            & torch.isfinite(fg_scores)
            & ((boxes_s1[:, 2] - boxes_s1[:, 0]) >= 1.0)
            & ((boxes_s1[:, 3] - boxes_s1[:, 1]) >= 1.0)
        )
        return boxes_s1[keep_geom], fg_scores.detach()[keep_geom]

    def _extract_comp_ctx(
        self,
        comp_proposals,
        comp_features: Dict[str, torch.Tensor],
        comp_view: Dict[str, Any],
        target_view: Dict[str, Any],
        collect_diag: bool = False,
    ) -> Dict[str, Any]:
        inst = comp_proposals[0]
        boxes = inst.proposal_boxes.tensor.detach()
        if (not self.training) and float(self.bridge.eval_alpha_scale) == 0.0:
            empty_f = boxes.new_empty((0,), dtype=torch.float32)
            return {
                "comp_boxes": boxes[:0],
                "comp_d_pnl": empty_f,
                "comp_r_nipple": empty_f.clone(),
                "comp_features": comp_features,
                "target_anatomy": target_view["anatomy"],
                "target_resized_hw": target_view["resized_hw"],
                "collect_diag": bool(collect_diag),
            }
        if boxes.shape[0] > 0:
            rpn_scores = inst.objectness_logits.detach() if hasattr(inst, "objectness_logits") else None
            boxes, scores_cand = self._refine_comp_proposals_s1(
                boxes, rpn_scores, comp_features, comp_view["resized_hw"]
            )
        else:
            scores_cand = None

        if boxes.shape[0] > 0:
            d_all, r_all, valid_kv = sample_boxes_anatomy(
                boxes, comp_view["resized_hw"], comp_view["anatomy"], use_kv_mask=True
            )
            if bool(valid_kv.any().item()):
                boxes = boxes[valid_kv]
                d_c = d_all[valid_kv]
                r_c = r_all[valid_kv]
                scores_cand = scores_cand[valid_kv] if scores_cand is not None else None
            else:
                boxes = boxes[:0]
                d_c = d_all[:0]
                r_c = r_all[:0]
                scores_cand = None

            if boxes.shape[0] > 0:
                if (
                    scores_cand is not None
                    and 0.0 < self.comp_nms_thresh < 1.0
                    and boxes.shape[0] > 1
                ):
                    keep_idx = _nms_topk_boxes(
                        boxes, scores_cand, iou_thr=self.comp_nms_thresh, top_k=self.comp_top_k
                    )
                    boxes = boxes[keep_idx]
                    d_c = d_c[keep_idx]
                    r_c = r_c[keep_idx]
                elif boxes.shape[0] > self.comp_top_k:
                    top_idx = (
                        torch.topk(scores_cand, k=self.comp_top_k).indices
                        if scores_cand is not None
                        else slice(None, self.comp_top_k)
                    )
                    boxes = boxes[top_idx]
                    d_c = d_c[top_idx]
                    r_c = r_c[top_idx]
        else:
            d_c = boxes.new_empty((0,), dtype=torch.float32)
            r_c = boxes.new_empty((0,), dtype=torch.float32)
        return {
            "comp_boxes": boxes,
            "comp_d_pnl": d_c,
            "comp_r_nipple": r_c,
            "comp_features": comp_features,
            "target_anatomy": target_view["anatomy"],
            "target_resized_hw": target_view["resized_hw"],
            "collect_diag": bool(collect_diag),
        }

    def _run_roi_heads(self, images, features, proposals, gt_dev, ctx: Optional[Dict[str, Any]]):
        rh = self.base_detector.roi_heads
        rh._xattn_ctx = ctx
        try:
            if self.training:
                _, det_losses = rh(images, features, proposals, gt_dev)
                return det_losses, None
            res_rs, _ = rh(images, features, proposals, None)
            return res_rs[0], rh._last_eval_diag
        finally:
            rh._xattn_ctx = None

    def _infer_view(self, images, features, proposals, orig_h: int, orig_w: int, ctx: Optional[Dict[str, Any]]):
        from detectron2.modeling.postprocessing import detector_postprocess

        inst_rs, diag = self._run_roi_heads(images, features, proposals, None, ctx)
        return detector_postprocess(inst_rs, orig_h, orig_w), diag

    def forward_pair(
        self,
        view_a: Dict[str, Any],
        view_b: Optional[Dict[str, Any]] = None,
        return_attention: bool = False,
    ):
        """Passe siamoise bi-vue complète (`CC <-> MLO`)."""
        sup_a = bool(view_a.get("supervise", True))
        sup_b = bool(view_b is not None and view_b.get("supervise", False))

        if self.training:
            if view_b is None:
                img_a, feat_a = self._run_backbone_single(view_a, no_grad=False)
                gt_a = [view_a["instances"].to(self.device)]
                prop_a, rpn_la = self.base_detector.proposal_generator(img_a, feat_a, gt_a)
                det_la, _ = self._run_roi_heads(img_a, feat_a, prop_a, gt_a, None)
                return {**rpn_la, **det_la}, 1

            if sup_a and sup_b:
                img_a, feat_a, img_b, feat_b = self._run_backbone_pair(view_a, view_b, no_grad=False)

                gt_a, gt_b = [view_a["instances"].to(self.device)], [view_b["instances"].to(self.device)]
                prop_a, rpn_la = self.base_detector.proposal_generator(img_a, feat_a, gt_a)
                prop_b, rpn_lb = self.base_detector.proposal_generator(img_b, feat_b, gt_b)

                ctx_a = None if self._should_drop_companion() else self._extract_comp_ctx(prop_b, feat_b, view_b, view_a)
                ctx_b = None if self._should_drop_companion() else self._extract_comp_ctx(prop_a, feat_a, view_a, view_b)
                det_la, _ = self._run_roi_heads(img_a, feat_a, prop_a, gt_a, ctx_a)
                det_lb, _ = self._run_roi_heads(img_b, feat_b, prop_b, gt_b, ctx_b)

                la, lb = {**rpn_la, **det_la}, {**rpn_lb, **det_lb}
                return {k: la.get(k, 0.0) + lb.get(k, 0.0) for k in set(la) | set(lb)}, 2

            tgt, cmp_v = (view_a, view_b) if sup_a else (view_b, view_a)
            img_t, feat_t = self._run_backbone_single(tgt, no_grad=False)
            gt_t = [tgt["instances"].to(self.device)]
            prop_t, rpn_lt = self.base_detector.proposal_generator(img_t, feat_t, gt_t)
            if self._should_drop_companion():
                det_lt, _ = self._run_roi_heads(img_t, feat_t, prop_t, gt_t, None)
                return {**rpn_lt, **det_lt}, 1
            img_c, feat_c = self._run_backbone_single(cmp_v, no_grad=True)
            rpn = self.base_detector.proposal_generator
            rpn_was_training = rpn.training
            rpn.eval()
            try:
                with torch.no_grad():
                    prop_c, _ = rpn(img_c, feat_c, None)
            finally:
                rpn.train(rpn_was_training)
            det_lt, _ = self._run_roi_heads(img_t, feat_t, prop_t, gt_t, self._extract_comp_ctx(prop_c, feat_c, cmp_v, tgt))
            return {**rpn_lt, **det_lt}, 1

        # Inférence (Val / Test)
        outputs: List[Dict[str, Any]] = []
        if view_b is None:
            img_a, feat_a = self._run_backbone_single(view_a, no_grad=True)
            prop_a, _ = self.base_detector.proposal_generator(img_a, feat_a, None)
            if sup_a:
                inst_a, _ = self._infer_view(img_a, feat_a, prop_a, view_a["height"], view_a["width"], None)
                outputs.append({"image_id": int(view_a["image_id"]), "instances": inst_a, "attention": None})
            return outputs

        img_a, feat_a, img_b, feat_b = self._run_backbone_pair(view_a, view_b, no_grad=True)
        prop_a, _ = self.base_detector.proposal_generator(img_a, feat_a, None)
        prop_b, _ = self.base_detector.proposal_generator(img_b, feat_b, None)
        if sup_a:
            ctx_a = self._extract_comp_ctx(prop_b, feat_b, view_b, view_a, collect_diag=return_attention)
            inst_a, diag_a = self._infer_view(img_a, feat_a, prop_a, view_a["height"], view_a["width"], ctx_a)
            att_a = {"xattn": diag_a, "delta_logit_abs_mean": diag_a["delta_logit_abs_mean"]} if diag_a is not None else None
            outputs.append({"image_id": int(view_a["image_id"]), "instances": inst_a, "attention": att_a})
        if sup_b:
            ctx_b = self._extract_comp_ctx(prop_a, feat_a, view_a, view_b, collect_diag=return_attention)
            inst_b, diag_b = self._infer_view(img_b, feat_b, prop_b, view_b["height"], view_b["width"], ctx_b)
            att_b = {"xattn": diag_b, "delta_logit_abs_mean": diag_b["delta_logit_abs_mean"]} if diag_b is not None else None
            outputs.append({"image_id": int(view_b["image_id"]), "instances": inst_b, "attention": att_b})
        return outputs


def _best_iou(boxes: np.ndarray, gts: np.ndarray) -> np.ndarray:
    """IoU maximale de chaque boîte avec les boîtes GT."""
    if len(boxes) == 0 or len(gts) == 0:
        return np.zeros((len(boxes),), dtype=np.float32)
    lt = np.maximum(boxes[:, None, :2], gts[None, :, :2])
    rb = np.minimum(boxes[:, None, 2:], gts[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area_b = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)[:, None]
    area_g = np.prod(gts[:, 2:] - gts[:, :2], axis=1)[None, :]
    return (inter / np.maximum(area_b + area_g - inter, 1e-6)).max(axis=1)


def correspondence_hits(
    roi_boxes: np.ndarray,
    top_comp_idx: np.ndarray,
    comp_boxes: np.ndarray,
    gt_target: np.ndarray,
    gt_comp: np.ndarray,
    iou_thr: float = 0.20,
) -> Tuple[int, float, int]:
    """Pour les RoI sur la lésion cible : `(succès top-1, succès attendus au hasard, nombre de RoI)`."""
    on_comp = _best_iou(comp_boxes, gt_comp) >= iou_thr
    on_tgt = _best_iou(roi_boxes, gt_target) >= iou_thr
    n = int(on_tgt.sum())
    if n == 0 or not on_comp.any():
        return 0, 0.0, 0
    return int(on_comp[top_comp_idx[on_tgt]].sum()), float(on_comp.mean()) * n, n


def accumulate_correspondence_pair(
    pair: Dict[str, Any],
    batch: Dict[str, Any],
    outs: Sequence[Dict[str, Any]],
) -> Tuple[int, float, int, List[float], bool]:
    """Calcule `(hits, chance, total, p_match_vals, used)` pour une paire Val déjà évaluée."""
    if pair.get("view_a") is None or pair.get("view_b") is None:
        return 0, 0.0, 0, [], False
    if batch.get("view_a") is None or batch.get("view_b") is None:
        return 0, 0.0, 0, [], False
    metas = {int(pair[s]["image_id"]): pair[s] for s in ("view_a", "view_b")}
    views = {int(batch[s]["image_id"]): batch[s] for s in ("view_a", "view_b")}
    if len(views) != 2 or any(len(m.get("gt_boxes", [])) != 1 for m in metas.values()):
        return 0, 0.0, 0, [], False

    def _gt_resized(iid: int) -> np.ndarray:
        v = views[iid]
        nh, nw = v["resized_hw"]
        g = np.asarray(metas[iid]["gt_boxes"], dtype=np.float32).reshape(-1, 4)
        sx, sy = nw / float(v["width"]), nh / float(v["height"])
        return g * np.array([sx, sy, sx, sy], dtype=np.float32)

    hits, chance, total, used = 0, 0.0, 0, False
    p_match_vals: List[float] = []
    for item in outs:
        diag = (item.get("attention") or {}).get("xattn")
        if not diag or "top_comp_idx" not in diag:
            continue
        p_match_vals.append(float(diag["match_prob"].mean().item()))
        iid = int(item["image_id"])
        other = next(i for i in views if i != iid)
        h, c, n = correspondence_hits(
            diag["roi_boxes_rs"].numpy(), diag["top_comp_idx"].numpy(), diag["comp_boxes_rs"].numpy(),
            _gt_resized(iid), _gt_resized(other),
        )
        hits, chance, total, used = hits + h, chance + c, total + n, used or n > 0
    return hits, chance, total, p_match_vals, used


def summarize_correspondence(hits: int, chance: float, total: int, n_pairs: int, p_match_all: Sequence[float]) -> Dict[str, Any]:
    res = {
        "hit_rate": round(hits / total, 4) if total else None,
        "chance_rate": round(chance / total, 4) if total else None,
        "mean_match_prob": round(float(np.mean(p_match_all)), 4) if p_match_all else None,
        "n_rois": total,
        "n_pairs": n_pairs,
    }
    if res["hit_rate"] is not None:
        print(
            f"🔗 Appariement Val : {100 * res['hit_rate']:.1f}% (hasard {100 * res['chance_rate']:.1f}%) "
            f"| p_match moy={res['mean_match_prob']:.3f} sur {n_pairs} paires",
            flush=True,
        )
    return res


@torch.inference_mode()
def correspondence_hit_rate_on_model(
    model: SiameseRoIXAttnDetector,
    val_pairs: Sequence[Dict[str, Any]],
    val_loader: Any,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> Dict[str, Any]:
    """Mesure le taux d'appariement correct `CC <-> MLO` sur **Val** (paires non ambiguës 1 lésion/vue)."""
    model.eval()
    device = model.device
    hits, chance, total, n_pairs = 0, 0.0, 0, 0
    p_match_all: List[float] = []

    for pair, batch in zip(val_pairs, val_loader):
        if pair.get("view_a") is None or pair.get("view_b") is None:
            continue
        if batch.get("view_a") is None or batch.get("view_b") is None:
            continue
        metas = {int(pair[s]["image_id"]): pair[s] for s in ("view_a", "view_b")}
        if len(metas) != 2 or any(len(m.get("gt_boxes", [])) != 1 for m in metas.values()):
            continue
        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
            outs = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=True)
        h, c, n, pm, used = accumulate_correspondence_pair(pair, batch, outs)
        hits, chance, total = hits + h, chance + c, total + n
        p_match_all.extend(pm)
        n_pairs += int(used)

    return summarize_correspondence(hits, chance, total, n_pairs, p_match_all)


def correspondence_hit_rate(cfg_dict: Dict[str, Any], checkpoint: str) -> Dict[str, Any]:
    """Charge un checkpoint et mesure le taux d'appariement sur **Val** (ne lit jamais le test)."""
    from src.multiview_4v.train_sym_roi_xattn import _load_trainable_state_dict, _resolve_amp_dtype
    from src.multiview_4v.val_diagnostics import _build_eval_model_and_loaders

    model, val_pairs, _, val_loader, _, _ = _build_eval_model_and_loaders(cfg_dict)
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck["model"])
    return correspondence_hit_rate_on_model(
        model,
        val_pairs,
        val_loader,
        amp_enabled=bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available(),
        amp_dtype=_resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16"))),
    )
