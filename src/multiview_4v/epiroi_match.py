"""`EpiRoI-Match` (`v3`) — Vérification épipolaire `RoI <-> RoI` 100 % dans `CascadeROIHeads`.

Principes de conception :
- **Backbone (`DINOv2 + SPM v3`), `FPN p2..p6` et `RPN` 100 % intacts** (parité `smooth_l1`, poids `1.0`).
- **1 tête indépendante par étage actif du Cascade (`s2` & `s3`, `~131k` params au total, `÷14` vs v2)** :
  chaque étage a sa propre projection `512 -> 128` + `ZeroLinear(131 -> 1)` strictement nulle à `step 0`
  (aucun conflit entre les espaces FC-512 de `box_head[1]` et `box_head[2]`).
- **Contraste sans `gamma` (`q * (v_in - v_out)`)** : produit de Hadamard cible ↔ compagnon avec
  annulation exacte sur tissu dense uniforme (`v_in == v_out`, `ΔS_epi == 0`, zéro fuite `0.30 * v_bg`).
- **Découplage strict `BBox` / `Cls` + Stop-Gradient compagnon** : la régression de boîte reste **100 %
  mono-vue** (`smooth_l1` natif Detectron2), `h_c` est extrait sous `no_grad()` (`comp_top_k = 64`),
  et la supervision auxiliaire utilise une **perte de ranking par paires (AUROC différentiable)** sans
  biais sur les images saines.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_boxes_d_pnl_and_mask(
    boxes_xyxy: torch.Tensor,
    resized_hw: Tuple[int, int],
    anat: Dict[str, Any],
    use_kv_mask: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Échantillonne `d_pnl_map` (et optionnellement `kv_eroded_mask` / `parenchyma_mask`) aux centres des boîtes."""
    device = boxes_xyxy.device
    n_boxes = int(boxes_xyxy.shape[0])
    if n_boxes == 0:
        return (
            torch.zeros((0,), dtype=torch.float32, device=device),
            torch.zeros((0,), dtype=torch.bool, device=device),
        )

    d_map = np.ascontiguousarray(anat["d_pnl_map"], dtype=np.float32)
    mask_key = "kv_eroded_mask" if use_kv_mask else "parenchyma_mask"
    m_map = np.ascontiguousarray(anat[mask_key], dtype=np.float32)
    sh, sw = d_map.shape[:2]
    nh, nw = max(int(resized_hw[0]), 1), max(int(resized_hw[1]), 1)

    b = boxes_xyxy.detach().float()
    cx = 0.5 * (b[:, 0] + b[:, 2]) * (float(sw) / float(nw))
    cy = 0.5 * (b[:, 1] + b[:, 3]) * (float(sh) / float(nh))
    ix = torch.round(cx).long().clamp_(0, sw - 1)
    iy = torch.round(cy).long().clamp_(0, sh - 1)

    d_t = torch.from_numpy(d_map).to(device=device, dtype=torch.float32, non_blocking=True)
    m_t = torch.from_numpy(m_map).to(device=device, dtype=torch.float32, non_blocking=True)
    d_vals = d_t[iy, ix]
    valid = m_t[iy, ix] >= 0.5
    return d_vals, valid


class EpiRoIMatchHead(nn.Module):
    """Tête compacte `RoI <-> RoI` (~65.7k params) pour un étage donné du Cascade R-CNN."""

    def __init__(
        self,
        in_dim: int = 512,
        proj_dim: int = 128,
        band_in: float = 0.12,
        band_out: float = 0.25,
        tau_in: float = 10.0,
        tau_out: float = 4.0,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.proj_dim = int(proj_dim)
        self.band_in = float(band_in)
        self.band_out = float(band_out)
        self.tau_in = float(tau_in)
        self.tau_out = float(tau_out)
        self.eval_alpha_scale: float = 1.0

        self.proj = nn.Linear(self.in_dim, self.proj_dim, bias=False)
        self.zero_cls = nn.Linear(self.proj_dim + 3, 1, bias=True)
        nn.init.zeros_(self.zero_cls.weight)
        nn.init.zeros_(self.zero_cls.bias)

    def forward(
        self,
        h_t: torch.Tensor,
        d_t: torch.Tensor,
        h_c: Optional[torch.Tensor],
        d_c: Optional[torch.Tensor],
        eval_alpha_scale: Optional[float] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        scale = 1.0 if self.training else float(self.eval_alpha_scale if eval_alpha_scale is None else eval_alpha_scale)
        n_t = int(h_t.shape[0])
        if n_t == 0 or h_c is None or int(h_c.shape[0]) == 0 or d_c is None or scale == 0.0:
            zeros = torch.zeros((n_t,), dtype=h_t.dtype, device=h_t.device)
            return zeros, {"empty": True}

        # Noyau critique exécuté en fp32 pour une stabilité parfaite en AMP fp16/bf16
        q = F.normalize(self.proj(h_t.float()), dim=-1, eps=1e-4)  # (N_t, D)
        k = F.normalize(self.proj(h_c.float()), dim=-1, eps=1e-4)  # (N_c, D)
        sim = torch.matmul(q, k.transpose(0, 1))                    # (N_t, N_c) in [-1, 1]
        diff_d = (d_t.float().unsqueeze(1) - d_c.float().unsqueeze(0)).abs()

        m_in = diff_d <= self.band_in
        has_in = m_in.any(dim=-1)                                   # (N_t,)
        # Évite tout NaN dans softmax sur les lignes sans voisin in-band
        logits_in = (self.tau_in * sim).masked_fill(~m_in, -1e4)
        w_in = torch.softmax(logits_in, dim=-1)
        w_in = w_in * m_in.float()
        w_in = w_in / w_in.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s_in = (w_in * sim).sum(dim=-1)                             # (N_t,)
        v_in = torch.matmul(w_in, k)                                # (N_t, D)

        m_out = diff_d >= self.band_out
        has_out = m_out.any(dim=-1)
        logits_out = (self.tau_out * sim).masked_fill(~m_out, -1e4)
        w_out = torch.softmax(logits_out, dim=-1)
        w_out = w_out * m_out.float()
        w_out = w_out / w_out.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        s_out = (w_out * sim).sum(dim=-1) * has_out.float()
        v_out = torch.matmul(w_out, k) * has_out.float().unsqueeze(-1)

        # Contraste défini seulement si la RoI a des candidats in-band ET hors-bande
        # (sinon s_out = 0 et ΔS = S_in fabriquerait un contraste inexistant).
        valid = has_in & has_out
        valid_f = valid.float()
        delta_s = (s_in - s_out) * valid_f
        # Hadamard cible <-> contraste compagnon pur (zéro gamma, annulation exacte sur tissu dense uniforme)
        q_match = (q * (v_in - v_out)) * valid_f.unsqueeze(-1)

        feat_cat = torch.cat([q_match, s_in.unsqueeze(-1), s_out.unsqueeze(-1), delta_s.unsqueeze(-1)], dim=-1)
        # Cast vers le dtype des poids de zero_cls (fp32 sauf si module casté)
        delta_logit = self.zero_cls(feat_cat.to(self.zero_cls.weight.dtype)).squeeze(-1).float()
        delta_logit = delta_logit * valid_f * scale

        return delta_logit.to(h_t.dtype), {
            "empty": False,
            "delta_s": delta_s,
            "s_in": s_in * has_in.float(),
            "s_out": s_out,
            "has_in": valid,  # RoI avec contraste défini (perte de ranking, AUROC)
            "delta_logit_abs_mean": float(delta_logit.detach().abs().mean().item()),
        }

    @staticmethod
    def pairwise_ranking_loss(
        delta_s: torch.Tensor,
        has_in: torch.Tensor,
        y_fg: torch.Tensor,
        margin: float = 0.20,
        scale: float = 4.0,
    ) -> Optional[torch.Tensor]:
        """Perte de ranking par paires (AUROC différentiable) : inactive sur images saines (0 positif)."""
        if not bool(has_in.any().item()):
            return None
        ds = delta_s[has_in].float()
        fg = y_fg[has_in].bool()
        pos = ds[fg]
        neg = ds[~fg]
        if pos.numel() == 0 or neg.numel() == 0:
            return None
        diff = pos.unsqueeze(1) - neg.unsqueeze(0)
        return F.softplus(float(scale) * (float(margin) - diff)).mean()

    def gate_summary(self) -> Dict[str, Any]:
        z_norm = float(self.zero_cls.weight.detach().float().norm().item())
        p_norm = float(self.proj.weight.detach().float().norm().item())
        return {
            "arch": "epiroi_match_v3",
            "w_norm_zero_cls": round(z_norm, 5),
            "w_norm_proj": round(p_norm, 5),
            "band_in": round(self.band_in, 4),
            "band_out": round(self.band_out, 4),
        }


class EpiRoIMatchCascadeBridge(nn.Module):
    """Conteneur de têtes `EpiRoIMatchHead` indépendantes par étage actif du Cascade (`s2`, `s3`)."""

    def __init__(
        self,
        num_active_stages: int = 2,
        in_dim: int = 512,
        proj_dim: int = 128,
        band_in: float = 0.12,
        band_out: float = 0.25,
        tau_in: float = 10.0,
        tau_out: float = 4.0,
    ):
        super().__init__()
        self.heads = nn.ModuleList(
            [
                EpiRoIMatchHead(
                    in_dim=in_dim,
                    proj_dim=proj_dim,
                    band_in=band_in,
                    band_out=band_out,
                    tau_in=tau_in,
                    tau_out=tau_out,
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
        h_c: Optional[torch.Tensor],
        d_c: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        return self.heads[int(stage_offset)](h_t, d_t, h_c, d_c, eval_alpha_scale=self.eval_alpha_scale)

    def gate_summary(self) -> Dict[str, Any]:
        z_norms = [float(h.zero_cls.weight.detach().float().norm().item()) for h in self.heads]
        p_norms = [float(h.proj.weight.detach().float().norm().item()) for h in self.heads]
        w_s2 = z_norms[0] if len(z_norms) >= 1 else 0.0
        w_s3 = z_norms[1] if len(z_norms) >= 2 else z_norms[0]
        return {
            "arch": "epiroi_match_v3",
            "w_norm_s2": round(w_s2, 5),
            "w_norm_s3": round(w_s3, 5),
            "w_norm_zero_cls": round(max(z_norms) if z_norms else 0.0, 5),
            "w_norm_proj": round(sum(p_norms) / float(max(1, len(p_norms))), 5),
            "band_in": round(self.heads[0].band_in, 4),
            "band_out": round(self.heads[0].band_out, 4),
        }


def register_epiroi_cascade_roi_heads() -> None:
    """Enregistre `EpiRoICascadeROIHeads` une seule fois dans le registre Detectron2."""
    from detectron2.modeling import ROI_HEADS_REGISTRY
    from detectron2.modeling.roi_heads.cascade_rcnn import CascadeROIHeads
    try:
        from detectron2.modeling.roi_heads.cascade_rcnn import _ScaleGradient
    except ImportError:
        _ScaleGradient = None

    if "EpiRoICascadeROIHeads" in ROI_HEADS_REGISTRY:
        return

    @ROI_HEADS_REGISTRY.register()
    class EpiRoICascadeROIHeads(CascadeROIHeads):
        """Extension minimale de `CascadeROIHeads` : `BBox` 100 % mono-vue, `Cls` enrichi par `EpiRoI-Match`."""

        def __init__(self, cfg, input_shape):
            super().__init__(cfg, input_shape)
            ec_cfg = getattr(cfg.MODEL, "EPIROI", None)
            fc_dim = int(cfg.MODEL.ROI_BOX_HEAD.FC_DIM)
            if str(getattr(ec_cfg, "MATCH_TYPE", "contrast")) == "xattn":
                from src.multiview_4v.roi_xattn import RoIXAttnCascadeBridge

                self.epiroi_match = RoIXAttnCascadeBridge(
                    num_active_stages=max(1, self.num_cascade_stages - 1),
                    in_dim=fc_dim,
                    proj_dim=int(getattr(ec_cfg, "PROJ_DIM", 128)),
                    num_heads=int(getattr(ec_cfg, "NUM_HEADS", 4)),
                    lambda_init=float(getattr(ec_cfg, "LAMBDA_INIT", 8.0)),
                )
            else:
                self.epiroi_match = EpiRoIMatchCascadeBridge(
                    num_active_stages=max(1, self.num_cascade_stages - 1),
                    in_dim=fc_dim,
                    proj_dim=int(getattr(ec_cfg, "PROJ_DIM", 128)),
                    band_in=float(getattr(ec_cfg, "BAND_IN", 0.12)),
                    band_out=float(getattr(ec_cfg, "BAND_OUT", 0.25)),
                    tau_in=float(getattr(ec_cfg, "TAU_IN", 10.0)),
                    tau_out=float(getattr(ec_cfg, "TAU_OUT", 4.0)),
                )
            self.epiroi_aux_loss_weight = float(getattr(ec_cfg, "AUX_LOSS_WEIGHT", 0.10))
            self._epiroi_ctx: Optional[Dict[str, Any]] = None
            self._epiroi_aux_losses: List[torch.Tensor] = []
            self._last_eval_diag: Optional[Dict[str, Any]] = None

        def _forward_box(self, features, proposals, targets=None):
            self._epiroi_aux_losses = []
            self._last_eval_diag = None
            out = super()._forward_box(features, proposals, targets)
            if self.training and isinstance(out, dict) and self._epiroi_aux_losses and self.epiroi_aux_loss_weight > 0.0:
                out["loss_epiroi_aux"] = self.epiroi_aux_loss_weight * (
                    sum(self._epiroi_aux_losses) / float(len(self._epiroi_aux_losses))
                )
            return out

        def _run_stage(self, features, proposals, stage):
            from detectron2.structures import Boxes

            box_features = self.box_pooler(features, [x.proposal_boxes for x in proposals])
            if self.training and _ScaleGradient is not None:
                box_features = _ScaleGradient.apply(box_features, 1.0 / self.num_cascade_stages)
            box_features = self.box_head[stage](box_features)
            scores, proposal_deltas = self.box_predictor[stage](box_features)

            ctx = self._epiroi_ctx
            if stage >= 1 and ctx is not None and len(proposals) == 1:
                comp_boxes_t: torch.Tensor = ctx["comp_boxes"]
                comp_d_pnl: torch.Tensor = ctx["comp_d_pnl"]
                comp_feats_dict: Dict[str, torch.Tensor] = ctx["comp_features"]

                if comp_boxes_t.shape[0] > 0 and box_features.shape[0] > 0:
                    comp_feat_list = [comp_feats_dict[f] for f in self.box_in_features]
                    # Stop-gradient siamois systématique sur h_c (cohérent dual/single_ctx) ; proj(h_c) reste entraîné
                    with torch.no_grad():
                        h_c = self.box_pooler(comp_feat_list, [Boxes(comp_boxes_t)])
                        h_c = self.box_head[stage](h_c)

                    stage_offset = stage - 1
                    t_boxes = proposals[0].proposal_boxes.tensor
                    d_t, _ = sample_boxes_d_pnl_and_mask(
                        t_boxes, ctx["target_resized_hw"], ctx["target_anatomy"], use_kv_mask=False
                    )
                    delta_logit, aux = self.epiroi_match.forward_stage(stage_offset, box_features, d_t, h_c, comp_d_pnl)
                    if not aux.get("empty", True):
                        scores = scores.clone()
                        scores[:, 0] = scores[:, 0] + delta_logit.to(scores.dtype)
                        if self.training and hasattr(proposals[0], "gt_classes"):
                            y_fg = proposals[0].gt_classes < self.num_classes
                            aux_l = self.epiroi_match.heads[stage_offset].pairwise_ranking_loss(
                                aux["delta_s"], aux["has_in"], y_fg
                            )
                            if aux_l is not None:
                                self._epiroi_aux_losses.append(aux_l)
                        elif (not self.training) and bool(ctx.get("collect_diag", False)) and stage == (self.num_cascade_stages - 1):
                            self._last_eval_diag = {
                                "roi_boxes_rs": t_boxes.detach().float().cpu(),
                                "delta_s": aux["delta_s"].detach().float().cpu(),
                                "has_in": aux["has_in"].detach().cpu(),
                                "delta_logit_abs_mean": float(aux["delta_logit_abs_mean"]),
                                "resized_hw": tuple(int(v) for v in ctx["target_resized_hw"]),
                            }
                            if "top_comp_idx" in aux:
                                self._last_eval_diag.update(
                                    top_comp_idx=aux["top_comp_idx"].cpu(),
                                    match_prob=aux["match_prob"].float().cpu(),
                                    comp_boxes_rs=comp_boxes_t.detach().float().cpu(),
                                )

            return scores, proposal_deltas


class SiameseEpiRoIMatchDetector(nn.Module):
    """Wrapper siamois `EpiRoI-Match v3` : Backbone/FPN/RPN `08f v3` intacts -> `EpiRoICascadeROIHeads`."""

    def __init__(
        self,
        base_detector: nn.Module,
        comp_top_k: int = 64,
        drop_view_prob: float = 0.15,
        mono_only: bool = False,
    ):
        super().__init__()
        # Référence mono-vue : même pipeline, mais aucune information de la vue compagne.
        self.mono_only = bool(mono_only)
        self.base_detector = base_detector
        self.comp_top_k = max(1, int(comp_top_k))
        self.drop_view_prob = float(drop_view_prob)
        self.current_stage_idx = 1

    @property
    def ec_bridge(self) -> EpiRoIMatchCascadeBridge:
        """Alias uniforme avec `SiameseECCrossSEDetector.ec_bridge` pour loggers/diagnostics."""
        return self.base_detector.roi_heads.epiroi_match

    @property
    def device(self) -> torch.device:
        return next(self.ec_bridge.parameters()).device

    def configure_training_stage(self, stage_idx: int) -> Dict[str, int]:
        """Protocole LP-FT en 2 phases (miroir exact de `08f v3` et `EC-CrossSE v2`)."""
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
            with torch.no_grad():
                images = self.base_detector.preprocess_image([inp])
                feats = self.base_detector.backbone(images.tensor)
        else:
            images = self.base_detector.preprocess_image([inp])
            feats = self.base_detector.backbone(images.tensor)
        return images, feats

    def _split_dict_tensor(self, feat_cat: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        return (
            {k: v[0:1] for k, v in feat_cat.items()},
            {k: v[1:2] for k, v in feat_cat.items()},
        )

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
        if boxes.shape[0] > 0:
            _, valid_kv = sample_boxes_d_pnl_and_mask(
                boxes, comp_view["resized_hw"], comp_view["anatomy"], use_kv_mask=True
            )
            if bool(valid_kv.any().item()):
                boxes = boxes[valid_kv]
                scores_obj = inst.objectness_logits.detach()[valid_kv] if hasattr(inst, "objectness_logits") else None
            else:
                boxes = boxes[:0]
                scores_obj = None
            if boxes.shape[0] > self.comp_top_k:
                if scores_obj is not None:
                    top_idx = torch.topk(scores_obj, k=self.comp_top_k).indices
                    boxes = boxes[top_idx]
                else:
                    boxes = boxes[: self.comp_top_k]
        d_c, _ = sample_boxes_d_pnl_and_mask(
            boxes, comp_view["resized_hw"], comp_view["anatomy"], use_kv_mask=False
        )
        return {
            "comp_boxes": boxes,
            "comp_d_pnl": d_c,
            "comp_features": comp_features,
            "target_anatomy": target_view["anatomy"],
            "target_resized_hw": target_view["resized_hw"],
            "collect_diag": bool(collect_diag),
        }

    def _run_roi_heads_with_ctx(self, images, features, proposals, gt_dev, ctx: Optional[Dict[str, Any]]):
        rh = self.base_detector.roi_heads
        rh._epiroi_ctx = ctx
        try:
            if self.training:
                _, det_losses = rh(images, features, proposals, gt_dev)
                return det_losses, None
            res_rs, _ = rh(images, features, proposals, None)
            return res_rs[0], rh._last_eval_diag
        finally:
            rh._epiroi_ctx = None

    def _infer_view_with_ctx(self, images, features, proposals, orig_h: int, orig_w: int, ctx: Optional[Dict[str, Any]]):
        from detectron2.modeling.postprocessing import detector_postprocess

        inst_rs, diag = self._run_roi_heads_with_ctx(images, features, proposals, None, ctx)
        return detector_postprocess(inst_rs, orig_h, orig_w), diag

    def forward_pair(
        self,
        view_a: Dict[str, Any],
        view_b: Optional[Dict[str, Any]] = None,
        return_attention: bool = False,
    ):
        """Passe siamoise complète (`CC <-> MLO`) avec RPN intact et `EpiRoI-Match` dans `CascadeROIHeads`."""
        sup_a = bool(view_a.get("supervise", True))
        sup_b = bool(view_b is not None and view_b.get("supervise", False))

        if self.training:
            drop_comp = self.mono_only or (
                (view_b is not None) and (self.drop_view_prob > 0.0) and (random.random() < self.drop_view_prob)
            )

            if view_b is None:
                img_a, feat_a = self._run_backbone_single(view_a, no_grad=False)
                gt_a = [view_a["instances"].to(self.device)]
                prop_a, rpn_la = self.base_detector.proposal_generator(img_a, feat_a, gt_a)
                det_la, _ = self._run_roi_heads_with_ctx(img_a, feat_a, prop_a, gt_a, None)
                return {**rpn_la, **det_la}, 1

            if sup_a and sup_b:
                if view_a["image"].shape[-2:] == view_b["image"].shape[-2:]:
                    inps = [
                        {"image": view_a["image"].to(self.device), "height": view_a["height"], "width": view_a["width"]},
                        {"image": view_b["image"].to(self.device), "height": view_b["height"], "width": view_b["width"]},
                    ]
                    images_ab = self.base_detector.preprocess_image(inps)
                    feats_ab = self.base_detector.backbone(images_ab.tensor)
                    feat_a, feat_b = self._split_dict_tensor(feats_ab)
                    img_a = type(images_ab)(images_ab.tensor[0:1], [images_ab.image_sizes[0]])
                    img_b = type(images_ab)(images_ab.tensor[1:2], [images_ab.image_sizes[1]])
                else:
                    img_a, feat_a = self._run_backbone_single(view_a, no_grad=False)
                    img_b, feat_b = self._run_backbone_single(view_b, no_grad=False)

                gt_a = [view_a["instances"].to(self.device)]
                gt_b = [view_b["instances"].to(self.device)]
                prop_a, rpn_la = self.base_detector.proposal_generator(img_a, feat_a, gt_a)
                prop_b, rpn_lb = self.base_detector.proposal_generator(img_b, feat_b, gt_b)

                ctx_a = None if drop_comp else self._extract_comp_ctx(prop_b, feat_b, view_b, view_a)
                ctx_b = None if drop_comp else self._extract_comp_ctx(prop_a, feat_a, view_a, view_b)
                det_la, _ = self._run_roi_heads_with_ctx(img_a, feat_a, prop_a, gt_a, ctx_a)
                det_lb, _ = self._run_roi_heads_with_ctx(img_b, feat_b, prop_b, gt_b, ctx_b)

                la = {**rpn_la, **det_la}
                lb = {**rpn_lb, **det_lb}
                losses = {k: la.get(k, 0.0) + lb.get(k, 0.0) for k in set(la) | set(lb)}
                return losses, 2

            tgt, cmp_v = (view_a, view_b) if sup_a else (view_b, view_a)
            img_t, feat_t = self._run_backbone_single(tgt, no_grad=False)
            gt_t = [tgt["instances"].to(self.device)]
            prop_t, rpn_lt = self.base_detector.proposal_generator(img_t, feat_t, gt_t)
            if drop_comp:
                ctx_t = None
            else:
                img_c, feat_c = self._run_backbone_single(cmp_v, no_grad=True)
                rpn = self.base_detector.proposal_generator
                rpn_was_training = rpn.training
                rpn.eval()
                try:
                    with torch.no_grad():
                        prop_c, _ = rpn(img_c, feat_c, None)
                finally:
                    rpn.train(rpn_was_training)
                ctx_t = self._extract_comp_ctx(prop_c, feat_c, cmp_v, tgt)
            det_lt, _ = self._run_roi_heads_with_ctx(img_t, feat_t, prop_t, gt_t, ctx_t)
            return {**rpn_lt, **det_lt}, 1

        # Mode inférence (Val / Test / Visualisation)
        outputs: List[Dict[str, Any]] = []
        img_a, feat_a = self._run_backbone_single(view_a, no_grad=True)
        prop_a, _ = self.base_detector.proposal_generator(img_a, feat_a, None)
        if view_b is None:
            if sup_a:
                inst_a, _ = self._infer_view_with_ctx(img_a, feat_a, prop_a, view_a["height"], view_a["width"], None)
                outputs.append({"image_id": int(view_a["image_id"]), "instances": inst_a, "attention": None})
            return outputs

        img_b, feat_b = self._run_backbone_single(view_b, no_grad=True)
        prop_b, _ = self.base_detector.proposal_generator(img_b, feat_b, None)
        if sup_a:
            ctx_a = None if self.mono_only else self._extract_comp_ctx(
                prop_b, feat_b, view_b, view_a, collect_diag=return_attention
            )
            inst_a, diag_a = self._infer_view_with_ctx(img_a, feat_a, prop_a, view_a["height"], view_a["width"], ctx_a)
            att_a = {"epiroi": diag_a, "delta_logit_abs_mean": diag_a["delta_logit_abs_mean"]} if diag_a is not None else None
            outputs.append({"image_id": int(view_a["image_id"]), "instances": inst_a, "attention": att_a})
        if sup_b:
            ctx_b = None if self.mono_only else self._extract_comp_ctx(
                prop_a, feat_a, view_a, view_b, collect_diag=return_attention
            )
            inst_b, diag_b = self._infer_view_with_ctx(img_b, feat_b, prop_b, view_b["height"], view_b["width"], ctx_b)
            att_b = {"epiroi": diag_b, "delta_logit_abs_mean": diag_b["delta_logit_abs_mean"]} if diag_b is not None else None
            outputs.append({"image_id": int(view_b["image_id"]), "instances": inst_b, "attention": att_b})
        return outputs
