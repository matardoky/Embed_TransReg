"""TransReg ROIHeads integrating bidirectional CrossviewTransformer into Detectron2 Faster R-CNN."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.modeling.crossview_transformer import CrossviewTransformer
from src.modeling.position_encoding import PositionEmbeddingSine

try:
    from detectron2.modeling.roi_heads import StandardROIHeads
    from detectron2.structures import Boxes, Instances

    HAS_DETECTRON2 = True
except ImportError:  # Local CPU testing without Detectron2 installed
    HAS_DETECTRON2 = False
    StandardROIHeads = nn.Module  # type: ignore[misc,assignment]
    Boxes = None  # type: ignore[assignment]
    Instances = None  # type: ignore[assignment]


class _LocalSimpleBoxHead(nn.Module):
    """Lightweight box head stub used ONLY when Detectron2 is not installed locally."""

    def __init__(self, in_channels: int = 256, pooler_res: int = 7, fc_dim: int = 1024):
        super().__init__()
        self.fc1 = nn.Linear(in_channels * pooler_res * pooler_res, fc_dim)
        self.fc2 = nn.Linear(fc_dim, fc_dim)
        self.output_shape = type("Shape", (), {"channels": fc_dim})()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.flatten(start_dim=1)
        x = F.relu(self.fc1(x))
        return F.relu(self.fc2(x))


class _LocalSimpleBoxPredictor(nn.Module):
    """Lightweight Fast R-CNN predictor stub used ONLY when Detectron2 is not installed locally."""

    def __init__(self, in_dim: int = 1024, num_classes: int = 1):
        super().__init__()
        self.num_classes = int(num_classes)
        self.cls_score = nn.Linear(in_dim, num_classes + 1)
        self.bbox_pred = nn.Linear(in_dim, num_classes * 4)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cls_score(x), self.bbox_pred(x)

    def losses(self, predictions: Tuple[torch.Tensor, torch.Tensor], proposals: Sequence[Any]) -> Dict[str, torch.Tensor]:
        scores, deltas = predictions
        gt_labels = torch.cat([p["gt_classes"] for p in proposals], dim=0)
        gt_deltas = torch.cat([p["gt_deltas"] for p in proposals], dim=0)
        loss_cls = F.cross_entropy(scores, gt_labels)
        fg_mask = gt_labels < self.num_classes
        if fg_mask.any():
            loss_box_reg = F.smooth_l1_loss(deltas[fg_mask], gt_deltas[fg_mask], reduction="sum") / max(len(gt_labels), 1)
        else:
            loss_box_reg = deltas.sum() * 0.0
        return {"loss_cls": loss_cls, "loss_box_reg": loss_box_reg}


class TransRegBoxFusionMixin:
    """Framework-agnostic cross-view box feature fusion core."""

    def _init_crossview_modules(
        self,
        d_model: int = 1024,
        nhead: int = 8,
        num_layers: int = 1,
        dim_feedforward: int = 2048,
        dropout: float = 0.15,
        use_self_attn: bool = False,
        layerscale_init: float = 1e-3,
        top_k_proposals_infer: int = 512,
        top_k_proposals_train_companion: int = 512,
        pos_scale: float = 1000.0,
    ) -> None:
        if int(d_model) % 2 != 0:
            raise ValueError(f"d_model must be even for 2D PositionEmbeddingSine, got {d_model}")
        self.pos_encode = PositionEmbeddingSine(num_pos_feats=int(d_model) // 2, normalize=True, scale=float(pos_scale))
        self.crossview = CrossviewTransformer(
            d_model=int(d_model),
            nhead=int(nhead),
            num_layers=int(num_layers),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            use_self_attn=bool(use_self_attn),
            layerscale_init=float(layerscale_init),
        )
        self.top_k_proposals_infer = int(top_k_proposals_infer)
        self.top_k_proposals_train_companion = int(top_k_proposals_train_companion)

    def fuse_single_pair_features(
        self,
        feat_cc: Optional[torch.Tensor],
        boxes_cc: Optional[torch.Tensor],
        size_cc: Optional[Tuple[int, int]],
        feat_mlo: Optional[torch.Tensor],
        boxes_mlo: Optional[torch.Tensor],
        size_mlo: Optional[Tuple[int, int]],
        compute_attn: bool = False,
        mem_feat_cc: Optional[torch.Tensor] = None,
        mem_boxes_cc: Optional[torch.Tensor] = None,
        mem_feat_mlo: Optional[torch.Tensor] = None,
        mem_boxes_mlo: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
        """Fuse (N_cc, D) and (N_mlo, D) box features via PositionEmbeddingSine + CrossviewTransformer.

        Supports separate pure-RPN memory features/boxes (mem_feat_*, mem_boxes_*) during training
        so appended GT boxes in label_and_sample_proposals never leak into cross-attention keys/values.
        """
        eff_mem_cc = feat_cc if mem_feat_cc is None else mem_feat_cc
        eff_mem_mlo = feat_mlo if mem_feat_mlo is None else mem_feat_mlo
        if (
            feat_cc is None
            or feat_mlo is None
            or eff_mem_cc is None
            or eff_mem_mlo is None
            or feat_cc.shape[0] == 0
            or feat_mlo.shape[0] == 0
            or eff_mem_cc.shape[0] == 0
            or eff_mem_mlo.shape[0] == 0
        ):
            return feat_cc, feat_mlo, {"attn_cc_to_mlo": None, "attn_mlo_to_cc": None}

        assert boxes_cc is not None and size_cc is not None
        assert boxes_mlo is not None and size_mlo is not None

        pos_cc = self.pos_encode(boxes_cc, size_cc).unsqueeze(0)
        pos_mlo = self.pos_encode(boxes_mlo, size_mlo).unsqueeze(0)

        pos_mem_cc = (
            self.pos_encode(mem_boxes_cc, size_cc).unsqueeze(0)
            if (mem_feat_cc is not None and mem_boxes_cc is not None)
            else None
        )
        pos_mem_mlo = (
            self.pos_encode(mem_boxes_mlo, size_mlo).unsqueeze(0)
            if (mem_feat_mlo is not None and mem_boxes_mlo is not None)
            else None
        )

        out_cc_b, out_mlo_b, attn = self.crossview(
            feat_cc=feat_cc.unsqueeze(0),
            feat_mlo=feat_mlo.unsqueeze(0),
            pos_cc=pos_cc,
            pos_mlo=pos_mlo,
            compute_attn=compute_attn,
            mem_cc=mem_feat_cc.unsqueeze(0) if mem_feat_cc is not None else None,
            mem_mlo=mem_feat_mlo.unsqueeze(0) if mem_feat_mlo is not None else None,
            pos_mem_cc=pos_mem_cc,
            pos_mem_mlo=pos_mem_mlo,
        )
        assert out_cc_b is not None and out_mlo_b is not None
        return out_cc_b.squeeze(0), out_mlo_b.squeeze(0), attn


class TransRegROIHeads(TransRegBoxFusionMixin, StandardROIHeads):
    """ROIHeads preserving exact 08d box_pooler/box_head/box_predictor keys plus CrossviewTransformer."""

    def __init__(
        self,
        cfg=None,
        input_shape=None,
        *,
        crossview_cfg: Optional[Dict[str, Any]] = None,
        standalone_in_channels: int = 256,
        standalone_num_classes: int = 1,
    ):
        cv_cfg = crossview_cfg or {}
        if cfg is not None and input_shape is not None and HAS_DETECTRON2:
            super().__init__(cfg, input_shape)
            d_model = int(getattr(self.box_head.output_shape, "channels", cv_cfg.get("d_model", 1024)))
        else:
            nn.Module.__init__(self)
            d_model = int(cv_cfg.get("d_model", 1024))
            self.box_head = _LocalSimpleBoxHead(in_channels=standalone_in_channels, fc_dim=d_model)
            self.box_predictor = _LocalSimpleBoxPredictor(in_dim=d_model, num_classes=standalone_num_classes)
            self.box_pooler = None
            self.in_features = ["p2", "p3", "p4", "p5"]

        self._init_crossview_modules(
            d_model=d_model,
            nhead=int(cv_cfg.get("nhead", 8)),
            num_layers=int(cv_cfg.get("num_layers", 1)),
            dim_feedforward=int(cv_cfg.get("dim_feedforward", 2048)),
            dropout=float(cv_cfg.get("dropout", 0.15)),
            use_self_attn=bool(cv_cfg.get("use_self_attn", False)),
            layerscale_init=float(cv_cfg.get("layerscale_init", 1e-3)),
            top_k_proposals_infer=int(cv_cfg.get("top_k_proposals_infer", 512)),
            top_k_proposals_train_companion=int(cv_cfg.get("top_k_proposals_train_companion", 512)),
            pos_scale=float(cv_cfg.get("pos_scale", 1000.0)),
        )

    @classmethod
    def upgrade_from_standard(cls, std_heads: StandardROIHeads, crossview_cfg: Optional[Dict[str, Any]] = None) -> "TransRegROIHeads":
        """Wrap an already-constructed Detectron2 StandardROIHeads instance in-place without losing any attribute."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        for k, v in std_heads.__dict__.items():
            if k.startswith("_") and k in ("_modules", "_parameters", "_buffers"):
                continue
            setattr(obj, k, v)
        for k, m in std_heads._modules.items():
            obj.add_module(k, m)
        for k, p in std_heads._parameters.items():
            obj.register_parameter(k, p)
        for k, b in std_heads._buffers.items():
            obj.register_buffer(k, b)

        cv_cfg = crossview_cfg or {}
        d_model = int(getattr(obj.box_head.output_shape, "channels", cv_cfg.get("d_model", 1024)))
        obj._init_crossview_modules(
            d_model=d_model,
            nhead=int(cv_cfg.get("nhead", 8)),
            num_layers=int(cv_cfg.get("num_layers", 1)),
            dim_feedforward=int(cv_cfg.get("dim_feedforward", 2048)),
            dropout=float(cv_cfg.get("dropout", 0.15)),
            use_self_attn=bool(cv_cfg.get("use_self_attn", False)),
            layerscale_init=float(cv_cfg.get("layerscale_init", 1e-3)),
            top_k_proposals_infer=int(cv_cfg.get("top_k_proposals_infer", 512)),
            top_k_proposals_train_companion=int(cv_cfg.get("top_k_proposals_train_companion", 512)),
            pos_scale=float(cv_cfg.get("pos_scale", 1000.0)),
        )
        return obj

    def _extract_box_features_d2(
        self, features: Dict[str, torch.Tensor], proposal_boxes: List[Any]
    ) -> torch.Tensor:
        feat_list = [features[f] for f in self.box_in_features]
        pooled = self.box_pooler(feat_list, proposal_boxes)
        return self.box_head(pooled)

    def _select_top_k_proposals(self, proposals: Any, top_k: int) -> Any:
        if len(proposals) <= top_k:
            return proposals
        if hasattr(proposals, "objectness_logits"):
            idx = torch.topk(proposals.objectness_logits, k=top_k, sorted=True).indices
            return proposals[idx]
        return proposals[:top_k]

    def forward_pair_train_d2(
        self,
        features_cc: Optional[Dict[str, torch.Tensor]],
        proposals_cc: Optional[List[Any]],
        targets_cc: Optional[List[Any]],
        supervise_cc: bool,
        size_cc: Optional[Tuple[int, int]],
        features_mlo: Optional[Dict[str, torch.Tensor]],
        proposals_mlo: Optional[List[Any]],
        targets_mlo: Optional[List[Any]],
        supervise_mlo: bool,
        size_mlo: Optional[Tuple[int, int]],
    ) -> Dict[str, torch.Tensor]:
        """Train forward for one (CC, MLO) pair in Detectron2 without leaking GT boxes into K/V memory."""
        if not HAS_DETECTRON2:
            raise RuntimeError("forward_pair_train_d2 requires Detectron2")

        has_cc = features_cc is not None and proposals_cc is not None
        has_mlo = features_mlo is not None and proposals_mlo is not None

        samp_cc = samp_mlo = None
        feat_cc = feat_mlo = None
        boxes_cc = boxes_mlo = None
        mem_feat_cc = mem_feat_mlo = None
        mem_boxes_cc = mem_boxes_mlo = None

        # Pure RPN top-K memory proposals (extracted BEFORE label_and_sample_proposals appends GT boxes!)
        if has_cc and has_mlo:
            raw_top_cc = [self._select_top_k_proposals(proposals_cc[0], self.top_k_proposals_train_companion)]
            pb_mem_cc = [p.proposal_boxes for p in raw_top_cc]
            mem_feat_cc = self._extract_box_features_d2(features_cc, pb_mem_cc)
            mem_boxes_cc = pb_mem_cc[0].tensor

            raw_top_mlo = [self._select_top_k_proposals(proposals_mlo[0], self.top_k_proposals_train_companion)]
            pb_mem_mlo = [p.proposal_boxes for p in raw_top_mlo]
            mem_feat_mlo = self._extract_box_features_d2(features_mlo, pb_mem_mlo)
            mem_boxes_mlo = pb_mem_mlo[0].tensor

        if has_cc:
            if supervise_cc and targets_cc is not None:
                # Copy proposals list so in-place GT appending never mutates raw RPN proposals
                samp_cc = self.label_and_sample_proposals([proposals_cc[0]], targets_cc)
                pb_cc = [p.proposal_boxes for p in samp_cc]
                feat_cc = self._extract_box_features_d2(features_cc, pb_cc)
                boxes_cc = pb_cc[0].tensor
            else:
                feat_cc = mem_feat_cc
                boxes_cc = mem_boxes_cc

        if has_mlo:
            if supervise_mlo and targets_mlo is not None:
                samp_mlo = self.label_and_sample_proposals([proposals_mlo[0]], targets_mlo)
                pb_mlo = [p.proposal_boxes for p in samp_mlo]
                feat_mlo = self._extract_box_features_d2(features_mlo, pb_mlo)
                boxes_mlo = pb_mlo[0].tensor
            else:
                feat_mlo = mem_feat_mlo
                boxes_mlo = mem_boxes_mlo

        fused_cc, fused_mlo, _ = self.fuse_single_pair_features(
            feat_cc=feat_cc,
            boxes_cc=boxes_cc,
            size_cc=size_cc,
            feat_mlo=feat_mlo,
            boxes_mlo=boxes_mlo,
            size_mlo=size_mlo,
            compute_attn=False,
            mem_feat_cc=mem_feat_cc,
            mem_boxes_cc=mem_boxes_cc,
            mem_feat_mlo=mem_feat_mlo,
            mem_boxes_mlo=mem_boxes_mlo,
        )

        losses: Dict[str, torch.Tensor] = {}
        loss_branches: List[Dict[str, torch.Tensor]] = []
        if supervise_cc and fused_cc is not None and samp_cc is not None:
            preds_cc = self.box_predictor(fused_cc)
            l_cc = self.box_predictor.losses(preds_cc, samp_cc)
            loss_branches.append(l_cc)
        if supervise_mlo and fused_mlo is not None and samp_mlo is not None:
            preds_mlo = self.box_predictor(fused_mlo)
            l_mlo = self.box_predictor.losses(preds_mlo, samp_mlo)
            loss_branches.append(l_mlo)

        if not loss_branches:
            raise RuntimeError("At least one view in a training pair must have supervise=True")

        n_sup = float(len(loss_branches))
        for br in loss_branches:
            for k, v in br.items():
                losses[k] = losses.get(k, 0.0) + v / n_sup
        return losses

    def forward_pair_infer_d2(
        self,
        features_cc: Optional[Dict[str, torch.Tensor]],
        proposals_cc: Optional[List[Any]],
        size_cc: Optional[Tuple[int, int]],
        features_mlo: Optional[Dict[str, torch.Tensor]],
        proposals_mlo: Optional[List[Any]],
        size_mlo: Optional[Tuple[int, int]],
        compute_attn: bool = False,
    ) -> Tuple[Optional[List[Any]], Optional[List[Any]], Dict[str, Any]]:
        """Inference forward for one (CC, MLO) pair with optional cross-attention export."""
        if not HAS_DETECTRON2:
            raise RuntimeError("forward_pair_infer_d2 requires Detectron2")

        top_cc = top_mlo = None
        feat_cc = feat_mlo = None
        boxes_cc = boxes_mlo = None

        if features_cc is not None and proposals_cc is not None:
            top_cc = [self._select_top_k_proposals(proposals_cc[0], self.top_k_proposals_infer)]
            pb_cc = [p.proposal_boxes for p in top_cc]
            feat_cc = self._extract_box_features_d2(features_cc, pb_cc)
            boxes_cc = pb_cc[0].tensor

        if features_mlo is not None and proposals_mlo is not None:
            top_mlo = [self._select_top_k_proposals(proposals_mlo[0], self.top_k_proposals_infer)]
            pb_mlo = [p.proposal_boxes for p in top_mlo]
            feat_mlo = self._extract_box_features_d2(features_mlo, pb_mlo)
            boxes_mlo = pb_mlo[0].tensor

        fused_cc, fused_mlo, attn = self.fuse_single_pair_features(
            feat_cc=feat_cc,
            boxes_cc=boxes_cc,
            size_cc=size_cc,
            feat_mlo=feat_mlo,
            boxes_mlo=boxes_mlo,
            size_mlo=size_mlo,
            compute_attn=compute_attn,
        )

        inst_cc = inst_mlo = None
        if fused_cc is not None and top_cc is not None:
            preds_cc = self.box_predictor(fused_cc)
            inst_cc, _ = self.box_predictor.inference(preds_cc, top_cc)
        if fused_mlo is not None and top_mlo is not None:
            preds_mlo = self.box_predictor(fused_mlo)
            inst_mlo, _ = self.box_predictor.inference(preds_mlo, top_mlo)

        attn_bundle: Dict[str, Any] = {
            **attn,
            "proposal_boxes_cc": boxes_cc.detach().cpu() if boxes_cc is not None else None,
            "proposal_boxes_mlo": boxes_mlo.detach().cpu() if boxes_mlo is not None else None,
        }
        return inst_cc, inst_mlo, attn_bundle

    def forward_pair_standalone(
        self,
        pooled_cc: Optional[torch.Tensor],
        boxes_cc: Optional[torch.Tensor],
        size_cc: Optional[Tuple[int, int]],
        proposals_cc: Optional[Sequence[Dict[str, torch.Tensor]]],
        supervise_cc: bool,
        pooled_mlo: Optional[torch.Tensor],
        boxes_mlo: Optional[torch.Tensor],
        size_mlo: Optional[Tuple[int, int]],
        proposals_mlo: Optional[Sequence[Dict[str, torch.Tensor]]],
        supervise_mlo: bool,
        compute_attn: bool = False,
        mem_pooled_cc: Optional[torch.Tensor] = None,
        mem_boxes_cc: Optional[torch.Tensor] = None,
        mem_pooled_mlo: Optional[torch.Tensor] = None,
        mem_boxes_mlo: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Pure-PyTorch forward for unit testing and Detectron2-free verification."""
        feat_cc = self.box_head(pooled_cc) if pooled_cc is not None else None
        feat_mlo = self.box_head(pooled_mlo) if pooled_mlo is not None else None
        mem_feat_cc = self.box_head(mem_pooled_cc) if mem_pooled_cc is not None else None
        mem_feat_mlo = self.box_head(mem_pooled_mlo) if mem_pooled_mlo is not None else None

        fused_cc, fused_mlo, attn = self.fuse_single_pair_features(
            feat_cc=feat_cc,
            boxes_cc=boxes_cc,
            size_cc=size_cc,
            feat_mlo=feat_mlo,
            boxes_mlo=boxes_mlo,
            size_mlo=size_mlo,
            compute_attn=compute_attn,
            mem_feat_cc=mem_feat_cc,
            mem_boxes_cc=mem_boxes_cc,
            mem_feat_mlo=mem_feat_mlo,
            mem_boxes_mlo=mem_boxes_mlo,
        )

        out: Dict[str, Any] = {"fused_cc": fused_cc, "fused_mlo": fused_mlo, "attn": attn, "losses": {}}
        if self.training:
            losses: Dict[str, torch.Tensor] = {}
            branches = []
            if supervise_cc and fused_cc is not None and proposals_cc is not None:
                branches.append(self.box_predictor.losses(self.box_predictor(fused_cc), proposals_cc))
            if supervise_mlo and fused_mlo is not None and proposals_mlo is not None:
                branches.append(self.box_predictor.losses(self.box_predictor(fused_mlo), proposals_mlo))
            if not branches:
                raise RuntimeError("At least one view must have supervise=True during training")
            n_sup = float(len(branches))
            for br in branches:
                for k, v in br.items():
                    losses[k] = losses.get(k, 0.0) + v / n_sup
            out["losses"] = losses
        else:
            out["preds_cc"] = self.box_predictor(fused_cc) if fused_cc is not None else None
            out["preds_mlo"] = self.box_predictor(fused_mlo) if fused_mlo is not None else None
        return out
