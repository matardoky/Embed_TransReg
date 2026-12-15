"""Siamese Detectron2 Faster R-CNN R-101-FPN wrapper with 08d Champion warm-start."""

from __future__ import annotations

import contextlib
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from src.modeling.transreg_roi_heads import TransRegROIHeads

logger = logging.getLogger(__name__)

try:
    from detectron2 import model_zoo
    from detectron2.config import get_cfg
    from detectron2.modeling import build_model
    from detectron2.modeling.postprocessing import detector_postprocess
    from detectron2.structures import Boxes, ImageList, Instances
    from detectron2.utils.events import EventStorage, get_event_storage

    HAS_DETECTRON2 = True
except ImportError:
    HAS_DETECTRON2 = False
    model_zoo = None
    get_cfg = None
    build_model = None
    detector_postprocess = None
    Boxes = None
    ImageList = None
    Instances = None
    EventStorage = None
    get_event_storage = None


@contextlib.contextmanager
def _ensure_event_storage():
    """Ensure Detectron2 EventStorage is active during training calls."""
    if not HAS_DETECTRON2 or EventStorage is None or get_event_storage is None:
        yield
        return
    try:
        get_event_storage()
        has_active = True
    except AssertionError:
        has_active = False
    if has_active:
        yield
    else:
        with EventStorage():
            yield


class MultiviewGeneralizedRCNN(nn.Module):
    """Siamese 16-bit Faster R-CNN sharing 100% weights between CC and MLO branches."""

    def __init__(
        self,
        backbone: nn.Module,
        proposal_generator: nn.Module,
        roi_heads: TransRegROIHeads,
        pixel_mean: Sequence[float] = (78.948, 39.830, 72.911),
        pixel_std: Sequence[float] = (1.2360, 1.0523, 1.1357),
        size_divisibility: int = 32,
    ):
        super().__init__()
        self.backbone = backbone
        self.proposal_generator = proposal_generator
        self.roi_heads = roi_heads
        self.size_divisibility = int(size_divisibility)
        self.register_buffer("pixel_mean", torch.tensor(pixel_mean, dtype=torch.float32).view(-1, 1, 1), persistent=True)
        self.register_buffer("pixel_std", torch.tensor(pixel_std, dtype=torch.float32).view(-1, 1, 1), persistent=True)

    @property
    def device(self) -> torch.device:
        return self.pixel_mean.device

    def _preprocess_view_tensor(
        self, view_dict: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        if view_dict is None:
            return None

        img_t = view_dict["image"].to(device=self.device, dtype=torch.float32)
        img_norm = (img_t - self.pixel_mean) / self.pixel_std
        raw_h, raw_w = int(img_norm.shape[-2]), int(img_norm.shape[-1])
        cur_sz = (raw_h, raw_w)
        orig_sz = (int(view_dict.get("orig_height") or raw_h), int(view_dict.get("orig_width") or raw_w))
        supervise = bool(view_dict.get("supervise", True))

        targets = None
        if self.training and supervise:
            inst = Instances(cur_sz)
            boxes = view_dict.get("boxes_xyxy")
            labels = view_dict.get("labels")
            if boxes is None:
                boxes = torch.zeros((0, 4), dtype=torch.float32, device=self.device)
            else:
                boxes = boxes.to(device=self.device, dtype=torch.float32).reshape(-1, 4)
            if labels is None:
                labels = torch.zeros((len(boxes),), dtype=torch.int64, device=self.device)
            else:
                labels = labels.to(device=self.device, dtype=torch.int64)
            inst.gt_boxes = Boxes(boxes)
            inst.gt_classes = labels
            targets = [inst]

        return {
            "img_norm": img_norm,
            "targets": targets,
            "supervise": supervise,
            "cur_sz": cur_sz,
            "orig_sz": orig_sz,
        }

    def _preprocess_view(
        self, view_dict: Optional[Dict[str, Any]]
    ) -> Tuple[Optional[Any], Optional[List[Any]], bool, Tuple[int, int], Tuple[int, int]]:
        prep = self._preprocess_view_tensor(view_dict)
        if prep is None:
            return None, None, False, (0, 0), (0, 0)
        images = ImageList.from_tensors([prep["img_norm"]], self.size_divisibility)
        cur_sz = images.image_sizes[0]
        return images, prep["targets"], prep["supervise"], cur_sz, prep["orig_sz"]

    def _run_rpn_single_view(
        self,
        images: Any,
        features: Dict[str, torch.Tensor],
        targets: Optional[List[Any]],
        train_rpn: bool,
    ) -> Tuple[List[Any], Dict[str, torch.Tensor]]:
        if train_rpn and self.training and targets is not None:
            proposals, rpn_losses = self.proposal_generator(images, features, targets)
            return proposals, rpn_losses
        if self.training:
            # Companion view (supervise=False): extract FPN features with grad for cross-attention,
            # switch proposal_generator briefly to eval() so Detectron2 RPN does not assert gt_instances != None.
            was_rpn_train = self.proposal_generator.training
            self.proposal_generator.eval()
            try:
                with torch.no_grad():
                    proposals, _ = self.proposal_generator(
                        images, {k: v.detach() for k, v in features.items()}, None
                    )
            finally:
                self.proposal_generator.train(was_rpn_train)
            return proposals, {}
        proposals, _ = self.proposal_generator(images, features, None)
        return proposals, {}

    def _encode_view(
        self,
        images: Optional[Any],
        targets: Optional[List[Any]],
        train_rpn: bool,
    ) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[List[Any]], Dict[str, torch.Tensor]]:
        if images is None:
            return None, None, {}
        features = self.backbone(images.tensor)
        proposals, rpn_losses = self._run_rpn_single_view(images, features, targets, train_rpn=train_rpn)
        return features, proposals, rpn_losses

    def forward_pair(self, pair_batch: List[Dict[str, Any]], compute_attn: bool = False) -> Any:
        """Forward a list of paired (CC, MLO) dictionaries."""
        if self.training:
            with _ensure_event_storage():
                total_losses: Dict[str, torch.Tensor] = {}
                n_pairs = max(len(pair_batch), 1)
                prep_slots: List[Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = []
                flat_tensors: List[torch.Tensor] = []
                flat_indices: List[Tuple[Optional[int], Optional[int]]] = []

                for pair in pair_batch:
                    p_cc = self._preprocess_view_tensor(pair.get("cc"))
                    p_mlo = self._preprocess_view_tensor(pair.get("mlo"))
                    idx_cc: Optional[int] = None
                    idx_mlo: Optional[int] = None
                    if p_cc is not None:
                        idx_cc = len(flat_tensors)
                        flat_tensors.append(p_cc["img_norm"])
                    if p_mlo is not None:
                        idx_mlo = len(flat_tensors)
                        flat_tensors.append(p_mlo["img_norm"])
                    prep_slots.append((p_cc, p_mlo))
                    flat_indices.append((idx_cc, idx_mlo))

                if not flat_tensors:
                    return total_losses

                # Single batched ResNet-101-FPN backbone forward across all views in micro-batch
                batched_images = ImageList.from_tensors(flat_tensors, self.size_divisibility)
                all_feats = self.backbone(batched_images.tensor)

                for (p_cc, p_mlo), (idx_cc, idx_mlo) in zip(prep_slots, flat_indices):
                    feat_cc = prop_cc = tgt_cc = sz_cc = None
                    rpn_loss_cc: Dict[str, torch.Tensor] = {}
                    sup_cc = False
                    if p_cc is not None and idx_cc is not None:
                        sz_cc = batched_images.image_sizes[idx_cc]
                        im_cc = ImageList(batched_images.tensor[idx_cc : idx_cc + 1], [sz_cc])
                        feat_cc = {lvl: t[idx_cc : idx_cc + 1] for lvl, t in all_feats.items()}
                        sup_cc = bool(p_cc["supervise"])
                        tgt_cc = p_cc["targets"]
                        prop_cc, rpn_loss_cc = self._run_rpn_single_view(im_cc, feat_cc, tgt_cc, train_rpn=sup_cc)

                    feat_mlo = prop_mlo = tgt_mlo = sz_mlo = None
                    rpn_loss_mlo: Dict[str, torch.Tensor] = {}
                    sup_mlo = False
                    if p_mlo is not None and idx_mlo is not None:
                        sz_mlo = batched_images.image_sizes[idx_mlo]
                        im_mlo = ImageList(batched_images.tensor[idx_mlo : idx_mlo + 1], [sz_mlo])
                        feat_mlo = {lvl: t[idx_mlo : idx_mlo + 1] for lvl, t in all_feats.items()}
                        sup_mlo = bool(p_mlo["supervise"])
                        tgt_mlo = p_mlo["targets"]
                        prop_mlo, rpn_loss_mlo = self._run_rpn_single_view(im_mlo, feat_mlo, tgt_mlo, train_rpn=sup_mlo)

                    roi_losses = self.roi_heads.forward_pair_train_d2(
                        features_cc=feat_cc,
                        proposals_cc=prop_cc,
                        targets_cc=tgt_cc,
                        supervise_cc=sup_cc,
                        size_cc=sz_cc,
                        features_mlo=feat_mlo,
                        proposals_mlo=prop_mlo,
                        targets_mlo=tgt_mlo,
                        supervise_mlo=sup_mlo,
                        size_mlo=sz_mlo,
                    )

                    rpn_branches = [b for b in (rpn_loss_cc, rpn_loss_mlo) if b]
                    pair_losses: Dict[str, torch.Tensor] = {}
                    if rpn_branches:
                        n_rpn = float(len(rpn_branches))
                        for br in rpn_branches:
                            for k, v in br.items():
                                pair_losses[k] = pair_losses.get(k, 0.0) + v / n_rpn
                    for k, v in roi_losses.items():
                        pair_losses[k] = pair_losses.get(k, 0.0) + v

                    for k, v in pair_losses.items():
                        total_losses[k] = total_losses.get(k, 0.0) + v / float(n_pairs)
                return total_losses

        # Eval / Inference mode
        outputs: List[Dict[str, Any]] = []
        for pair in pair_batch:
            cc_in = pair.get("cc")
            mlo_in = pair.get("mlo")
            im_cc, _, _, sz_cc, orig_cc = self._preprocess_view(cc_in)
            im_mlo, _, _, sz_mlo, orig_mlo = self._preprocess_view(mlo_in)

            feat_cc, prop_cc, _ = self._encode_view(im_cc, None, train_rpn=False)
            feat_mlo, prop_mlo, _ = self._encode_view(im_mlo, None, train_rpn=False)

            inst_cc, inst_mlo, attn_bundle = self.roi_heads.forward_pair_infer_d2(
                features_cc=feat_cc,
                proposals_cc=prop_cc,
                size_cc=sz_cc,
                features_mlo=feat_mlo,
                proposals_mlo=prop_mlo,
                size_mlo=sz_mlo,
                compute_attn=compute_attn,
            )

            cc_post = detector_postprocess(inst_cc[0], orig_cc[0], orig_cc[1]) if inst_cc is not None else None
            mlo_post = detector_postprocess(inst_mlo[0], orig_mlo[0], orig_mlo[1]) if inst_mlo is not None else None
            outputs.append(
                {
                    "pair_id": pair.get("pair_id", ""),
                    "has_both_views": pair.get("has_both_views", False),
                    "cc": {"instances": cc_post, "image_id": cc_in["image_id"], "supervise": cc_in.get("supervise", True)} if cc_in is not None else None,
                    "mlo": {"instances": mlo_post, "image_id": mlo_in["image_id"], "supervise": mlo_in.get("supervise", True)} if mlo_in is not None else None,
                    "attn": attn_bundle,
                    "size_cc": sz_cc,
                    "size_mlo": sz_mlo,
                    "orig_cc": orig_cc,
                    "orig_mlo": orig_mlo,
                }
            )
        return outputs

    def forward(self, pair_batch: List[Dict[str, Any]], compute_attn: bool = False) -> Any:
        return self.forward_pair(pair_batch, compute_attn=compute_attn)


def build_transreg_detector(cfg_dict: Dict[str, Any]) -> MultiviewGeneralizedRCNN:
    """Build Detectron2 ResNet-101-FPN TransReg detector configured identically to 08d."""
    if not HAS_DETECTRON2:
        raise RuntimeError("build_transreg_detector requires detectron2 installed (Google Colab / CUDA)")

    mcfg = cfg_dict["model"]
    dcfg = cfg_dict["data"]

    d2_cfg = get_cfg()
    d2_cfg.merge_from_file(model_zoo.get_config_file(mcfg["backbone_config"]))
    d2_cfg.MODEL.WEIGHTS = ""
    d2_cfg.MODEL.BACKBONE.FREEZE_AT = int(mcfg.get("backbone_freeze_at", 0))
    d2_cfg.MODEL.ROI_HEADS.NUM_CLASSES = int(mcfg.get("num_classes", 1))
    d2_cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = float(mcfg.get("roi_score_thresh_test", 0.005))
    d2_cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = float(mcfg.get("roi_nms_thresh_test", 0.50))
    d2_cfg.TEST.DETECTIONS_PER_IMAGE = int(mcfg.get("roi_detections_per_img", 100))
    d2_cfg.INPUT.FORMAT = "BGR"
    d2_cfg.MODEL.PIXEL_MEAN = [float(x) for x in dcfg["pixel_mean_bgr"]]
    d2_cfg.MODEL.PIXEL_STD = [float(x) for x in dcfg["pixel_std_bgr"]]

    base_model = build_model(d2_cfg)
    transreg_heads = TransRegROIHeads.upgrade_from_standard(base_model.roi_heads, crossview_cfg=mcfg)

    return MultiviewGeneralizedRCNN(
        backbone=base_model.backbone,
        proposal_generator=base_model.proposal_generator,
        roi_heads=transreg_heads,
        pixel_mean=dcfg["pixel_mean_bgr"],
        pixel_std=dcfg["pixel_std_bgr"],
        size_divisibility=int(base_model.backbone.size_divisibility),
    )


def load_08d_champion_weights(
    model: nn.Module,
    ckpt_path: str | Path,
    min_match_ratio: float = 0.99,
) -> Dict[str, Any]:
    """Warm-start shared mono-view tensors from 08d Champion model_best.pth.

    Asserts >= min_match_ratio (99%) of shared backbone/RPN/box_head/box_predictor keys match
    by name and shape, while leaving CrossviewTransformer & PositionEmbeddingSine intact.
    """
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"08d Champion checkpoint not found: {p}")

    raw = torch.load(str(p), map_location="cpu", weights_only=False)
    src_sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    if not isinstance(src_sd, dict):
        raise RuntimeError(f"Invalid checkpoint state_dict structure in {p}")

    dst_sd = model.state_dict()
    mono_keys = [
        k for k in dst_sd.keys()
        if not k.startswith("roi_heads.crossview.") and not k.startswith("roi_heads.pos_encode.")
    ]
    matched: Dict[str, torch.Tensor] = {}
    mismatched_shapes: List[str] = []
    missing_from_ckpt: List[str] = []

    for k in mono_keys:
        if k not in src_sd:
            missing_from_ckpt.append(k)
            continue
        if tuple(src_sd[k].shape) != tuple(dst_sd[k].shape):
            mismatched_shapes.append(f"{k}: ckpt={tuple(src_sd[k].shape)} vs model={tuple(dst_sd[k].shape)}")
            continue
        matched[k] = src_sd[k]

    match_ratio = len(matched) / max(len(mono_keys), 1)
    if match_ratio < float(min_match_ratio) or mismatched_shapes:
        raise RuntimeError(
            f"08d warm-start verification failed: matched {len(matched)}/{len(mono_keys)} "
            f"({match_ratio:.2%} < {min_match_ratio:.2%}). Mismatches={mismatched_shapes[:5]}, Missing={missing_from_ckpt[:5]}"
        )

    dst_sd.update(matched)
    model.load_state_dict(dst_sd, strict=True)

    new_keys = [k for k in dst_sd.keys() if k not in set(mono_keys)]
    return {
        "ckpt_path": str(p),
        "mono_keys_total": len(mono_keys),
        "mono_keys_matched": len(matched),
        "match_ratio": round(match_ratio, 4),
        "new_crossview_keys": len(new_keys),
    }


def freeze_for_phase1(model: nn.Module) -> Dict[str, int]:
    """Phase 1: Freeze backbone, RPN, box_head, AND box_predictor; train ONLY Crossview + pos_encode."""
    trainable_prefixes = ("roi_heads.crossview.", "roi_heads.pos_encode.")
    n_train, n_frozen = 0, 0
    for name, p in model.named_parameters():
        if name.startswith(trainable_prefixes):
            p.requires_grad = True
            n_train += p.numel()
        else:
            p.requires_grad = False
            n_frozen += p.numel()
    return {"trainable_params": n_train, "frozen_params": n_frozen}


def unfreeze_for_phase2(model: nn.Module) -> Dict[str, int]:
    """Phase 2: Unfreeze all parameters for differential-LR end-to-end fine-tuning."""
    n_train = 0
    for _, p in model.named_parameters():
        p.requires_grad = True
        n_train += p.numel()
    return {"trainable_params": n_train, "frozen_params": 0}


def _split_decay_params(named_params: Sequence[Tuple[str, nn.Parameter]], lr: float, wd: float) -> List[Dict[str, Any]]:
    """Disable weight decay on 1D norms, biases, and LayerScale gamma parameters."""
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower() or "gamma_" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": float(lr), "weight_decay": float(wd)})
    if no_decay:
        groups.append({"params": no_decay, "lr": float(lr), "weight_decay": 0.0})
    return groups


def build_phase_optimizer(model: nn.Module, phase: int, cfg_dict: Dict[str, Any]) -> torch.optim.Optimizer:
    """Create AdamW optimizer matching official TransReg weight_decay=1e-3 & lr=1e-5 backbone."""
    tcfg = cfg_dict["training"]
    if phase == 1:
        lr1 = float(tcfg.get("phase1_lr", 5e-5))
        wd1 = float(tcfg.get("phase1_weight_decay", 1e-3))
        groups = _split_decay_params(list(model.named_parameters()), lr=lr1, wd=wd1)
        return torch.optim.AdamW(groups)
    if phase == 2:
        # box_predictor stays with backbone/box_head at 1e-5 so 08d calibration is gently refined
        cross_prefixes = ("roi_heads.crossview.", "roi_heads.pos_encode.")
        cross_named, base_named = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(cross_prefixes):
                cross_named.append((name, p))
            else:
                base_named.append((name, p))
        wd2 = float(tcfg.get("phase2_weight_decay", 1e-3))
        groups = _split_decay_params(base_named, lr=float(tcfg.get("phase2_lr_backbone", 1e-5)), wd=wd2)
        groups.extend(_split_decay_params(cross_named, lr=float(tcfg.get("phase2_lr_head", 3e-5)), wd=wd2))
        return torch.optim.AdamW(groups)
    raise ValueError(f"phase must be 1 or 2, got {phase}")
