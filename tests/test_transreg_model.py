"""Tests for PositionEmbeddingSine, CrossviewTransformer, TransRegROIHeads, 08d warm-start, and 16-bit mapper."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.data.mapper_16bit_pair import PairedMammogramMapper
from src.engine.train_transreg import TransRegTrainer
from src.modeling.crossview_transformer import CrossviewTransformer
from src.modeling.position_encoding import PositionEmbeddingSine
from src.modeling.transreg_rcnn import (
    MultiviewGeneralizedRCNN,
    freeze_for_phase1,
    load_08d_champion_weights,
    unfreeze_for_phase2,
)
from src.modeling.transreg_roi_heads import TransRegROIHeads


def test_position_embedding_sine_shapes_and_empty():
    pos = PositionEmbeddingSine(num_pos_feats=512)
    boxes = torch.tensor([[10.0, 20.0, 50.0, 80.0], [100.0, 120.0, 160.0, 200.0]], dtype=torch.float32)
    emb = pos(boxes, (400, 300))
    assert emb.shape == (2, 1024)
    assert torch.isfinite(emb).all()

    empty_emb = pos(torch.zeros((0, 4), dtype=torch.float32), (400, 300))
    assert empty_emb.shape == (0, 1024)


def test_crossview_transformer_bidirectional_gamma_zero_and_monoview():
    torch.manual_seed(0)
    cv = CrossviewTransformer(d_model=1024, nhead=8, num_layers=2, dim_feedforward=2048, layerscale_init=1e-3)
    cv.eval()

    feat_cc = torch.randn(1, 16, 1024, requires_grad=True)
    feat_mlo = torch.randn(1, 12, 1024, requires_grad=True)
    pos_cc = torch.randn(1, 16, 1024)
    pos_mlo = torch.randn(1, 12, 1024)

    # 1. Paired bidirectional + attention weights sum to 1.0
    out_cc, out_mlo, attn = cv(feat_cc, feat_mlo, pos_cc, pos_mlo, compute_attn=True)
    assert out_cc.shape == feat_cc.shape
    assert out_mlo.shape == feat_mlo.shape
    assert attn["attn_cc_to_mlo"].shape == (1, 16, 12)
    assert attn["attn_mlo_to_cc"].shape == (1, 12, 16)
    assert torch.allclose(attn["attn_cc_to_mlo"].sum(dim=-1), torch.ones(1, 16), atol=1e-5)
    assert torch.allclose(attn["attn_mlo_to_cc"].sum(dim=-1), torch.ones(1, 12), atol=1e-5)

    # 2. Backward gradient flow into LayerScale gamma parameters
    loss = out_cc.pow(2).sum() + out_mlo.pow(2).sum()
    loss.backward()
    assert cv.gamma_cc.grad is not None and cv.gamma_mlo.grad is not None

    # 3. Mono-view bypass (feat_mlo=None) produces exact identity & None attn
    out_mono, out_none, attn_mono = cv(feat_cc.detach(), None, pos_cc, None, compute_attn=True)
    assert torch.allclose(out_mono, feat_cc.detach(), atol=1e-6)
    assert out_none is None
    assert attn_mono["attn_cc_to_mlo"] is None

    # 4. Exact gamma=0 identity guarantee (Epoch 0.0 == 08d baseline invariant)
    with torch.no_grad():
        cv.gamma_cc.zero_()
        cv.gamma_mlo.zero_()
    out_id_cc, out_id_mlo, _ = cv(feat_cc.detach(), feat_mlo.detach(), pos_cc, pos_mlo, compute_attn=False)
    assert torch.allclose(out_id_cc, feat_cc.detach(), atol=1e-6)
    assert torch.allclose(out_id_mlo, feat_mlo.detach(), atol=1e-6)


def test_transreg_roi_heads_standalone_train_companion_and_monoview():
    heads = TransRegROIHeads(
        crossview_cfg={"d_model": 128, "nhead": 4, "num_layers": 2, "dim_feedforward": 256, "layerscale_init": 1e-2},
        standalone_in_channels=16,
        standalone_num_classes=1,
    )
    heads.train()

    pooled_cc = torch.randn(10, 16, 7, 7)
    boxes_cc = torch.rand(10, 4) * 100.0 + torch.tensor([0.0, 0.0, 120.0, 120.0])
    props_cc = [{"gt_classes": torch.randint(0, 2, (10,)), "gt_deltas": torch.randn(10, 4)}]

    pooled_mlo = torch.randn(8, 16, 7, 7)
    boxes_mlo = torch.rand(8, 4) * 100.0 + torch.tensor([0.0, 0.0, 120.0, 120.0])

    # Companion MLO has supervise_mlo=False -> loss comes purely from CC while gradients still flow through crossview
    out = heads.forward_pair_standalone(
        pooled_cc=pooled_cc,
        boxes_cc=boxes_cc,
        size_cc=(256, 256),
        proposals_cc=props_cc,
        supervise_cc=True,
        pooled_mlo=pooled_mlo,
        boxes_mlo=boxes_mlo,
        size_mlo=(256, 256),
        proposals_mlo=None,
        supervise_mlo=False,
        compute_attn=True,
    )
    total_loss = sum(out["losses"].values())
    assert torch.isfinite(total_loss)
    total_loss.backward()
    assert heads.crossview.gamma_cc.grad is not None


def test_load_08d_champion_weights_and_phase_freezing(tmp_path: Path):
    heads = TransRegROIHeads(
        crossview_cfg={"d_model": 64, "nhead": 4, "num_layers": 1, "dim_feedforward": 128},
        standalone_in_channels=8,
        standalone_num_classes=1,
    )
    # Build matching synthetic 08d state dict (with prefixes simulating roi_heads.*)
    class DummyDetector(torch.nn.Module):
        def __init__(self, roi):
            super().__init__()
            self.backbone = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.proposal_generator = torch.nn.Conv2d(8, 8, 1)
            self.roi_heads = roi

    model = DummyDetector(heads)
    sd = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("roi_heads.crossview.") and not k.startswith("roi_heads.pos_encode.")}
    ckpt_p = tmp_path / "model_best.pth"
    torch.save({"model": sd}, ckpt_p)

    report = load_08d_champion_weights(model, ckpt_p, min_match_ratio=0.99)
    assert report["match_ratio"] == 1.0
    assert report["new_crossview_keys"] > 0

    # Verify corrupt checkpoint fails threshold
    bad_ckpt = tmp_path / "bad.pth"
    torch.save({"model": {"unrelated.weight": torch.zeros(2, 2)}}, bad_ckpt)
    with pytest.raises(RuntimeError, match="warm-start verification failed"):
        load_08d_champion_weights(model, bad_ckpt, min_match_ratio=0.99)

    # Verify Phase 1 / Phase 2 freeze helpers
    st1 = freeze_for_phase1(model)
    assert st1["frozen_params"] > 0 and st1["trainable_params"] > 0
    st2 = unfreeze_for_phase2(model)
    assert st2["frozen_params"] == 0 and st2["trainable_params"] > st1["trainable_params"]


def test_mapper_16bit_pair_preserves_air_and_handles_monoview(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    # Create synthetic 16-bit PNG with black air border (0) and circular tissue mass
    arr = np.zeros((320, 260), dtype=np.uint16)
    arr[40:280, 30:220] = 2800
    arr[110:155, 90:145] = 4600
    cv2.imwrite(str(img_dir / "PAT_T_ACC_T_L_CC_01.png"), arr)

    pair_rec = {
        "pair_id": "tr_000001",
        "has_both_views": False,
        "cc": {
            "image_id": 1,
            "file_name": "PAT_T_ACC_T_L_CC_01.png",
            "width": 260,
            "height": 320,
            "view": "CC",
            "canonical_view": "CC",
            "supervise": True,
            "annotations": [{"bbox": [90, 110, 55, 45], "iscrowd": 0}],
        },
        "mlo": None,
    }

    mapper_tr = PairedMammogramMapper(
        primary_img_dir=str(img_dir),
        is_train=True,
        min_size_train=(256,),
        max_size_train=512,
        photometric_aug_prob=1.0,
        lesion_crop_prob=1.0,
        seed=123,
    )
    out_tr = mapper_tr(pair_rec)
    assert out_tr["has_both_views"] is False
    assert out_tr["mlo"] is None
    assert out_tr["cc"]["image"].dtype == torch.float32
    assert out_tr["cc"]["image"].shape[0] == 3
    assert out_tr["cc"]["boxes_xyxy"].shape[1] == 4

    # Eval mode must be deterministic and preserve pure air=0 border in Global/Dense channels
    mapper_ev = PairedMammogramMapper(primary_img_dir=str(img_dir), is_train=False, min_size_test=256, max_size_test=512)
    out_ev1 = mapper_ev(pair_rec)
    out_ev2 = mapper_ev(pair_rec)
    assert torch.allclose(out_ev1["cc"]["image"], out_ev2["cc"]["image"])
    assert float(out_ev1["cc"]["image"][2, 0, 0]) == 0.0


def test_encode_view_companion_switches_rpn_to_eval_and_restores_train():
    class StrictD2Backbone(torch.nn.Module):
        def forward(self, x):
            return {"p2": x}

    class StrictD2RPN(torch.nn.Module):
        def forward(self, images, features, gt_instances=None):
            # Exact Detectron2 RPN.forward assertion!
            assert not self.training or gt_instances is not None, "RPN requires gt_instances in training!"
            return ["prop"], ({"loss_rpn_cls": features["p2"].sum() * 0.0} if self.training else {})

    class FakeImages:
        def __init__(self):
            self.tensor = torch.randn(1, 3, 16, 16, requires_grad=True)

    heads = TransRegROIHeads(crossview_cfg={"d_model": 64, "nhead": 4, "num_layers": 1, "dim_feedforward": 128}, standalone_in_channels=8)
    rcnn = MultiviewGeneralizedRCNN(backbone=StrictD2Backbone(), proposal_generator=StrictD2RPN(), roi_heads=heads)
    rcnn.train()

    feats, props, rpn_losses = rcnn._encode_view(FakeImages(), targets=None, train_rpn=False)
    assert feats["p2"].requires_grad is True
    assert props == ["prop"]
    assert rpn_losses == {}
    assert rcnn.proposal_generator.training is True


def test_trainer_resume_skips_completed_steps(tmp_path: Path):
    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.tensor(1.0))
            self.roi_heads_cross = torch.nn.Parameter(torch.tensor(1.0))
            self.steps_called = 0

        def forward_pair(self, pair_batch, compute_attn=False):
            self.steps_called += 1
            return {"loss_cls": (self.w - 0.0).pow(2) + (self.roi_heads_cross - 0.0).pow(2)}

    # Add dummy parameter prefix matching Phase 1 trainable prefix
    class TinyWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)
            self.roi_heads = torch.nn.Module()
            self.roi_heads.crossview = torch.nn.Linear(2, 2)
            self.steps_called = 0

        def forward_pair(self, pair_batch, compute_attn=False):
            self.steps_called += 1
            return {"loss_cls": self.roi_heads.crossview.weight.pow(2).sum()}

    cfg = {
        "training": {
            "phase1_epochs": 2.0,
            "phase1_lr": 1e-3,
            "phase1_weight_decay": 0.0,
            "phase2_epochs": 1.0,
            "phase2_lr_backbone": 1e-4,
            "phase2_lr_head": 1e-3,
            "phase2_weight_decay": 0.0,
            "grad_accum_steps": 1,
            "amp": False,
            "clip_grad_norm": 1.0,
            "eval_every_epochs": 1.0,
            "run_epoch0_baseline_check": False,
        },
        "evaluation": {"iou_froc": 0.2, "iou_ap50": 0.5, "iou_ap25": 0.25},
    }
    loader = [[{"pair_id": "p1"}], [{"pair_id": "p2"}]]  # 2 steps/epoch -> 4 steps Phase 1, 2 steps Phase 2

    m1 = TinyWrapper()
    tr1 = TransRegTrainer(m1, cfg_dict=cfg, run_dir=tmp_path / "run")
    res1 = tr1.fit(loader)
    assert m1.steps_called == 6  # 4 Phase 1 + 2 Phase 2

    # Resume when last_checkpoint already completed Phase 2 step 2 -> should execute 0 more steps!
    m2 = TinyWrapper()
    tr2 = TransRegTrainer(m2, cfg_dict=cfg, run_dir=tmp_path / "run")
    res2 = tr2.fit(loader)
    assert m2.steps_called == 0
    assert res2["val_history"] == res1["val_history"]
