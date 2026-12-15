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


def test_v2_position_encoding_scale1000_spectrum_and_scale_invariance():
    pos = PositionEmbeddingSine(num_pos_feats=512, normalize=True, scale=1000.0)
    boxes = torch.tensor(
        [[10.0, 20.0, 50.0, 60.0], [150.0, 200.0, 250.0, 320.0], [260.0, 340.0, 290.0, 390.0]],
        dtype=torch.float32,
    )
    emb_base = pos(boxes, (400, 300))
    # High-wavelength channels (last 128 dims) must vary significantly across breast positions (not collapsed)
    assert float(emb_base[:, -128:].std()) > 0.02
    # Scale invariance across multi-scale resizing (e.g. 1.5x)
    emb_rescaled = pos(boxes * 1.5, (600, 450))
    assert torch.allclose(emb_base, emb_rescaled, atol=1e-5)


def test_v2_separate_query_and_memory_kv_and_frozen_box_predictor():
    heads = TransRegROIHeads(
        crossview_cfg={"d_model": 64, "nhead": 4, "num_layers": 1, "dim_feedforward": 128, "layerscale_init": 1e-2},
        standalone_in_channels=8,
        standalone_num_classes=1,
    )

    class DummyDetector(torch.nn.Module):
        def __init__(self, roi):
            super().__init__()
            self.backbone = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.roi_heads = roi

    det = DummyDetector(heads)
    freeze_for_phase1(det)
    # Phase 1 MUST keep box_predictor frozen so 08d hyperplane does not drift
    for name, p in det.named_parameters():
        if name.startswith("roi_heads.box_predictor."):
            assert p.requires_grad is False
        elif name.startswith("roi_heads.crossview."):
            assert p.requires_grad is True

    # Separate N_q=14 sampled queries vs N_mem=9 pure RPN memory proposals
    heads.eval()
    q_cc = torch.relu(torch.randn(14, 8, 7, 7) * 10.0)
    b_q_cc = torch.rand(14, 4) * 100.0
    m_cc = torch.relu(torch.randn(9, 8, 7, 7) * 10.0)
    b_m_cc = torch.rand(9, 4) * 100.0

    q_mlo = torch.relu(torch.randn(11, 8, 7, 7) * 10.0)
    b_q_mlo = torch.rand(11, 4) * 100.0
    m_mlo = torch.relu(torch.randn(7, 8, 7, 7) * 10.0)
    b_m_mlo = torch.rand(7, 4) * 100.0

    out = heads.forward_pair_standalone(
        pooled_cc=q_cc,
        boxes_cc=b_q_cc,
        size_cc=(200, 200),
        proposals_cc=None,
        supervise_cc=True,
        pooled_mlo=q_mlo,
        boxes_mlo=b_q_mlo,
        size_mlo=(200, 200),
        proposals_mlo=None,
        supervise_mlo=True,
        compute_attn=True,
        mem_pooled_cc=m_cc,
        mem_boxes_cc=b_m_cc,
        mem_pooled_mlo=m_mlo,
        mem_boxes_mlo=b_m_mlo,
    )
    assert out["attn"]["attn_cc_to_mlo"].shape == (1, 14, 7)
    assert out["attn"]["attn_mlo_to_cc"].shape == (1, 11, 9)
    assert torch.allclose(out["attn"]["attn_cc_to_mlo"].sum(dim=-1), torch.ones(1, 14), atol=1e-5)


def test_v2_synchronized_pair_hflip_and_phase2_reloads_best(tmp_path: Path):
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    arr = np.full((160, 128), 3000, dtype=np.uint16)
    cv2.imwrite(str(img_dir / "cc.png"), arr)
    cv2.imwrite(str(img_dir / "mlo.png"), arr)

    pair_rec = {
        "pair_id": "p_sync",
        "has_both_views": True,
        "cc": {"image_id": 1, "file_name": "cc.png", "width": 128, "height": 160, "view": "CC", "canonical_view": "CC", "supervise": True, "annotations": []},
        "mlo": {"image_id": 2, "file_name": "mlo.png", "width": 128, "height": 160, "view": "MLO", "canonical_view": "MLO", "supervise": True, "annotations": []},
    }
    mapper = PairedMammogramMapper(primary_img_dir=str(img_dir), is_train=True, min_size_train=(128, 160), max_size_train=300, seed=7)
    flips = []
    for _ in range(24):
        res = mapper(pair_rec)
        fl_cc = res["cc"]["aug_meta"]["flipped_h"]
        fl_mlo = res["mlo"]["aug_meta"]["flipped_h"]
        assert fl_cc == fl_mlo, "HorizontalFlip MUST be synchronized across (CC, MLO) pair!"
        assert res["cc"]["height"] == res["mlo"]["height"]
        flips.append(fl_cc)
    assert True in flips and False in flips

    # Verify Phase 2 reloads model_best.pth saved before/during Phase 1
    class BestReloadWrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)
            self.roi_heads = torch.nn.Module()
            self.roi_heads.crossview = torch.nn.Linear(2, 2)
            self.phase2_saw_best_weight = False

        def forward_pair(self, pair_batch, compute_attn=False):
            if self.backbone.weight.requires_grad:
                # We are in Phase 2: check if best marker (42.0) was reloaded!
                if torch.allclose(self.backbone.weight, torch.full_like(self.backbone.weight, 42.0)):
                    self.phase2_saw_best_weight = True
            return {"loss_cls": self.roi_heads.crossview.weight.pow(2).sum()}

    m = BestReloadWrapper()
    run_d = tmp_path / "run_best"
    run_d.mkdir()
    best_sd = {k: v.clone() for k, v in m.state_dict().items()}
    best_sd["backbone.weight"].fill_(42.0)
    torch.save({"model": best_sd, "best_val_froc": 0.60}, run_d / "model_best.pth")

    cfg = {
        "training": {
            "phase1_epochs": 1.0,
            "phase1_lr": 1e-3,
            "phase2_epochs": 1.0,
            "phase2_lr_backbone": 0.0,
            "phase2_lr_head": 1e-4,
            "warmup_ratio": 0.25,
            "grad_accum_steps": 1,
            "amp": False,
            "eval_every_epochs": 1.0,
            "run_epoch0_baseline_check": False,
        },
        "evaluation": {"iou_froc": 0.2, "iou_ap50": 0.5, "iou_ap25": 0.25},
    }
    loader = [[{"pair_id": f"p{i}"}] for i in range(4)]
    trainer = TransRegTrainer(m, cfg_dict=cfg, run_dir=run_d)
    trainer.best_val_froc = 0.60
    trainer.fit(loader)
    assert m.phase2_saw_best_weight is True


def test_v2_phase1_skips_monoview_without_crash_and_phase2_trains_all_monoviews(tmp_path: Path):
    """Verify Phase 1 warms Crossview on paired records without crashing on mono-views, and Phase 2 trains 100% of mono-views."""
    heads = TransRegROIHeads(
        crossview_cfg={"d_model": 64, "nhead": 4, "num_layers": 1, "dim_feedforward": 128, "layerscale_init": 1e-2},
        standalone_in_channels=8,
        standalone_num_classes=1,
    )

    class RealisticMixedDetector(torch.nn.Module):
        def __init__(self, roi):
            super().__init__()
            self.backbone = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.roi_heads = roi
            self.ph1_mono_calls = 0
            self.ph1_paired_calls = 0
            self.ph2_mono_calls = 0
            self.ph2_paired_calls = 0

        def forward_pair(self, pair_batch, compute_attn=False):
            in_phase2 = self.backbone.weight.requires_grad
            total_losses = {}
            for pair in pair_batch:
                is_mono = not bool(pair["has_both_views"])
                if in_phase2:
                    if is_mono:
                        self.ph2_mono_calls += 1
                    else:
                        self.ph2_paired_calls += 1
                else:
                    if is_mono:
                        self.ph1_mono_calls += 1
                    else:
                        self.ph1_paired_calls += 1

                feat_map_cc = self.backbone(pair["cc_img"])
                pooled_cc = torch.nn.functional.adaptive_avg_pool2d(feat_map_cc, (7, 7)).repeat(4, 1, 1, 1)
                boxes_cc = torch.tensor(
                    [[10.0, 10.0, 40.0, 40.0], [20.0, 20.0, 60.0, 60.0], [5.0, 5.0, 30.0, 30.0], [50.0, 50.0, 90.0, 90.0]],
                    dtype=torch.float32,
                )
                props_cc = [{"gt_classes": torch.tensor([0, 1, 1, 1]), "gt_deltas": torch.zeros(4, 4)}]

                if not is_mono:
                    feat_map_mlo = self.backbone(pair["mlo_img"])
                    pooled_mlo = torch.nn.functional.adaptive_avg_pool2d(feat_map_mlo, (7, 7)).repeat(4, 1, 1, 1)
                    boxes_mlo = boxes_cc.clone()
                    props_mlo = [{"gt_classes": torch.tensor([0, 1, 1, 1]), "gt_deltas": torch.zeros(4, 4)}]
                    sup_mlo = True
                else:
                    pooled_mlo = None
                    boxes_mlo = None
                    props_mlo = None
                    sup_mlo = False

                out = self.roi_heads.forward_pair_standalone(
                    pooled_cc=pooled_cc,
                    boxes_cc=boxes_cc,
                    size_cc=(128, 128),
                    proposals_cc=props_cc,
                    supervise_cc=True,
                    pooled_mlo=pooled_mlo,
                    boxes_mlo=boxes_mlo,
                    size_mlo=(128, 128) if not is_mono else None,
                    proposals_mlo=props_mlo,
                    supervise_mlo=sup_mlo,
                )
                for k, v in out["losses"].items():
                    total_losses[k] = total_losses.get(k, 0.0) + v / len(pair_batch)
            return total_losses

    class MixedPairDataset(torch.utils.data.Dataset):
        def __init__(self):
            torch.manual_seed(11)
            self.pairs = [
                {"pair_id": "pair_1", "has_both_views": True, "cc_img": torch.randn(1, 3, 16, 16), "mlo_img": torch.randn(1, 3, 16, 16)},
                {"pair_id": "mono_1", "has_both_views": False, "cc_img": torch.randn(1, 3, 16, 16), "mlo_img": None},
                {"pair_id": "pair_2", "has_both_views": True, "cc_img": torch.randn(1, 3, 16, 16), "mlo_img": torch.randn(1, 3, 16, 16)},
                {"pair_id": "mono_2", "has_both_views": False, "cc_img": torch.randn(1, 3, 16, 16), "mlo_img": None},
            ]

        def __len__(self):
            return len(self.pairs)

        def __getitem__(self, idx):
            return self.pairs[idx]

    ds = MixedPairDataset()
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0, collate_fn=lambda b: b)

    det = RealisticMixedDetector(heads)
    gamma_before = det.roi_heads.crossview.gamma_cc.detach().clone()
    bb_before = det.backbone.weight.detach().clone()

    cfg = {
        "training": {
            "phase1_epochs": 1.0,
            "phase1_lr": 1e-3,
            "phase1_weight_decay": 1e-3,
            "phase2_epochs": 1.0,
            "phase2_lr_backbone": 1e-3,
            "phase2_lr_head": 1e-3,
            "phase2_weight_decay": 1e-3,
            "grad_accum_steps": 2,
            "amp": False,
            "eval_every_epochs": 1.0,
            "run_epoch0_baseline_check": False,
        },
        "evaluation": {"iou_froc": 0.2, "iou_ap50": 0.5, "iou_ap25": 0.25},
    }
    trainer = TransRegTrainer(det, cfg_dict=cfg, run_dir=tmp_path / "run_mixed")
    trainer.fit(loader)

    # Phase 1 skipped mono-views cleanly (no crash!) and warmed Crossview on paired samples
    assert det.ph1_mono_calls == 0
    assert det.ph1_paired_calls == 2
    assert not torch.allclose(det.roi_heads.crossview.gamma_cc, gamma_before)

    # Phase 2 trained 100% of records: BOTH paired (2) AND all mono-view records (2)!
    assert det.ph2_paired_calls == 2
    assert det.ph2_mono_calls == 2
    assert not torch.allclose(det.backbone.weight, bb_before)


def test_v2_phase2_reloads_best_phase1_not_epoch0_random_crossview(tmp_path: Path):
    """If Epoch 0.0 (phase=0) slightly outscores Phase 1, Phase 2 MUST start from best Phase-1 warmed Crossview, not Epoch 0.0."""
    class TrackedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Linear(2, 2)
            self.roi_heads = torch.nn.Module()
            self.roi_heads.crossview = torch.nn.Linear(2, 2)
            with torch.no_grad():
                self.roi_heads.crossview.weight.fill_(0.1234)  # pre-warmup random marker
            self.phase2_start_cv_weight = None

        def forward_pair(self, pair_batch, compute_attn=False):
            if self.backbone.weight.requires_grad and self.phase2_start_cv_weight is None:
                self.phase2_start_cv_weight = self.roi_heads.crossview.weight.detach().clone()
            return {"loss_cls": (self.roi_heads.crossview.weight - 1.0).pow(2).sum() + (self.backbone.weight * 0.0).sum()}

    m = TrackedModel()
    run_d = tmp_path / "run_p1_guard"
    cfg = {
        "training": {
            "phase1_epochs": 1.0,
            "phase1_lr": 5e-2,
            "phase2_epochs": 1.0,
            "phase2_lr_backbone": 1e-4,
            "phase2_lr_head": 1e-4,
            "grad_accum_steps": 1,
            "amp": False,
            "eval_every_epochs": 0.5,
            "run_epoch0_baseline_check": True,
        },
        "evaluation": {"iou_froc": 0.2, "iou_ap50": 0.5, "iou_ap25": 0.25},
    }
    trainer = TransRegTrainer(m, cfg_dict=cfg, run_dir=run_d)

    # Mock _evaluate_val: Epoch 0.0 scores 0.5900; Phase 1 ep 0.5 scores 0.5880 (best of Phase 1), ep 1.0 scores 0.5850; Phase 2 scores 0.5950
    scripted_scores = [0.5900, 0.5880, 0.5850, 0.5920, 0.5950]
    call_idx = {"i": 0}
    ep05_cv_snapshot = {}

    def _fake_eval(epoch_tag: float, phase: int):
        sc = scripted_scores[min(call_idx["i"], len(scripted_scores) - 1)]
        call_idx["i"] += 1
        if phase == 1 and abs(epoch_tag - 0.5) < 1e-6:
            ep05_cv_snapshot["w"] = trainer.model.roi_heads.crossview.weight.detach().clone()
        trainer.val_history.append({"phase": phase, "half_epoch": round(epoch_tag, 2), "froc_mean": sc})
        if phase == 1 and sc > trainer.best_p1_froc:
            trainer.best_p1_froc = sc
            trainer.best_p1_epoch = epoch_tag
            trainer._atomic_save_ckpt(
                trainer.run_dir / "model_best_phase1.pth",
                {"model": trainer.model.state_dict(), "best_p1_froc": sc, "epoch": epoch_tag, "phase": 1},
            )
        if sc > trainer.best_val_froc:
            trainer.best_val_froc = sc
            trainer.best_epoch = epoch_tag
            trainer._atomic_save_ckpt(
                trainer.run_dir / "model_best.pth",
                {"model": trainer.model.state_dict(), "best_val_froc": sc, "epoch": epoch_tag, "phase": phase},
            )
        return {"clinical": {"froc_mean": sc}}

    trainer._evaluate_val = _fake_eval  # type: ignore[method-assign]
    loader = [[{"pair_id": "p1", "has_both_views": True}], [{"pair_id": "p2", "has_both_views": True}]]
    res = trainer.fit(loader)

    # Phase 2 MUST start from Phase-1 ep 0.5 warmed weights (NOT Epoch 0.0's 0.1234!)
    assert m.phase2_start_cv_weight is not None
    assert not torch.allclose(m.phase2_start_cv_weight, torch.full_like(m.phase2_start_cv_weight, 0.1234))
    assert torch.allclose(m.phase2_start_cv_weight, ep05_cv_snapshot["w"])
    assert res["best_val_froc"] == 0.595


def test_batched_pair_forward_runs_single_backbone_call_for_multiple_pairs(monkeypatch):
    """Verify forward_pair batches all views in a micro-batch into 1 backbone call + preserves companion RPN eval."""
    import src.modeling.transreg_rcnn as rcnn_mod

    class FakeImageList:
        def __init__(self, tensor, image_sizes):
            self.tensor = tensor
            self.image_sizes = list(image_sizes)

        @classmethod
        def from_tensors(cls, tensors, size_divisibility=0):
            max_h = max(int(t.shape[-2]) for t in tensors)
            max_w = max(int(t.shape[-1]) for t in tensors)
            if size_divisibility > 1:
                stride = int(size_divisibility)
                max_h = ((max_h + stride - 1) // stride) * stride
                max_w = ((max_w + stride - 1) // stride) * stride
            batch = tensors[0].new_zeros((len(tensors), int(tensors[0].shape[0]), max_h, max_w))
            sizes = []
            for i, t in enumerate(tensors):
                h, w = int(t.shape[-2]), int(t.shape[-1])
                batch[i, :, :h, :w] = t
                sizes.append((h, w))
            return cls(batch, sizes)

    class FakeBoxes:
        def __init__(self, t):
            self.tensor = t

    class FakeInstances:
        def __init__(self, image_size):
            self.image_size = image_size
            self.gt_boxes = None
            self.gt_classes = None

    monkeypatch.setattr(rcnn_mod, "ImageList", FakeImageList)
    monkeypatch.setattr(rcnn_mod, "Boxes", FakeBoxes)
    monkeypatch.setattr(rcnn_mod, "Instances", FakeInstances)

    class CountingBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1)
            self.calls = 0
            self.last_batch_size = 0

        def forward(self, x):
            self.calls += 1
            self.last_batch_size = int(x.shape[0])
            return {"p2": self.conv(x)}

    class StrictRPN(torch.nn.Module):
        def forward(self, images, features, gt_instances=None):
            assert not self.training or gt_instances is not None, "RPN requires gt_instances in training!"
            assert int(images.tensor.shape[0]) == 1 and int(features["p2"].shape[0]) == 1
            return ["prop"], ({"loss_rpn_cls": features["p2"].pow(2).mean()} if self.training else {})

    class CapturingROIHeads(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))
            self.calls = 0
            self.seen_sizes = []

        def forward_pair_train_d2(
            self, features_cc, proposals_cc, targets_cc, supervise_cc, size_cc,
            features_mlo, proposals_mlo, targets_mlo, supervise_mlo, size_mlo,
        ):
            self.calls += 1
            self.seen_sizes.append((size_cc, size_mlo))
            assert features_cc["p2"].shape[0] == 1 and features_cc["p2"].requires_grad
            loss = features_cc["p2"].pow(2).mean() * self.w.pow(2).sum()
            if features_mlo is not None:
                assert features_mlo["p2"].shape[0] == 1 and features_mlo["p2"].requires_grad
                loss = loss + 0.5 * features_mlo["p2"].pow(2).mean()
            return {"loss_cls": loss}

    bb = CountingBackbone()
    rpn = StrictRPN()
    roi = CapturingROIHeads()
    rcnn = MultiviewGeneralizedRCNN(backbone=bb, proposal_generator=rpn, roi_heads=roi, size_divisibility=4)
    rcnn.train()

    pair_batch = [
        {
            "pair_id": "p1",
            "cc": {"image": torch.randn(3, 16, 12), "boxes_xyxy": torch.tensor([[1.0, 2.0, 8.0, 9.0]]), "labels": torch.tensor([0]), "supervise": True},
            "mlo": {"image": torch.randn(3, 14, 10), "supervise": False},
        },
        {
            "pair_id": "p2",
            "cc": {"image": torch.randn(3, 20, 14), "boxes_xyxy": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64), "supervise": True},
            "mlo": None,
        },
    ]

    losses = rcnn.forward_pair(pair_batch)
    assert bb.calls == 1, "All 3 views across 2 pairs must run in 1 batched backbone forward!"
    assert bb.last_batch_size == 3
    assert roi.calls == 2
    assert roi.seen_sizes == [((16, 12), (14, 10)), ((20, 14), None)]
    assert rpn.training is True

    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert bb.conv.weight.grad is not None
