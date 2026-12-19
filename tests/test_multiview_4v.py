"""Suite de tests unitaires & d'intégration (CPU) pour les Briques 4A et 4B (pipeline 4-vues 16-bit).

Exécution dans le dépôt Embed_TransReg :
    pytest -v tests/test_multiview_4v.py
    # ou en autonome sans pytest :
    python tests/test_multiview_4v.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.multiview_4v.bilateral_fpn_adapter import (
    Bilateral08fDetector,
    BilateralFPNAdapter,
    align_contralateral_fpn,
)
from src.multiview_4v.extract_4view_features import (
    SLOTS_4V,
    build_dual_16bit_tensor_from_raw,
    compute_breast_anatomy,
    compute_candidate_geo_features,
    compute_contra_zone_max_logit,
    prepare_dual_16bit_input,
    project_boxes_to_contralateral_grid,
    safe_logit,
)
from src.multiview_4v.train_bilateral_4b import (
    TrainableSubsetEMA,
    collect_supervised_bilateral_records,
    extract_trainable_state_dict,
    load_trainable_state_dict,
)
from src.multiview_4v.train_rescorer_4a import (
    AnatomicalMultiViewRescorer,
    flatten_supervised_samples,
    froc_ranking_loss,
    greedy_match_froc_targets,
    train_and_evaluate_4a,
)


def _make_synthetic_breast_16bit(h: int = 1000, w: int = 700, side: str = "left") -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint16)
    yy, xx = np.ogrid[:h, :w]
    if side == "left":
        mask = ((xx / (0.65 * w)) ** 2 + ((yy - 0.5 * h) / (0.42 * h)) ** 2) <= 1.0
        lesion = ((xx - 0.28 * w) ** 2 + (yy - 0.45 * h) ** 2) <= (0.08 * w) ** 2
    else:
        mask = (((w - 1 - xx) / (0.65 * w)) ** 2 + ((yy - 0.5 * h) / (0.42 * h)) ** 2) <= 1.0
        lesion = (((w - 1 - xx) - 0.28 * w) ** 2 + (yy - 0.45 * h) ** 2) <= (0.08 * w) ** 2
    img[mask] = 32000
    img[lesion] = 60000
    return img


def test_breast_anatomy_chest_wall_and_mirror_projection():
    img_l = _make_synthetic_breast_16bit(1000, 700, side="left")
    img_r = _make_synthetic_breast_16bit(1000, 700, side="right")

    anat_l = compute_breast_anatomy(img_l)
    anat_r = compute_breast_anatomy(img_r)
    assert anat_l["chest_side"] == "left"
    assert anat_r["chest_side"] == "right"
    assert anat_l["nipple_xy"][0] > 0.5 * 700
    assert anat_r["nipple_xy"][0] < 0.5 * 700

    boxes_l = np.array([[140.0, 400.0, 250.0, 510.0]], dtype=np.float32)
    logits_l = np.array([0.8], dtype=np.float32)
    geo_l = compute_candidate_geo_features(boxes_l, logits_l, anat_l, "CC")
    assert geo_l.shape == (1, 8)
    assert np.isfinite(geo_l).all()
    assert 0.0 <= geo_l[0, 2] <= 1.2
    assert geo_l[0, 6] == 0.0

    b_native, b_aligned = project_boxes_to_contralateral_grid(boxes_l, anat_l, anat_r)
    assert b_native.shape == (1, 9, 4)
    assert b_aligned.shape == (1, 9, 4)
    cx_l = 0.5 * (boxes_l[0, 0] + boxes_l[0, 2])
    cx_r = 0.5 * (b_native[0, 0, 0] + b_native[0, 0, 2])
    assert abs(cx_r - (700.0 - cx_l)) < 15.0


def test_dual_16bit_tensor_and_native_mapper_hook(tmp_path: Path):
    img = _make_synthetic_breast_16bit(1200, 800, side="left")
    t6, orig_hw, new_hw = build_dual_16bit_tensor_from_raw(img, min_size_test=1024, max_size_test=1536)
    assert t6.shape == (6, 1536, 1024)
    assert t6.dtype == torch.float32
    assert orig_hw == (1200, 800) and new_hw == (1536, 1024)
    assert torch.allclose(t6[0], t6[1]) and torch.allclose(t6[1], t6[2])

    fake_file = tmp_path / "dummy.png"
    fake_file.write_bytes(b"fake")
    sentinel = torch.full((6, 512, 384), 42.0)
    t_nat, ohw, nhw = prepare_dual_16bit_input(
        img, img_path=fake_file, native_mapper=lambda d: {"image": sentinel}
    )
    assert nhw == (512, 384) and float(t_nat.mean()) == 42.0


def test_contra_zone_max_logit_matching():
    anat_c = {"tissue_bbox": (0.0, 0.0, 700.0, 1000.0)}
    proj_boxes = np.array([[100.0, 200.0, 200.0, 300.0], [500.0, 700.0, 600.0, 800.0]], dtype=np.float32)
    det_boxes_c = np.array([[110.0, 205.0, 210.0, 305.0]], dtype=np.float32)
    det_logits_c = np.array([1.75], dtype=np.float32)
    out = compute_contra_zone_max_logit(proj_boxes, det_boxes_c, det_logits_c, anat_c)
    assert abs(out[0] - 1.75) < 1e-5
    assert math.isclose(float(out[1]), -4.5, rel_tol=1e-5)


def test_rescorer_4a_full_missing_views_and_gradients():
    torch.manual_seed(0)
    model = AnatomicalMultiViewRescorer(roi_dim=64, metric_dim=32, hidden=32)

    k, m = 6, 4
    logit_mono = torch.randn(k)
    geo_t = torch.rand(k, 8)
    geo_t[:, 0] = logit_mono
    emb_t = torch.randn(k, 64)
    contra_grid = torch.randn(k, 9, 64)
    contra_logit = torch.randn(k)
    ipsi_emb = torch.randn(m, 64)
    ipsi_geo = torch.rand(m, 8)
    ipsi_logits = torch.randn(m)

    out = model(
        logit_mono, geo_t, emb_t, contra_grid, contra_logit, True,
        ipsi_emb, ipsi_geo, ipsi_logits, True, logit_jitter_std=0.2,
    )
    assert out["score_final"].shape == (k,)
    assert torch.isfinite(out["logit_final"]).all()

    targets = torch.tensor([1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    cancer_tp = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    loss = froc_ranking_loss(out["logit_final"], targets, cancer_tp_mask=cancer_tp, delta_reg=out["delta_logit"])
    assert torch.isfinite(loss)
    loss.backward()
    assert model.beta.grad is not None

    model.eval()
    out_mono = model(
        logit_mono, geo_t, emb_t, torch.zeros(k, 9, 64), torch.full((k,), -4.5), False,
        torch.zeros(0, 64), torch.zeros(0, 8), torch.zeros(0), False,
    )
    assert torch.isfinite(out_mono["score_final"]).all()
    assert (out_mono["matched_ipsi_idx"] == -1).all()

    out_empty = model(
        torch.zeros(0), torch.zeros(0, 8), torch.zeros(0, 64),
        torch.zeros(0, 9, 64), torch.zeros(0), False,
        torch.zeros(0, 64), torch.zeros(0, 8), torch.zeros(0), False,
    )
    assert out_empty["score_final"].numel() == 0


def test_greedy_match_froc_targets_and_end_to_end_4a_training(tmp_path: Path):
    pb = np.array([[10, 10, 50, 50], [12, 12, 52, 52], [200, 200, 240, 240]], dtype=np.float32)
    ps = np.array([0.8, 0.9, 0.7], dtype=np.float32)
    gt = np.array([[10, 10, 50, 50]], dtype=np.float32)
    tgts, c_tp = greedy_match_froc_targets(pb, ps, gt, [True], iou_thr=0.20)
    assert tgts.tolist() == [0.0, 1.0, 0.0]
    assert c_tp.tolist() == [0.0, 1.0, 0.0]

    rng = np.random.default_rng(123)

    def _fake_cache(split: str, n_exams: int, dim: int = 32):
        exams, img_id = [], 1
        for ei in range(n_exams):
            views = {}
            for slot in SLOTS_4V:
                k = 5
                boxes = np.column_stack([rng.uniform(20, 200, k), rng.uniform(20, 200, k), np.zeros(k), np.zeros(k)]).astype(np.float32)
                boxes[:, 2] = boxes[:, 0] + 60.0
                boxes[:, 3] = boxes[:, 1] + 60.0
                scores = np.sort(rng.uniform(0.05, 0.9, k))[::-1].astype(np.float32).copy()
                logits = safe_logit(scores)
                geo = np.zeros((k, 8), dtype=np.float32)
                geo[:, 0] = logits
                geo[:, 1:3] = rng.uniform(0.2, 0.8, (k, 2))
                geo[:, 4] = 0.05
                sup = slot in ("L_CC", "L_MLO")
                entry = {
                    "image_id": img_id if sup else -1,
                    "file_name": f"{split}_{ei}_{slot}.png",
                    "supervise": sup,
                    "canonical_view": "CC" if "CC" in slot else "MLO",
                    "side": slot[0],
                    "tissueden": 3 if ei % 2 == 0 else 2,
                    "manufacturer": "HOLOGIC, Inc.",
                    "chest_side": "left" if slot[0] == "L" else "right",
                    "boxes": torch.from_numpy(boxes),
                    "scores": torch.from_numpy(scores),
                    "logits": torch.from_numpy(logits),
                    "geo": torch.from_numpy(geo),
                    "emb": torch.from_numpy(rng.normal(0, 1, (k, dim)).astype(np.float16)),
                }
                if sup:
                    img_id += 1
                    gt_b = boxes[:1].copy() if ei % 2 == 0 else np.zeros((0, 4), dtype=np.float32)
                    entry.update({
                        "has_contra": True,
                        "contra_embs_grid": torch.from_numpy(rng.normal(0, 1, (k, 9, dim)).astype(np.float16)),
                        "contra_max_logit": torch.from_numpy(rng.normal(-1.0, 0.5, k).astype(np.float32)),
                        "gt_boxes": torch.from_numpy(gt_b),
                        "gt_cancers": [ei % 4 == 0] if len(gt_b) else [],
                        "gt_subtypes": ["Asymmetry"] if len(gt_b) else [],
                        "gt_massshapes": ["S"] if len(gt_b) else [],
                    })
                views[slot] = entry
            exams.append({"exam_id": f"{split}_{ei}", "empi_anon": f"P{ei}", "acc_anon": f"A{ei}", "views": views})
        return {"exams": exams}

    res = train_and_evaluate_4a(
        train_samples=flatten_supervised_samples(_fake_cache("train", 16)),
        val_samples=flatten_supervised_samples(_fake_cache("val", 8)),
        test_samples=flatten_supervised_samples(_fake_cache("test", 8)),
        out_dir=tmp_path / "out_4a",
        epochs=2,
        batch_views=8,
        device=torch.device("cpu"),
    )
    assert res["test_4a"] is not None
    assert (tmp_path / "out_4a/rapports/rescorer4a_test_summary.json").is_file()
    assert (tmp_path / "out_4a/rapports/rescorer4a_test_locked_val_eval.csv").is_file()


def test_bilateral_affine_tissue_alignment():
    pad_hw_t, pad_hw_c = (640, 480), (640, 512)
    tb_t, tb_c = (0.0, 80.0, 320.0, 560.0), (0.0, 40.0, 384.0, 520.0)
    fc_p4 = torch.zeros((1, 4, 40, 32))
    yy, xx = torch.meshgrid(torch.arange(40).float(), torch.arange(32).float(), indexing="ij")
    fc_p4[0, :] = torch.exp(-((xx - 12.0) ** 2 + (yy - 17.5) ** 2) / 4.0)

    aligned, mask = align_contralateral_fpn(
        feat_t={"p4": torch.zeros((1, 4, 40, 30))},
        feat_c={"p4": fc_p4},
        tissue_bboxes_t=[tb_t],
        padded_hw_t=pad_hw_t,
        tissue_bboxes_c=[tb_c],
        padded_hw_c=pad_hw_c,
        valid_contra=[True],
        levels=("p4",),
    )
    py, px = divmod(int(aligned["p4"][0, 0].argmax().item()), 30)
    assert abs(px - 10) <= 1 and abs(py - 20) <= 1
    assert mask["p4"].max().item() == 1.0


def test_bilateral_fpn_adapter_identity_grads_mixed_batch_and_bf16():
    torch.manual_seed(42)
    adapter = BilateralFPNAdapter(channels=64, match_dim=16, alpha_init=0.15)
    feat_t = {
        "p2": torch.randn(2, 64, 32, 24),
        "p3": torch.randn(2, 64, 16, 12),
        "p4": torch.randn(2, 64, 8, 6),
        "p5": torch.randn(2, 64, 4, 3),
    }
    feat_t["p6"] = F.max_pool2d(feat_t["p5"], kernel_size=1, stride=2, padding=0)
    feat_c = {
        "p3": torch.randn(2, 64, 18, 14),
        "p4": torch.randn(2, 64, 9, 7),
        "p5": torch.randn(2, 64, 5, 4),
    }

    out0 = adapter(
        feat_t, feat_c,
        tissue_bboxes_t=[(0, 0, 96, 128), (0, 0, 96, 128)], padded_hw_t=(128, 96),
        tissue_bboxes_c=[(0, 0, 112, 144), (0, 0, 112, 144)], padded_hw_c=(144, 112),
        valid_contra=[True, False],
    )
    for k in ("p2", "p3", "p4", "p5", "p6"):
        assert (out0[k] - feat_t[k]).abs().max().item() < 1e-6

    sum((out0[k] * torch.randn_like(out0[k])).mean() for k in out0).backward()
    assert adapter.diff_p3.out_proj.weight.grad.norm().item() > 0.0
    assert adapter.diff_p4.out_proj.weight.grad.norm().item() > 0.0
    assert adapter.diff_p5.out_proj.weight.grad.norm().item() > 0.0

    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad()

    out1 = adapter(
        feat_t, feat_c,
        tissue_bboxes_t=[(0, 0, 96, 128), (0, 0, 96, 128)], padded_hw_t=(128, 96),
        tissue_bboxes_c=[(0, 0, 112, 144), (0, 0, 112, 144)], padded_hw_c=(144, 112),
        valid_contra=[True, False],
    )
    assert (out1["p4"][0] - feat_t["p4"][0]).abs().max().item() > 1e-5
    assert (out1["p4"][1] - feat_t["p4"][1]).abs().max().item() < 1e-6
    sum((out1[k] * torch.randn_like(out1[k])).mean() for k in out1).backward()
    assert adapter.diff_p4.q_proj.weight.grad.norm().item() > 0.0
    assert adapter.diff_p4.k_proj.weight.grad.norm().item() > 0.0
    assert adapter.p3_to_p2.weight.grad.norm().item() > 0.0

    adapter_bf16 = adapter.to(dtype=torch.bfloat16)
    ft_bf = {k: v.to(dtype=torch.bfloat16) for k, v in feat_t.items()}
    fc_bf = {k: v.to(dtype=torch.bfloat16) for k, v in feat_c.items()}
    out_bf = adapter_bf16(
        ft_bf, fc_bf,
        tissue_bboxes_t=[(0, 0, 96, 128), (0, 0, 96, 128)], padded_hw_t=(128, 96),
        tissue_bboxes_c=[(0, 0, 112, 144), (0, 0, 112, 144)], padded_hw_c=(144, 112),
        valid_contra=[True, False],
    )
    for k, v in out_bf.items():
        assert v.dtype == torch.bfloat16 and torch.isfinite(v).all()


def test_bilateral_4b_records_ema_and_lightweight_ckpt_roundtrip(tmp_path: Path):
    exams_json = tmp_path / "exams_4view_val.json"
    exams_json.write_text(
        json.dumps(
            {
                "exams": [
                    {
                        "exam_id": "val_000001",
                        "views": {
                            "L_CC": {"image_id": 10, "file_name": "l_cc.png", "supervise": True, "canonical_view": "CC", "tissueden_clean": 3, "manufacturer": "HOLOGIC, Inc.", "annotations": [{"bbox": [10, 20, 30, 40], "iscrowd": 0, "is_cancer": True, "subtype_orig": "Mass"}]},
                            "R_CC": {"image_id": -1, "file_name": "r_cc.png", "supervise": False, "canonical_view": "CC", "annotations": []},
                            "L_MLO": None,
                            "R_MLO": None,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    recs = collect_supervised_bilateral_records(exams_json)
    assert len(recs) == 1
    assert recs[0]["image_id"] == 10 and recs[0]["contra_file_name"] == "r_cc.png"

    class _DummyBase(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Conv2d(3, 16, 1)
            self.proposal_generator = nn.Conv2d(16, 16, 1)
            self.roi_heads = nn.Linear(16, 4)

    wrapper = Bilateral08fDetector(_DummyBase(), fpn_channels=16, match_dim=8)
    assert all(not p.requires_grad for p in wrapper.base_model.backbone.parameters())

    wrapper.set_heads_trainable(False)
    assert all(not p.requires_grad for p in wrapper.base_model.roi_heads.parameters())
    assert all(p.requires_grad for p in wrapper.bilateral_adapter.parameters())

    wrapper.set_heads_trainable(True)
    assert all(p.requires_grad for p in wrapper.base_model.roi_heads.parameters())

    ema = TrainableSubsetEMA(wrapper, decay=0.5)
    w_before = wrapper.base_model.roi_heads.weight.detach().clone()
    with torch.no_grad():
        wrapper.base_model.roi_heads.weight.add_(2.0)
    w_after = wrapper.base_model.roi_heads.weight.detach().clone()
    ema.update(wrapper)

    ema.apply_to(wrapper)
    assert torch.allclose(wrapper.base_model.roi_heads.weight, w_before + 1.0, atol=1e-5)
    ema.restore(wrapper)
    assert torch.allclose(wrapper.base_model.roi_heads.weight, w_after, atol=1e-5)

    ck = extract_trainable_state_dict(wrapper)
    wrapper2 = Bilateral08fDetector(_DummyBase(), fpn_channels=16, match_dim=8)
    load_trainable_state_dict(wrapper2, ck)
    assert torch.allclose(wrapper2.base_model.roi_heads.weight, w_after)


if __name__ == "__main__":
    import tempfile

    tests = [
        ("test_breast_anatomy_chest_wall_and_mirror_projection", lambda td: test_breast_anatomy_chest_wall_and_mirror_projection()),
        ("test_dual_16bit_tensor_and_native_mapper_hook", test_dual_16bit_tensor_and_native_mapper_hook),
        ("test_contra_zone_max_logit_matching", lambda td: test_contra_zone_max_logit_matching()),
        ("test_rescorer_4a_full_missing_views_and_gradients", lambda td: test_rescorer_4a_full_missing_views_and_gradients()),
        ("test_greedy_match_froc_targets_and_end_to_end_4a_training", test_greedy_match_froc_targets_and_end_to_end_4a_training),
        ("test_bilateral_affine_tissue_alignment", lambda td: test_bilateral_affine_tissue_alignment()),
        ("test_bilateral_fpn_adapter_identity_grads_mixed_batch_and_bf16", lambda td: test_bilateral_fpn_adapter_identity_grads_mixed_batch_and_bf16()),
        ("test_bilateral_4b_records_ema_and_lightweight_ckpt_roundtrip", test_bilateral_4b_records_ema_and_lightweight_ckpt_roundtrip),
    ]
    for name, fn in tests:
        with tempfile.TemporaryDirectory() as td:
            fn(Path(td))
        print(f"PASSED: {name}")
    print(f"\n✅ {len(tests)}/{len(tests)} tests passés avec succès !")
