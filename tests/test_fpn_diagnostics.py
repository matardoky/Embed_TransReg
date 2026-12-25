"""Tests unitaires CPU pour l'audit multi-échelle FPN `P2..P6` (`Val` uniquement)."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

from src.evaluation.fpn_diagnostics import (
    assign_boxes_to_fpn_levels,
    compute_effective_rank,
    compute_level_activation_stats,
    compute_level_snr,
    measure_fpn_gradient_norms,
    plot_fpn_audit_300dpi,
    run_val_fpn_audit,
)


def test_assign_boxes_to_fpn_levels_and_firewall():
    boxes = np.array(
        [
            [0, 0, 32, 32],      # très petite -> P2
            [0, 0, 112, 112],    # petite -> P3
            [0, 0, 224, 224],    # canonique -> P4
            [0, 0, 512, 512],    # grande -> P5 (clampé)
        ],
        dtype=np.float32,
    )
    lvls = assign_boxes_to_fpn_levels(boxes, min_level=2, max_level=5, canonical_box_size=224, canonical_level=4)
    assert lvls.tolist() == [2, 3, 4, 5]

    lvls_rpn = assign_boxes_to_fpn_levels(np.array([[0, 0, 900, 900]], dtype=np.float32), min_level=2, max_level=6)
    assert lvls_rpn.tolist() == [6]

    # Simule Detectron2 (qui retourne des offsets 0..max-min à partir de min_level)
    import sys
    fake_poolers = SimpleNamespace(assign_boxes_to_levels=lambda box_lists, min_level, max_level, canonical_box_size, canonical_level: torch.tensor([0, 1, 2, 3], dtype=torch.int64))
    fake_structs = SimpleNamespace(Boxes=lambda t: t)
    old_d2 = {k: sys.modules.get(k) for k in ("detectron2", "detectron2.modeling", "detectron2.modeling.poolers", "detectron2.structures")}
    sys.modules["detectron2"] = SimpleNamespace()
    sys.modules["detectron2.modeling"] = SimpleNamespace(poolers=fake_poolers)
    sys.modules["detectron2.modeling.poolers"] = fake_poolers
    sys.modules["detectron2.structures"] = fake_structs
    try:
        assert assign_boxes_to_fpn_levels(boxes, min_level=2, max_level=5).tolist() == [2, 3, 4, 5]
    finally:
        for k, v in old_d2.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    src = inspect.getsource(run_val_fpn_audit)
    assert "test_exams_json" not in src and "test_loader" not in src


def test_masked_activation_stats_erank_and_snr():
    # Air mis à une valeur aberrante (+999) : doit être strictement ignoré grâce au masque parenchyme
    feat = torch.zeros(1, 8, 16, 16, dtype=torch.float32)
    feat[:, :, :, :8] = 999.0  # air à gauche
    feat[:, :, :, 8:] = 2.0    # parenchyme à droite
    feat[:, :, 4:8, 10:14] = 6.0  # boîte GT plus active

    mask = np.zeros((16, 16), dtype=np.float32)
    mask[:, 8:] = 1.0
    st = compute_level_activation_stats(feat, mask, max_tokens=64)
    assert st["p5"] < 10.0 and st["p95"] < 10.0 and st["mean_l2"] < 25.0

    snr = compute_level_snr(feat, mask, np.array([[10, 4, 14, 8]], dtype=np.float32), resized_hw=(16, 16))
    assert snr is not None and snr > 2.5

    # erank : rang-1 ≈ 1.0 vs matrice orthogonale ≈ 8.0
    rng = np.random.default_rng(0)
    u = rng.normal(size=(32, 1))
    v = rng.normal(size=(1, 8))
    assert abs(compute_effective_rank(u @ v) - 1.0) < 0.05
    q, _ = np.linalg.qr(rng.normal(size=(32, 8)))
    assert compute_effective_rank(q) > 7.5


def test_fpn_gradient_norms_and_plot(tmp_path: Path):
    class _MiniBB(nn.Module):
        def __init__(self):
            super().__init__()
            self.lat2 = nn.Conv2d(1, 4, 1)
            self.ref2 = nn.Conv2d(4, 4, 1)
            self.td_gate2 = nn.Parameter(torch.tensor(0.5))

        def forward(self, x):
            p2 = self.ref2(self.lat2(x)) * self.td_gate2
            p3 = p2 * 0.5
            p4 = p2 * 0.25
            p5 = p2 * 0.125
            p6 = p2 * 0.0625
            return {"p2": p2, "p3": p3, "p4": p4, "p5": p5, "p6": p6}

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.base_detector = SimpleNamespace(backbone=_MiniBB())
            self._p = nn.Parameter(torch.zeros(1))

        @property
        def device(self):
            return self._p.device

        def forward_pair(self, va, vb, return_attention=False):
            feats = self.base_detector.backbone(va["image"])
            loss_rpn = sum(feats[k].pow(2).mean() for k in ("p2", "p3", "p4", "p5", "p6"))
            loss_roi = sum((feats[k] * 2.0).pow(2).mean() for k in ("p2", "p3", "p4", "p5"))
            return {"loss_rpn_cls": loss_rpn, "loss_cls": loss_roi}, 1

    model = _MiniModel()
    model.eval()
    loader = [{"view_a": {"image": torch.randn(1, 1, 8, 8)}, "view_b": None}]
    res = measure_fpn_gradient_norms(model, loader, n_pairs=1, amp_enabled=False)
    assert model.training is False and res["n_pairs"] == 1
    assert res["levels"]["p2"]["grad_rpn_l2"] > 0.0
    assert res["levels"]["p2"]["grad_roi_l2"] > 0.0
    assert res["levels"]["p6"]["grad_rpn_l2"] > 0.0
    assert res["levels"]["p6"]["grad_roi_l2"] == 0.0
    assert "lat2" in res["weight_grads"] and "ref2" in res["weight_grads"]

    doc = {
        "checkpoint": "model_best.pth",
        "n_val_pairs": 10,
        "levels_table": [
            {
                "Level": f"P{i}", "p5": -1.0, "p50": 0.0, "p95": 1.0, "mean_l2": 5.0 - 0.5 * i,
                "grad_rpn_l2": 0.1 * i, "grad_roi_l2": 0.2 * (6 - i),
                "n_gt_roi": 10, "n_tp": 7, "n_fp": 2, "n_fn": 3,
                "rpn_recall_020": 0.9, "erank": 40.0, "snr_ab": 1.4, "snr_cd": 1.2,
                "spm_over_dino": 0.2 if i <= 4 else None, "xattn_abs_dlogit": 0.15 if i <= 5 else None,
            }
            for i in (2, 3, 4, 5, 6)
        ],
        "ablation_rows": [
            {"Level": f"P{i}", "dFROC": -0.02 * (7 - i), "dAP50": -0.01 * (7 - i)}
            for i in (2, 3, 4, 5, 6)
        ],
    }
    png_p = tmp_path / "fpn_audit.png"
    out = plot_fpn_audit_300dpi(doc, png_p)
    assert Path(out).is_file() and Path(out).stat().st_size > 10_000
