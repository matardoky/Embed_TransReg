"""Tests unitaires pour la télémétrie v2 (`train_metrics.jsonl`, `AP75`, rappel Stage-1 & courbes Cascade)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")

from src.evaluation.preflight_visual import plot_training_curves_300dpi
from src.multiview_4v.train_sym_roi_xattn import (
    _NoOpEventStorage,
    _append_jsonl,
    _extract_d2_storage_metrics,
    evaluate_predictions_clinical,
)


def test_extract_d2_storage_metrics_noop_and_mock():
    assert _extract_d2_storage_metrics(None) == {}
    assert _extract_d2_storage_metrics(_NoOpEventStorage(0)) == {}

    class _FakeBuf:
        def __init__(self, val):
            self._val = val

        def median(self, window):
            assert window == 20
            return self._val

    fake_storage = SimpleNamespace(
        histories=lambda: {
            "roi_head/num_fg_samples": _FakeBuf(26.5),
            "stage1/roi_head/num_fg_samples": _FakeBuf(25.25),
            "stage2/roi_head/num_fg_samples": _FakeBuf(13.4),
            "stage0/fast_rcnn/fg_cls_accuracy": _FakeBuf(0.18),
            "stage2/fast_rcnn/fg_cls_accuracy": _FakeBuf(0.0),
            "stage2/fast_rcnn/false_negative": _FakeBuf(float("nan")),
            "unrelated/key": _FakeBuf(99.0),
        }
    )
    out = _extract_d2_storage_metrics(fake_storage, window=20)
    assert out == {
        "roi_head/num_fg_samples": 26.5,
        "stage1/roi_head/num_fg_samples": 25.25,
        "stage2/roi_head/num_fg_samples": 13.4,
        "stage0/fast_rcnn/fg_cls_accuracy": 0.18,
        "stage2/fast_rcnn/fg_cls_accuracy": 0.0,
    }


def test_append_jsonl_roundtrip(tmp_path: Path):
    p = tmp_path / "rapports" / "train_metrics.jsonl"
    _append_jsonl(p, {"step": 1, "loss": 2.5})
    _append_jsonl(p, {"step": 5, "loss": 1.2, "box_reg_share": 0.62})

    lines = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0] == {"step": 1, "loss": 2.5}
    assert lines[1]["box_reg_share"] == 0.62


def test_evaluate_predictions_clinical_exposes_ap75_and_stage1_recall():
    # 3 images avec 1 GT chacune [0, 0, 100, 100] (aire 10000)
    # img 1 : prédiction exacte (IoU = 1.00 >= 0.75)
    # img 2 : prédiction 80x80 (IoU = 0.64 dans [0.50, 0.75[)
    # img 3 : prédiction décalée (IoU ~ 0.33 dans [0.20, 0.50[)
    tgts = [
        {"image_id": 1, "boxes": np.array([[0, 0, 100, 100]], dtype=np.float32), "is_cancers": [True], "tissueden": 2, "canonical_view": "CC", "pair_mode": "dual_supervised", "subtypes": ["Mass"]},
        {"image_id": 2, "boxes": np.array([[0, 0, 100, 100]], dtype=np.float32), "is_cancers": [False], "tissueden": 3, "canonical_view": "MLO", "pair_mode": "dual_supervised", "subtypes": ["Asymmetry"]},
        {"image_id": 3, "boxes": np.array([[0, 0, 100, 100]], dtype=np.float32), "is_cancers": [False], "tissueden": 3, "canonical_view": "CC", "pair_mode": "dual_supervised", "subtypes": ["ArchDistortion"]},
    ]
    preds_by_id = {
        1: {"boxes": np.array([[0, 0, 100, 100]], dtype=np.float32), "scores": np.array([0.9], dtype=np.float32)},
        2: {"boxes": np.array([[0, 0, 80, 80]], dtype=np.float32), "scores": np.array([0.8], dtype=np.float32)},
        3: {"boxes": np.array([[50, 0, 150, 100]], dtype=np.float32), "scores": np.array([0.7], dtype=np.float32)},
    }
    res = evaluate_predictions_clinical(tgts, preds_by_id)
    cl = res["clinical"]
    assert "ap75" in cl
    assert abs(cl["stage1_recall_iou020"] - 1.0) < 1e-4
    assert abs(cl["stage1_recall_iou050"] - (2.0 / 3.0)) < 1e-3
    assert abs(cl["stage1_recall_iou075"] - (1.0 / 3.0)) < 1e-3
    assert cl["ap50"] > cl["ap75"] > 0.0


def test_plot_training_curves_300dpi_with_and_without_jsonl(tmp_path: Path):
    rep = tmp_path / "rapports"
    rep.mkdir(parents=True)
    hist = [
        {
            "epoch": 0.5, "froc_mean": 0.21, "ap50": 0.03, "ap25": 0.08, "ap75": 0.005,
            "select_score": 0.15, "cancer_sens_1.0fp": 0.11, "cancer_froc_mean": 0.12,
            "gates": {"w_norm_s2": 0.01, "w_norm_s3": 0.01, "lambda_d_s2": 4.6, "lambda_d_s3": 4.6, "lambda_r_s2": 2.4, "lambda_r_s3": 2.4},
        },
        {
            "epoch": 1.0, "froc_mean": 0.35, "ap50": 0.09, "ap25": 0.18, "ap75": 0.012,
            "select_score": 0.26, "cancer_sens_1.0fp": 0.22, "cancer_froc_mean": 0.25,
            "gates": {"w_norm_s2": 0.02, "w_norm_s3": 0.015, "lambda_d_s2": 4.4, "lambda_d_s3": 4.6, "lambda_r_s2": 2.3, "lambda_r_s3": 2.4},
        },
    ]
    (rep / "sym_roi_xattn_val_history.json").write_text(json.dumps(hist), encoding="utf-8")

    # Cas 1 : sans train_metrics.jsonl (rétrocompatibilité)
    r1 = plot_training_curves_300dpi(tmp_path, show_table=False)
    assert Path(r1["saved_fig"]).is_file()
    assert r1["saved_diag_fig"] == ""
    assert r1["n_diag_steps"] == 0

    # Cas 2 : avec train_metrics.jsonl incluant un doublon de reprise crash-safe (step 5 puis retour step 5)
    jm = rep / "train_metrics.jsonl"
    for step_i, ep, bn, gn in ((1, 0.2, 0.55, 2.1), (5, 0.6, 0.61, 1.4), (5, 0.6, 0.60, 1.8), (10, 1.0, 0.63, 0.9)):
        _append_jsonl(
            jm,
            {
                "step": step_i,
                "epoch": ep,
                "loss_terms": {
                    "loss_box_reg_stage0": 0.12, "loss_cls_stage0": 0.11,
                    "loss_box_reg_stage1": 0.20, "loss_cls_stage1": 0.10,
                    "loss_box_reg_stage2": 0.14, "loss_cls_stage2": 0.07,
                },
                "box_reg_share": bn,
                "grad_norm": gn,
                "grad_norm_max": gn * 1.2,
                "d2": {
                    "roi_head/num_fg_samples": 24.0,
                    "stage1/roi_head/num_fg_samples": 20.0,
                    "stage2/roi_head/num_fg_samples": 10.0,
                    "stage0/fast_rcnn/fg_cls_accuracy": 0.15,
                    "stage1/fast_rcnn/fg_cls_accuracy": 0.03,
                    "stage2/fast_rcnn/fg_cls_accuracy": 0.0,
                },
                "gates": {
                    "lambda_d_heads_s2": [8.0, 5.0, 3.5, 2.0],
                    "null_bias_s2": 2.08,
                    "null_bias_s3": 2.10,
                },
            },
        )
    r2 = plot_training_curves_300dpi(tmp_path, show_table=False)
    assert Path(r2["saved_diag_fig"]).is_file()
    assert r2["n_diag_steps"] == 3


def test_delta_logit_distribution_summary_and_300dpi_plot(tmp_path: Path):
    from src.multiview_4v.val_diagnostics import (
        plot_delta_logit_distribution_300dpi,
        summarize_delta_logit_distribution,
    )

    rng = np.random.default_rng(7)
    # 20 RoIs GT + 40 RoIs BG (10x100 espace 100x100)
    gt_box = np.array([[10.0, 10.0, 40.0, 40.0]], dtype=np.float32)
    gt_rois = np.tile(gt_box, (20, 1))
    bg_rois = np.tile(np.array([[60.0, 60.0, 90.0, 90.0]], dtype=np.float32), (40, 1))
    boxes = np.vstack([gt_rois, bg_rois])

    # GT : p_match élevé => delta_logit positif ; BG : p_match bas => delta_logit négatif
    gt_pm = np.linspace(0.1, 0.95, 20, dtype=np.float32)
    gt_ds = (1.2 * (gt_pm - 0.35) + rng.normal(0.0, 0.05, size=20)).astype(np.float32)
    bg_pm = np.linspace(0.05, 0.75, 40, dtype=np.float32)
    bg_ds = (-0.4 + 0.1 * bg_pm + rng.normal(0.0, 0.05, size=40)).astype(np.float32)

    sample = (
        boxes,
        np.concatenate([gt_ds, bg_ds]),
        np.concatenate([gt_pm, bg_pm]),
        np.ones((60,), dtype=bool),
        gt_box,
        (100, 100),
        (100, 100),
    )
    doc = summarize_delta_logit_distribution([sample], match_thr=0.50, return_raw=True)
    assert doc["gt"]["n"] == 20
    assert doc["bg"]["n"] == 40
    assert doc["gt_matched"]["p50"] > 0.2
    assert doc["gt_matched"]["frac_pos"] > 0.9
    assert doc["bg_unmatched"]["p50"] < -0.2
    assert doc["bg_unmatched"]["frac_neg"] > 0.9
    assert doc["gt"]["spearman_pmatch"] > 0.8

    out_png = tmp_path / "delta_logit_distribution_val_300dpi.png"
    saved = plot_delta_logit_distribution_300dpi({"s2": doc["_raw"], "s3": doc["_raw"]}, out_png)
    assert Path(saved).is_file()
    assert Path(saved).stat().st_size > 10_000
