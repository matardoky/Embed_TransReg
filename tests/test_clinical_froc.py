"""Tests for 08d-parity Clinical FROC, companion exclusion, and locked threshold eval."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.evaluation.clinical_froc import (
    collect_supervised_targets,
    compute_ap_and_froc,
    evaluate_at_fixed_threshold,
    evaluate_multiview_predictions,
)


def test_froc_and_companion_supervise_false_exclusion(tmp_path: Path):
    pairs = [
        {
            "pair_id": "p1",
            "has_both_views": True,
            "cc": {
                "image_id": 1,
                "file_name": "c1.png",
                "tissueden_clean": 3,
                "manufacturer": "HOLOGIC, Inc.",
                "canonical_view": "CC",
                "supervise": True,
                "annotations": [{"bbox": [20, 20, 40, 40], "iscrowd": 0, "is_cancer": True, "subtype_orig": "Mass"}],
            },
            "mlo": {
                "image_id": -1,
                "file_name": "comp1.png",
                "tissueden_clean": 3,
                "manufacturer": "HOLOGIC, Inc.",
                "canonical_view": "MLO",
                "supervise": False,
                "annotations": [],
            },
        },
        {
            "pair_id": "p2",
            "has_both_views": False,
            "cc": None,
            "mlo": {
                "image_id": 2,
                "file_name": "m2.png",
                "tissueden_clean": 2,
                "manufacturer": "GE",
                "canonical_view": "MLO",
                "supervise": True,
                "annotations": [],
            },
        },
    ]

    tgts = collect_supervised_targets(pairs)
    assert len(tgts) == 2
    assert [t["image_id"] for t in tgts] == [1, 2]

    preds_by_id = {
        1: {"boxes": np.array([[22.0, 22.0, 58.0, 58.0]], dtype=np.float32), "scores": np.array([0.92], dtype=np.float32), "classes": np.array([0])},
        2: {"boxes": np.array([[10.0, 10.0, 30.0, 30.0]], dtype=np.float32), "scores": np.array([0.30], dtype=np.float32), "classes": np.array([0])},
        # Companion prediction with id=-1 MUST be ignored cleanly
        -1: {"boxes": np.array([[5.0, 5.0, 25.0, 25.0]], dtype=np.float32), "scores": np.array([0.99], dtype=np.float32), "classes": np.array([0])},
    }

    val_thr = tmp_path / "val_thr.json"
    val_thr.write_text(json.dumps({"operating_points": {"screening_0.5fp": {"target_fppi": 0.5, "score_threshold": 0.50}}}), encoding="utf-8")

    res = evaluate_multiview_predictions(pairs, preds_by_id, locked_thresholds_json=val_thr)
    assert res["n_supervised_images"] == 2
    assert res["n_gt_lesions"] == 1
    assert res["clinical"]["froc_mean"] == 1.0
    assert res["clinical"]["ap50"] == 1.0
    assert res["locked_test_eval"][0]["Test_Lesion_Sens"] == 1.0
    assert res["locked_test_eval"][0]["Healthy_Spec_0FP"] == 1.0
    assert res["locked_test_eval"][0]["Realized_Test_FPPI"] == 0.0

    # Direct check of compute_ap_and_froc and evaluate_at_fixed_threshold
    m = compute_ap_and_froc(
        [preds_by_id[1], preds_by_id[2]],
        [{"boxes": [[20, 20, 60, 60]], "is_cancers": [True]}, {"boxes": [], "is_cancers": []}],
    )
    assert m["froc_mean"] == 1.0
    ev = evaluate_at_fixed_threshold(
        [preds_by_id[1], preds_by_id[2]],
        [{"boxes": [[20, 20, 60, 60]], "is_cancers": [True]}, {"boxes": [], "is_cancers": []}],
        score_thresh=0.25,
    )
    assert ev["realized_fppi"] == 0.5
    assert ev["healthy_specificity"] == 0.0
