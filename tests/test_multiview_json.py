"""Tests for ipsilateral (CC, MLO) JSON pairing, companion recovery, and patient-split integrity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data.build_multiview_json import build_all_multiview_splits


def _write_dummy_u16_png(path: Path, width: int = 128, height: int = 160) -> None:
    arr = np.full((height, width), 2048, dtype=np.uint16)
    Image.fromarray(arr, mode="I;16").save(path)


def test_multiview_pairing_recovery_and_zero_leakage(tmp_path: Path):
    ann_dir = tmp_path / "08a_ann"
    nb03_dir = tmp_path / "nb03_images"
    out_dir = tmp_path / "mv_out"
    ann_dir.mkdir()
    nb03_dir.mkdir()

    # Synthetic NB03 companion PNG for PAT_002 ACC_002 (missing MLO in 08a val)
    comp_fname = "PAT_002_ACC_002_L_MLO_comp999.png"
    _write_dummy_u16_png(nb03_dir / comp_fname, width=140, height=180)

    train_coco = {
        "categories": [{"id": 1, "name": "Mass"}],
        "images": [
            {"id": 1, "file_name": "PAT_001_ACC_001_L_CC_a.png", "width": 128, "height": 160, "empi_anon": "PAT_001", "acc_anon": "ACC_001", "side": "L", "view": "CC", "exam_source": "screening", "is_positive": True},
            {"id": 2, "file_name": "PAT_001_ACC_001_L_MLO_b.png", "width": 128, "height": 160, "empi_anon": "PAT_001", "acc_anon": "ACC_001", "side": "L", "view": "MLO", "exam_source": "screening", "is_positive": True},
            # Duplicate CC view on same exam/side
            {"id": 3, "file_name": "PAT_001_ACC_001_L_CC_spot.png", "width": 120, "height": 150, "empi_anon": "PAT_001", "acc_anon": "ACC_001", "side": "L", "view": "CC", "is_spot_mag": True, "exam_source": "diagnostic", "is_positive": True},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 30, 40, 40], "area": 1600, "iscrowd": 0, "is_cancer": True},
            {"id": 11, "image_id": 2, "category_id": 1, "bbox": [25, 35, 35, 35], "area": 1225, "iscrowd": 0, "is_cancer": True},
            {"id": 12, "image_id": 3, "category_id": 1, "bbox": [15, 25, 30, 30], "area": 900, "iscrowd": 0, "is_cancer": False},
        ],
    }

    val_coco = {
        "categories": [{"id": 1, "name": "Mass"}],
        "images": [
            # PAT_002 has only CC in 08a, MLO exists in NB03
            {"id": 101, "file_name": "PAT_002_ACC_002_L_CC_v1.png", "width": 140, "height": 180, "empi_anon": "PAT_002", "acc_anon": "ACC_002", "side": "L", "view": "CC", "exam_source": "screening", "is_positive": True},
            # PAT_003 has genuinely mono-view MLO (no CC anywhere)
            {"id": 102, "file_name": "PAT_003_ACC_003_R_MLO_v1.png", "width": 128, "height": 160, "empi_anon": "PAT_003", "acc_anon": "ACC_003", "side": "R", "view": "MLO", "exam_source": "screening", "is_positive": False},
        ],
        "annotations": [
            {"id": 110, "image_id": 101, "category_id": 1, "bbox": [30, 40, 30, 30], "area": 900, "iscrowd": 0, "is_cancer": True},
        ],
    }

    test_coco = {
        "categories": [{"id": 1, "name": "Mass"}],
        "images": [
            {"id": 201, "file_name": "PAT_004_ACC_004_R_CC_t1.png", "width": 128, "height": 160, "empi_anon": "PAT_004", "acc_anon": "ACC_004", "side": "R", "view": "CC", "exam_source": "screening", "is_positive": True},
            {"id": 202, "file_name": "PAT_004_ACC_004_R_MLO_t2.png", "width": 128, "height": 160, "empi_anon": "PAT_004", "acc_anon": "ACC_004", "side": "R", "view": "MLO", "exam_source": "screening", "is_positive": False},
        ],
        "annotations": [
            {"id": 210, "image_id": 201, "category_id": 1, "bbox": [40, 45, 25, 25], "area": 625, "iscrowd": 0, "is_cancer": False},
        ],
    }

    (ann_dir / "tr.json").write_text(json.dumps(train_coco), encoding="utf-8")
    (ann_dir / "va.json").write_text(json.dumps(val_coco), encoding="utf-8")
    (ann_dir / "te.json").write_text(json.dumps(test_coco), encoding="utf-8")

    manifest = build_all_multiview_splits(
        split_jsons={"train": ann_dir / "tr.json", "val": ann_dir / "va.json", "test": ann_dir / "te.json"},
        output_dir=out_dir,
        companion_dirs=[nb03_dir],
    )

    # Train: 1 primary pair (id 1 & 2 supervised) + 1 dup context pair (id 3 supervised, id 2 supervise=False)
    assert manifest["splits"]["train"]["n_original_images"] == 3
    assert manifest["splits"]["train"]["n_pairs_total"] == 2
    assert manifest["splits"]["val"]["n_original_images"] == 2
    assert manifest["splits"]["val"]["n_recovered_companion"] == 1
    assert manifest["splits"]["val"]["n_mono_view_fallback"] == 1
    assert manifest["splits"]["test"]["n_both_supervised"] == 1

    val_data = json.loads((out_dir / "multiview_pairs_val.json").read_text(encoding="utf-8"))
    rec_pair = [p for p in val_data["pairs"] if p["pairing_type"] == "recovered_companion"][0]
    assert rec_pair["has_both_views"] is True
    assert rec_pair["cc"]["supervise"] is True
    assert rec_pair["mlo"]["supervise"] is False
    assert rec_pair["mlo"]["is_companion_recovered"] is True
    assert rec_pair["mlo"]["annotations"] == []
    assert rec_pair["mlo"]["width"] == 140 and rec_pair["mlo"]["height"] == 180

    mono_pair = [p for p in val_data["pairs"] if p["pairing_type"] == "mono_view_fallback"][0]
    assert mono_pair["has_both_views"] is False
    assert mono_pair["cc"] is None
    assert mono_pair["mlo"]["supervise"] is True


def test_patient_leakage_raises_assertion(tmp_path: Path):
    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()
    img = {"id": 1, "file_name": "PAT_X_ACC_1_L_CC_a.png", "width": 100, "height": 100, "empi_anon": "PAT_X", "acc_anon": "ACC_1", "side": "L", "view": "CC"}
    (ann_dir / "tr.json").write_text(json.dumps({"categories": [{"id": 1, "name": "Mass"}], "images": [img], "annotations": []}), encoding="utf-8")
    (ann_dir / "va.json").write_text(json.dumps({"categories": [{"id": 1, "name": "Mass"}], "images": [{**img, "id": 2}], "annotations": []}), encoding="utf-8")

    with pytest.raises(AssertionError, match="Patient leakage"):
        build_all_multiview_splits({"train": ann_dir / "tr.json", "val": ann_dir / "va.json"}, tmp_path / "out")


def test_nb03_preprocess_journal_parquet_recovery(tmp_path: Path):
    import pandas as pd

    ann_dir = tmp_path / "ann"
    out_dir = tmp_path / "out"
    ann_dir.mkdir()
    tr_json = {
        "categories": [{"id": 1, "name": "Mass"}],
        "images": [
            {"id": 1, "file_name": "PAT_J1_ACC_J1_L_CC_a.png", "width": 200, "height": 300, "empi_anon": "PAT_J1", "acc_anon": "ACC_J1", "side": "L", "view": "CC", "exam_source": "screening", "is_positive": True},
        ],
        "annotations": [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 30, 40, 40], "area": 1600, "iscrowd": 0}],
    }
    (ann_dir / "tr.json").write_text(json.dumps(tr_json), encoding="utf-8")

    # Simulate NB 03 EMBED_preprocess_journal.parquet with ok + invalid rows (non-16bit / failed status)
    pq_path = tmp_path / "EMBED_preprocess_journal.parquet"
    pd.DataFrame([
        {
            "png_name": "PAT_J1_ACC_J1_L_MLO_ok16.png",
            "png_full_path": "/nb03/images_16bit/PAT_J1_ACC_J1_L_MLO_ok16.png",
            "crop_w": 220,
            "crop_h": 340,
            "bit_depth": 16,
            "status": "ok",
        },
        {
            "png_name": "PAT_J1_ACC_J1_L_MLO_badstatus.png",
            "png_full_path": "/nb03/images_16bit/PAT_J1_ACC_J1_L_MLO_badstatus.png",
            "crop_w": 220,
            "crop_h": 340,
            "bit_depth": 16,
            "status": "error",
        },
        {
            "png_name": "PAT_J1_ACC_J1_L_MLO_8bit.png",
            "png_full_path": "/nb03/images_8bit/PAT_J1_ACC_J1_L_MLO_8bit.png",
            "crop_w": 220,
            "crop_h": 340,
            "bit_depth": 8,
            "status": "ok",
        },
    ]).to_parquet(pq_path, index=False)

    manifest = build_all_multiview_splits(
        split_jsons={"train": ann_dir / "tr.json"},
        output_dir=out_dir,
        companion_index_paths=[pq_path],
    )
    assert manifest["splits"]["train"]["n_recovered_companion"] == 1
    tr_pairs = json.loads((out_dir / "multiview_pairs_train.json").read_text(encoding="utf-8"))["pairs"]
    assert tr_pairs[0]["mlo"]["file_name"] == "PAT_J1_ACC_J1_L_MLO_ok16.png"
    assert tr_pairs[0]["mlo"]["width"] == 220 and tr_pairs[0]["mlo"]["height"] == 340
    assert tr_pairs[0]["mlo"]["supervise"] is False
