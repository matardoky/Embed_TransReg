"""Tests for TransReg v2+ missing companion DICOM selection, 16-bit decoding, ZIP archiving, and pairing."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.data.build_4view_manifest import build_split_exams_4view
from src.data.companion_index import index_companion_images
from src.data.decode_missing_companions import (
    decode_companion_batch,
    deterministic_png_name,
    find_missing_companion_slots,
    segment_breast,
    select_companion_dicoms,
)


def _write_coco(path: Path, images: list, annotations: list) -> None:
    path.write_text(
        json.dumps({"categories": [{"id": 1, "name": "Mass"}], "images": images, "annotations": annotations}),
        encoding="utf-8",
    )


def _make_synthetic_u16_breast(h: int = 240, w: int = 180) -> np.ndarray:
    img = np.zeros((h, w), dtype=np.uint16)
    img[30:200, 20:140] = 3200
    img[90:130, 60:95] = 5200
    return img


def test_find_missing_slots_and_strict_claim_selection(tmp_path: Path):
    ann_dir = tmp_path / "ann"
    ann_dir.mkdir()

    # Train:
    #   - P_TR1 (ACC_TR1, L): only CC in 08a -> screening has MLO SPOT and MLO standard -> picks standard MLO
    #   - P_TR2 (ACC_TR2, R): only MLO in 08a -> only in Diagnostic (valid 2D FFDM spot_mag=0) -> picks CC
    #   - P_TR3 (ACC_TR3, L): only CC in 08a -> Diagnostic only has spot_mag=1 or cview -> unmatched (excluded)
    #   - P_TR4 (ACC_TR4, L): only CC in 08a -> MLO candidate matches exact already-in-08a filename -> excluded
    existing_tr4_mlo = deterministic_png_name("P_TR4", "ACC_TR4", "L", "MLO", "/dicom/tr4_mlo_existing.dcm")
    _write_coco(
        ann_dir / "tr.json",
        images=[
            {"id": 1, "file_name": "P_TR1_ACC_TR1_L_CC_a.png", "width": 120, "height": 160, "empi_anon": "P_TR1", "acc_anon": "ACC_TR1", "side": "L", "view": "CC"},
            {"id": 2, "file_name": "P_TR2_ACC_TR2_R_MLO_b.png", "width": 120, "height": 160, "empi_anon": "P_TR2", "acc_anon": "ACC_TR2", "side": "R", "view": "MLO"},
            {"id": 3, "file_name": "P_TR3_ACC_TR3_L_CC_c.png", "width": 120, "height": 160, "empi_anon": "P_TR3", "acc_anon": "ACC_TR3", "side": "L", "view": "CC"},
            {"id": 4, "file_name": "P_TR4_ACC_TR4_L_CC_d.png", "width": 120, "height": 160, "empi_anon": "P_TR4", "acc_anon": "ACC_TR4", "side": "L", "view": "CC"},
            {"id": 5, "file_name": existing_tr4_mlo, "width": 120, "height": 160, "empi_anon": "P_TR4", "acc_anon": "ACC_TR4", "side": "L", "view": "MLO"},
        ],
        annotations=[{"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 20, 30, 30], "area": 900, "iscrowd": 0}],
    )

    # Val:
    #   - P_VA1 (ACC_VA1, L): only CC in 08a; Diagnostic has a candidate for P_VA1 AND Screening does NOT -> MUST NOT use Diagnostic in Val!
    # Test:
    #   - P_TE1 (ACC_TE1, R): only MLO in 08a; Screening has valid CC -> MUST match from Screening!
    _write_coco(
        ann_dir / "va.json",
        images=[
            {"id": 101, "file_name": "P_VA1_ACC_VA1_L_CC_v.png", "width": 120, "height": 160, "empi_anon": "P_VA1", "acc_anon": "ACC_VA1", "side": "L", "view": "CC"},
        ],
        annotations=[],
    )
    _write_coco(
        ann_dir / "te.json",
        images=[
            {"id": 201, "file_name": "P_TE1_ACC_TE1_R_MLO_t.png", "width": 120, "height": 160, "empi_anon": "P_TE1", "acc_anon": "ACC_TE1", "side": "R", "view": "MLO"},
        ],
        annotations=[{"id": 210, "image_id": 201, "category_id": 1, "bbox": [25, 25, 30, 30], "area": 900, "iscrowd": 0}],
    )

    scr_pq = tmp_path / "EMBED_screening_clean.parquet"
    pd.DataFrame([
        # P_TR1 MLO: one non-standard XCCL/RL/MLO-like vs exact MLO -> exact std MLO wins
        {"anon_dicom_path": "/dicom/tr1_mlo_spot.dcm", "empi_anon": "P_TR1", "acc_anon": "ACC_TR1", "ImageLateralityFinal": "L", "ViewPosition": "MLO-SPOT", "FinalImageType": "2D", "spot_mag": 1},
        {"anon_dicom_path": "/dicom/tr1_mlo_std.dcm", "empi_anon": "P_TR1", "acc_anon": "ACC_TR1", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "2D", "spot_mag": 0},
        # P_TE1 CC valid screening
        {"anon_dicom_path": "/dicom/te1_cc_std.dcm", "empi_anon": "P_TE1", "acc_anon": "ACC_TE1", "ImageLateralityFinal": "R", "ViewPosition": "CC", "FinalImageType": "2D", "spot_mag": 0},
    ]).to_parquet(scr_pq, index=False)

    dx_pq = tmp_path / "EMBED_diagnostic.parquet"
    pd.DataFrame([
        # P_TR2 valid 2D non-spot CC in diagnostic
        {"anon_dicom_path": "/dicom/tr2_cc_dx.dcm", "empi_anon": "P_TR2", "acc_anon": "ACC_TR2", "ImageLateralityFinal": "R", "ViewPosition": "CC", "FinalImageType": "2D", "spot_mag": 0},
        # P_TR3 excluded: spot_mag == 1 or cview
        {"anon_dicom_path": "/dicom/tr3_mlo_spot.dcm", "empi_anon": "P_TR3", "acc_anon": "ACC_TR3", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "2D", "spot_mag": 1},
        {"anon_dicom_path": "/dicom/tr3_mlo_cview.dcm", "empi_anon": "P_TR3", "acc_anon": "ACC_TR3", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "cview", "spot_mag": 0},
        # P_VA1 exists in diagnostic ONLY -> MUST NEVER leak into Val!
        {"anon_dicom_path": "/dicom/va1_mlo_dx_leak.dcm", "empi_anon": "P_VA1", "acc_anon": "ACC_VA1", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "2D", "spot_mag": 0},
        # Also test Val patient in train slot attempt would be blocked
        {"anon_dicom_path": "/dicom/tr4_mlo_existing.dcm", "empi_anon": "P_TR4", "acc_anon": "ACC_TR4", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "2D", "spot_mag": 0},
    ]).to_parquet(dx_pq, index=False)

    slot_info = find_missing_companion_slots(
        {"train": ann_dir / "tr.json", "val": ann_dir / "va.json", "test": ann_dir / "te.json"}
    )
    assert len(slot_info["missing_slots_by_split"]["train"]) == 3  # TR1, TR2, TR3 (TR4 already has CC+MLO)
    assert len(slot_info["missing_slots_by_split"]["val"]) == 1
    assert len(slot_info["missing_slots_by_split"]["test"]) == 1

    cands, summary = select_companion_dicoms(
        missing_slots_by_split=slot_info["missing_slots_by_split"],
        screening_parquet=scr_pq,
        diagnostic_parquet=dx_pq,
        excluded_files=slot_info["all_08a_files"],
        val_pats=slot_info["patients_by_split"]["val"],
        test_pats=slot_info["patients_by_split"]["test"],
    )
    chosen_paths = {c["anon_dicom_path"] for c in cands}
    assert chosen_paths == {"/dicom/tr1_mlo_std.dcm", "/dicom/tr2_cc_dx.dcm", "/dicom/te1_cc_std.dcm"}
    assert summary["splits"]["train"]["matched_screening"] == 1
    assert summary["splits"]["train"]["matched_diagnostic"] == 1
    assert summary["splits"]["train"]["unmatched"] == 1
    assert summary["splits"]["val"]["matched_total"] == 0  # Diagnostic blocked for Val!
    assert summary["splits"]["test"]["matched_screening"] == 1


def test_decode_companion_batch_and_end_to_end_v2plus_pairing(tmp_path: Path):
    ann_dir = tmp_path / "ann"
    comp_dir = tmp_path / "companion_images_16bit"
    out_dir = tmp_path / "pairs_v2plus"
    ann_dir.mkdir()

    # Ensure breast segmentation preserves tissue & margin cleanly
    synth = _make_synthetic_u16_breast()
    cropped, (cx1, cy1, cw, ch) = segment_breast(synth, margin=15)
    assert cropped.dtype == np.uint16
    assert 0 < cw <= synth.shape[1] and 0 < ch <= synth.shape[0]

    # Single missing companion slot each for train, val, test
    tr_json = ann_dir / "tr.json"
    va_json = ann_dir / "va.json"
    te_json = ann_dir / "te.json"
    _write_coco(
        tr_json,
        images=[{"id": 1, "file_name": "P_T1_A_1_L_CC_08a.png", "width": 120, "height": 180, "empi_anon": "P_T1", "acc_anon": "A_1", "side": "L", "view": "CC"}],
        annotations=[{"id": 10, "image_id": 1, "category_id": 1, "bbox": [20, 30, 35, 35], "area": 1225, "iscrowd": 0}],
    )
    _write_coco(
        va_json,
        images=[{"id": 2, "file_name": "P_V1_A_2_R_MLO_08a.png", "width": 120, "height": 180, "empi_anon": "P_V1", "acc_anon": "A_2", "side": "R", "view": "MLO"}],
        annotations=[{"id": 20, "image_id": 2, "category_id": 1, "bbox": [25, 35, 30, 30], "area": 900, "iscrowd": 0}],
    )
    _write_coco(
        te_json,
        images=[{"id": 3, "file_name": "P_X1_A_3_L_CC_08a.png", "width": 120, "height": 180, "empi_anon": "P_X1", "acc_anon": "A_3", "side": "L", "view": "CC"}],
        annotations=[{"id": 30, "image_id": 3, "category_id": 1, "bbox": [30, 40, 28, 28], "area": 784, "iscrowd": 0}],
    )

    scr_pq = tmp_path / "EMBED_screening_clean.parquet"
    pd.DataFrame([
        {"anon_dicom_path": "/dcm/tr_mlo.dcm", "empi_anon": "P_T1", "acc_anon": "A_1", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "2D", "spot_mag": 0},
        {"anon_dicom_path": "/dcm/va_cc.dcm", "empi_anon": "P_V1", "acc_anon": "A_2", "ImageLateralityFinal": "R", "ViewPosition": "CC", "FinalImageType": "2D", "spot_mag": 0},
        {"anon_dicom_path": "/dcm/te_mlo.dcm", "empi_anon": "P_X1", "acc_anon": "A_3", "ImageLateralityFinal": "L", "ViewPosition": "MLO", "FinalImageType": "2D", "spot_mag": 0},
    ]).to_parquet(scr_pq, index=False)

    slot_info = find_missing_companion_slots({"train": tr_json, "val": va_json, "test": te_json})
    cands, _ = select_companion_dicoms(
        missing_slots_by_split=slot_info["missing_slots_by_split"],
        screening_parquet=scr_pq,
        excluded_files=slot_info["all_08a_files"],
        val_pats=slot_info["patients_by_split"]["val"],
        test_pats=slot_info["patients_by_split"]["test"],
    )
    assert len(cands) == 3

    calls = {"n": 0}
    def _fake_decode(cand):
        calls["n"] += 1
        arr = _make_synthetic_u16_breast(240, 180)
        return arr, False, 180, 240

    j_pq = tmp_path / "companion_decode_journal.parquet"
    zip_p = tmp_path / "companion_images_16bit.zip"
    rep1 = decode_companion_batch(
        candidates=cands,
        dicom_root=tmp_path,
        out_img_dir=comp_dir,
        journal_parquet=j_pq,
        bit_depth=16,
        margin_px=15,
        workers=1,
        zip_path=zip_p,
        decode_fn=_fake_decode,
    )
    assert rep1["newly_decoded"] == 3
    assert rep1["errors_count"] == 0
    assert rep1["journal_total_ok"] == 3
    assert rep1["zip_files_written"] == 3
    assert calls["n"] == 3
    assert j_pq.is_file() and zip_p.is_file()

    with zipfile.ZipFile(str(zip_p), "r") as zf:
        infos = zf.infolist()
        assert len(infos) == 3
        assert all(info.compress_type == zipfile.ZIP_STORED for info in infos)
        first_png = comp_dir / infos[0].filename
        img_read = cv2.imread(str(first_png), cv2.IMREAD_UNCHANGED)
        assert img_read is not None and img_read.dtype == np.uint16

    # Re-run MUST reuse 100% from journal without calling decode_fn again
    rep2 = decode_companion_batch(
        candidates=cands,
        dicom_root=tmp_path,
        out_img_dir=comp_dir,
        journal_parquet=j_pq,
        bit_depth=16,
        margin_px=15,
        workers=1,
        zip_path=zip_p,
        decode_fn=_fake_decode,
    )
    assert rep2["newly_decoded"] == 0
    assert rep2["reused_from_journal"] == 3
    assert calls["n"] == 3

    # End-to-end integration with build_split_exams_4view reaches 100% ipsilateral pairing & preserves exact supervised image counts
    comp_idx = index_companion_images(companion_dirs=[comp_dir], companion_index_paths=[j_pq])
    for sp, sp_json in (("train", tr_json), ("val", va_json), ("test", te_json)):
        res = build_split_exams_4view(
            coco_json_path=sp_json,
            split_name=sp,
            companion_index=comp_idx,
            companion_dirs=[comp_dir],
        )
        assert res["stats"]["n_original_images"] == 1
        assert res["stats"]["n_slots_recovered"] >= 1
        assert res["stats"]["n_with_ipsilateral_pair"] == 1
