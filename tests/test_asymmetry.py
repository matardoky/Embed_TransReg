"""Suite complète de tests unitaires & d'intégration CPU pour le module `src/asymmetry/`.

Vérifie :
1. Gouvernance CLAIM de `cohort_builder` (0 fuite patiente, max 1 examen/patiente négative,
   exclusion `path_severity==2`, séparation `interval_stress_test`, déduplication aveugle à `n_roi`).
2. Prétraitement 16-bit (`ResizeShortestEdge` isotrope, pad multiple de 14 côté air, canonisation gauche).
3. Architecture `BilateralAsymmetryNet` (`Run 0 / 1 / 2`) : zéro `BatchNorm`, équivariance exacte `L <-> R`
   même avec grilles de tailles différentes `(H_L, W_L) != (H_R, W_R)`, gate résiduel `Lite-SPM`, LoRA toggle.
4. Métriques complètes, calibration Temperature Scaling, matrices de confusion 3 seuils, comparateur runs.
5. Boucle complète `train_and_evaluate_run` (`B=1` + accumulation stratifiée) + `AsymmetryInferenceEngine`
   (bundle signé SHA-256, déterminisme, détection de corruption).
6. Validité `nbformat v4`, sorties vides et AST Python des 4 notebooks dans `notebooks/asym/`.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import List

import cv2
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from src.asymmetry.bilateral_model import (
    BilateralAsymmetryNet,
    BilateralModelConfig,
    count_parameters_breakdown,
)
import zipfile
from src.asymmetry.cohort_builder import (
    CohortConfig,
    build_asymmetry_cohort,
    select_canonical_view_dicoms,
)
from src.asymmetry.data_prep import build_unified_cohort_zip
from src.asymmetry.inference import AsymmetryInferenceEngine
from src.asymmetry.metrics import (
    compare_runs_table,
    compute_confusion_metrics,
    evaluate_predictions_comprehensive,
    fit_temperature_scaling,
)
from src.asymmetry.preprocessing import (
    BilateralExamDataset16Bit,
    compute_isotropic_resize_hw,
    prepare_single_view_16bit,
)
from src.asymmetry.train_eval import (
    StratifiedAccumulationSampler,
    TrainConfig,
    _build_exam_loader,
    train_and_evaluate_run,
)


# ==============================================================================
# DUMMY VIT COMPATIBLE `DINOv2TimmMultiLevel` POUR TESTS CPU RAPIDES (< 2 s)
# ==============================================================================
class _DummyAttn(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (c ** 0.5), dim=-1)
        return self.proj(torch.matmul(attn, v))


class _DummyMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.nn.functional.gelu(self.fc1(x)))


class _DummyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _DummyAttn(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _DummyMLP(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _DummyPatchEmbed(nn.Module):
    def __init__(self, dim: int = 64, patch_size: int = 14):
        super().__init__()
        self.patch_size = (patch_size, patch_size)
        self.dynamic_img_pad = False
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(x)
        return y.flatten(2).transpose(1, 2)


class _DummyViT(nn.Module):
    """Mini ViT à 24 blocs (dim=64) imitant exactement l'API `timm` consommée par `DINOv2TimmMultiLevel`."""

    def __init__(self, dim: int = 64, depth: int = 24, patch_size: int = 14):
        super().__init__()
        self.embed_dim = dim
        self.num_prefix_tokens = 1
        self.patch_embed = _DummyPatchEmbed(dim=dim, patch_size=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_DummyBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)

    def _pos_embed(self, tok: torch.Tensor) -> torch.Tensor:
        b = tok.shape[0]
        cls = self.cls_token.expand(b, -1, -1)
        return torch.cat([cls, tok], dim=1)


def _make_synthetic_breast_u16(h: int = 224, w: int = 112, chest_side: str = "left", bright_blob: bool = False) -> np.ndarray:
    """Génère un cliché mammaire synthétique `uint16` réaliste (sein semi-elliptique + paroi)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy = 0.5 * h
    if chest_side == "left":
        r = ((xx / (0.82 * w)) ** 2) + (((yy - cy) / (0.46 * h)) ** 2)
    else:
        r = (((w - 1 - xx) / (0.82 * w)) ** 2) + (((yy - cy) / (0.46 * h)) ** 2)
    breast = r <= 1.0
    img = np.zeros((h, w), dtype=np.float32)
    img[breast] = 22000.0 + 12000.0 * (1.0 - r[breast])
    if bright_blob:
        bx = int(0.35 * w) if chest_side == "left" else int(0.65 * w)
        by = int(0.45 * h)
        blob = ((xx - bx) ** 2 + (yy - by) ** 2) <= (0.12 * min(h, w)) ** 2
        img[blob] += 22000.0
    return np.clip(img, 0, 65535).astype(np.uint16)


# ==============================================================================
# 1. TESTS COHORT BUILDER (CLAIM, ZÉRO FUITE, DÉDUPLICATION AVEUGLE)
# ==============================================================================
def test_cohort_builder_claim_invariants_and_label_blind_dedup():
    rows = []
    splits = {}
    acc_id = 1000
    pid_id = 1

    def add_exam(pid, split, fin_L, fin_R, asses_L, asses_R, h1y, int_L=False, hr=False, extra_dup=False):
        nonlocal acc_id
        acc_id += 1
        splits[str(pid)] = split
        for side, fin, asses, is_int in [("L", fin_L, asses_L, int_L), ("R", fin_R, asses_R, False)]:
            for vp in ("CC", "MLO"):
                rows.append(
                    {
                        "empi_anon": pid,
                        "acc_anon": acc_id,
                        "side": side,
                        "ViewPosition": vp,
                        "FinalImageType": "2D",
                        "spot_mag": 0,
                        "final_path_severity": 2.0 if hr else fin,
                        "asses": asses,
                        "is_confirmed_1yr_healthy": h1y,
                        "is_interval_cancer_1yr": is_int,
                        "tissueden_clean": (pid % 4) + 1,
                        "Manufacturer": "HOLOGIC, Inc." if pid % 5 != 0 else "GE MEDICAL SYSTEMS",
                        "age_at_study": 50.0 + (pid % 25),
                        "lesion_class": "Asymmetry" if fin in (0.0, 1.0) else None,
                        "anon_dicom_path": f"/cohort_1/{pid}_{acc_id}_{side}_{vp}_a.dcm",
                        "Rows": 3328,
                        "Columns": 2560,
                        "n_roi": 0,
                    }
                )
                if extra_dup and vp == "MLO" and side == "L":
                    # Deuxième DICOM de plus petite taille mais avec n_roi=1 -> NE DOIT PAS être préféré !
                    rows.append(
                        {
                            **rows[-1],
                            "anon_dicom_path": f"/cohort_1/{pid}_{acc_id}_{side}_{vp}_b.dcm",
                            "Rows": 2294,
                            "Columns": 1914,
                            "n_roi": 1,
                        }
                    )

    for sp, n_pos, n_h, n_hard in [("train", 4, 30, 20), ("val", 2, 20, 10), ("test", 2, 20, 10)]:
        for i in range(n_pos):
            add_exam(pid_id, sp, 0.0 if i % 2 == 0 else np.nan, np.nan if i % 2 == 0 else 1.0, "A", "N", False, extra_dup=True)
            pid_id += 1
        # 1 cancer d'intervalle
        add_exam(pid_id, sp, np.nan, np.nan, "N", "N", False, int_L=True)
        pid_id += 1
        # 2 examens high-risk (path=2) -> doivent être exclus des négatifs
        for _ in range(2):
            add_exam(pid_id, sp, np.nan, np.nan, "A", "N", False, hr=True)
            pid_id += 1
        # Patientes saines avec 2 examens chacune -> max 1 examen par patiente négative !
        for _ in range(n_h):
            add_exam(pid_id, sp, np.nan, np.nan, "N", "N", True)
            add_exam(pid_id, sp, np.nan, np.nan, "N", "N", True)
            pid_id += 1
        # Faux rappels
        for _ in range(n_hard):
            add_exam(pid_id, sp, np.nan, np.nan, "A", "N", False)
            pid_id += 1

    df = pd.DataFrame(rows)
    cfg = CohortConfig(seed=42, train_neg_ratio=5.0, val_neg_ratio=8.0, test_neg_ratio=8.0)
    cohort, audit = build_asymmetry_cohort(df, splits, existing_index=None, config=cfg)

    # 1. Zéro fuite patiente inter-splits
    assert audit["patient_overlap_check"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    # 2. Max 1 examen par patiente négative
    for sp in ("train", "val", "test"):
        assert audit["splits"][sp]["neg_max_exams_per_patient"] <= 1
    # 3. Aucun High-Risk path=2 dans les négatifs
    neg_rows = cohort[cohort["y_exam"] == 0]
    assert not neg_rows["hr"].any()
    # 4. Cancers d'intervalle bien séparés
    assert (cohort["cohort_role"] == "interval_stress_test").sum() == 3

    # 5. Déduplication strictement aveugle à n_roi
    df_sub = df.copy()
    df_sub["acc_str"] = df_sub["acc_anon"].astype(str)
    df_sub["view_key"] = df_sub["side"] + "_" + df_sub["ViewPosition"]
    c1 = select_canonical_view_dicoms(df_sub)
    df_flipped_roi = df_sub.copy()
    df_flipped_roi["n_roi"] = 1 - df_flipped_roi["n_roi"]
    c2 = select_canonical_view_dicoms(df_flipped_roi)
    pd.testing.assert_frame_equal(c1.reset_index(drop=True), c2.reset_index(drop=True))


# ==============================================================================
# 2. TESTS PRÉTRAITEMENT 16-BIT (ISOTROPIE, PAD 14, CANONISATION GAUCHE)
# ==============================================================================
def test_preprocessing_isotropic_resize_and_left_canonization():
    nh, nw = compute_isotropic_resize_hw(3200, 1500, min_size=800, max_size=1333)
    assert max(nh, nw) <= 1333
    assert abs((nh / nw) - (3200 / 1500)) < 0.02

    raw_l = _make_synthetic_breast_u16(240, 130, chest_side="right")
    raw_r = _make_synthetic_breast_u16(240, 130, chest_side="left")

    v_l = prepare_single_view_16bit(raw_l, "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.0652, pnl_norm_mode="mm")
    v_r = prepare_single_view_16bit(raw_r, "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.0652, pnl_norm_mode="mm")

    assert v_l["flipped_to_left"] is True
    assert v_r["flipped_to_left"] is False
    for v in (v_l, v_r):
        c, hp, wp = v["image_6ch"].shape
        assert c == 6
        assert hp % 14 == 0 and wp % 14 == 0
        assert torch.isfinite(v["image_6ch"]).all()
        assert v["pnl_norm_mode"] == "mm"
        # Vérifier que la zone paddée (si présente) a kv_eroded_mask == 0
        rh, rw = v["resized_hw"]
        if hp > rh:
            assert float(v["kv_eroded_mask"][rh:, :].sum()) == 0.0
        if wp > rw:
            assert float(v["kv_eroded_mask"][:, rw:].sum()) == 0.0


# ==============================================================================
# 3. TESTS ARCHITECTURE : ZÉRO BATCHNORM, ÉQUIVARIANCE L<->R, TAILLES VARIABLES, SPM, LORA
# ==============================================================================
@pytest.mark.parametrize("preset", ["run0_baseline", "run1_anat_mm_ms", "run2_anat_mm_spm_lora"])
def test_model_zero_batchnorm_and_exact_lr_equivariance_variable_sizes(preset: str):
    torch.manual_seed(0)
    cfg = BilateralModelConfig.from_preset(preset, embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    model = BilateralAsymmetryNet(cfg, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).eval()

    # 1. Strictement ZÉRO BatchNorm dans tout le modèle
    for name, mod in model.named_modules():
        assert not isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)), (
            f"BatchNorm interdit détecté ({preset}) : {name}"
        )

    # 2. Tailles volontairement différentes entre sein L (étroit) et sein R (large) !
    v_lcc = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 98, "right", bright_blob=True), "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_rcc = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 140, "left", bright_blob=False), "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_lmlo = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 112, "right", bright_blob=True), "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_rmlo = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 140, "left", bright_blob=False), "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065)

    assert v_lcc["padded_hw"] != v_rcc["padded_hw"]

    views_orig = {"L_CC": v_lcc, "R_CC": v_rcc, "L_MLO": v_lmlo, "R_MLO": v_rmlo}
    views_swap = {"L_CC": v_rcc, "R_CC": v_lcc, "L_MLO": v_rmlo, "R_MLO": v_lmlo}

    with torch.no_grad():
        out1 = model(views_orig, return_heatmaps=True)
        out2 = model(views_swap, return_heatmaps=True)

    # 3. Équivariance mathématique exacte L <-> R
    assert abs(float(out1["logit_left"]) - float(out2["logit_right"])) < 1e-5
    assert abs(float(out1["logit_right"]) - float(out2["logit_left"])) < 1e-5
    assert abs(float(out1["logit_exam"]) - float(out2["logit_exam"])) < 1e-5
    assert float((out1["heatmaps"]["L_CC"] - out2["heatmaps"]["R_CC"]).abs().max()) < 1e-5
    assert float((out1["heatmaps"]["L_MLO"] - out2["heatmaps"]["R_MLO"]).abs().max()) < 1e-5


def test_lite_spm_zero_gate_and_lora_freeze_toggle():
    cfg = BilateralModelConfig.from_preset("run2_anat_mm_spm_lora", embed_dim=64, proj_dim=32, num_heads=4, spm_gate_init=0.0, use_grad_checkpoint=False)
    model = BilateralAsymmetryNet(cfg, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14))

    # LoRA actif -> backbone_lora > 0 et blocs < 18 gelés
    model.set_lora_trainable(True)
    stats_on = count_parameters_breakdown(model)
    assert stats_on["backbone_lora"] > 0
    assert stats_on["lite_spm"] > 0
    for idx in range(18):
        for p in model.backbone.model.blocks[idx].parameters():
            assert not p.requires_grad

    # LoRA gelé (Phase 1 LP) -> backbone_lora == 0
    model.set_lora_trainable(False)
    stats_off = count_parameters_breakdown(model)
    assert stats_off["backbone_lora"] == 0
    assert stats_off["lite_spm"] > 0


# ==============================================================================
# 4. TESTS MÉTRIQUES, CALIBRATION & MATRICES DE CONFUSION
# ==============================================================================
def test_metrics_calibration_confusion_and_lateralization():
    rng = np.random.default_rng(7)
    n_pos, n_h, n_hard = 20, 60, 20
    rows = []
    for i in range(n_pos):
        is_left = (i % 2 == 0)
        l_l = float(rng.normal(2.2 if is_left else -0.8, 0.5))
        l_r = float(rng.normal(-0.8 if is_left else 2.2, 0.5))
        rows.append(
            {
                "acc_anon": f"pos_{i}",
                "cohort_role": "positive_t0",
                "y_exam": 1,
                "y_left": int(is_left),
                "y_right": int(not is_left),
                "logit_exam": max(l_l, l_r),
                "logit_left": l_l,
                "logit_right": l_r,
                "tissueden_clean": 3 if i % 2 == 0 else 2,
                "histology": "Invasive" if i < 14 else "DCIS",
                "primary_morphology": "Asymmetry" if i % 2 == 0 else "Calcification",
                "manufacturer": "HOLOGIC, Inc.",
                "age_at_study": 62.0,
            }
        )
    for i in range(n_h + n_hard):
        l_l = float(rng.normal(-1.5, 0.6))
        l_r = float(rng.normal(-1.5, 0.6))
        rows.append(
            {
                "acc_anon": f"neg_{i}",
                "cohort_role": "neg_healthy_1yr" if i < n_h else "neg_false_recall",
                "y_exam": 0,
                "y_left": 0,
                "y_right": 0,
                "logit_exam": max(l_l, l_r),
                "logit_left": l_l,
                "logit_right": l_r,
                "tissueden_clean": 2 if i % 2 == 0 else 3,
                "histology": "NonCancer",
                "primary_morphology": "Unknown",
                "manufacturer": "HOLOGIC, Inc." if i % 3 != 0 else "GE MEDICAL SYSTEMS",
                "age_at_study": 56.0,
            }
        )
    df = pd.DataFrame(rows)
    metrics, calib_df = evaluate_predictions_comprehensive(df, n_boot=50, seed=42)

    assert metrics["exam_global"]["auroc"] > 0.90
    assert metrics["lateralization"]["lateralization_accuracy"] > 0.85
    assert metrics["calibration"]["temperature"] > 0.0
    for op_name in ("youden", "sens90", "spec90"):
        cm = metrics["operating_points"][op_name]
        assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(df)
    assert metrics["operating_points"]["sens90"]["sensitivity"] >= 0.90
    assert metrics["operating_points"]["spec90"]["specificity"] >= 0.90
    assert "density" in metrics["subgroups"] and "primary_morphology" in metrics["subgroups"]


# ==============================================================================
# 5. TEST D'INTÉGRATION COMPLET : TRAIN + ÉVAL + BUNDLE SHA-256 + INFÉRENCE
# ==============================================================================
def test_end_to_end_train_bundle_and_inference_engine(tmp_path: Path):
    png_dir = tmp_path / "pngs"
    png_dir.mkdir(parents=True)
    ps_map = {}

    def make_split_df(split_name: str, n_pos: int, n_h: int, n_hard: int) -> pd.DataFrame:
        recs = []
        idx = 0
        for role, y_ex, count in [("positive_t0", 1, n_pos), ("neg_healthy_1yr", 0, n_h), ("neg_false_recall", 0, n_hard)]:
            for k in range(count):
                idx += 1
                acc = f"{split_name}_{idx}"
                pid = f"p_{split_name}_{idx}"
                y_l = 1 if (y_ex == 1 and k % 2 == 0) else 0
                y_r = 1 if (y_ex == 1 and k % 2 == 1) else 0
                rec = {
                    "acc_str": acc,
                    "pid_str": pid,
                    "split": split_name,
                    "cohort_role": role,
                    "y_exam": y_ex,
                    "y_left": y_l,
                    "y_right": y_r,
                    "is_bilateral_cancer": 0,
                    "tissueden_clean": 2 + (idx % 2),
                    "manufacturer": "HOLOGIC, Inc.",
                    "age_at_study": 58.0,
                    "histology": "Invasive" if y_ex == 1 else "NonCancer",
                    "primary_morphology": "Asymmetry" if y_ex == 1 else "Unknown",
                }
                for vk, chest, blob in [
                    ("L_CC", "right", y_l == 1),
                    ("R_CC", "left", y_r == 1),
                    ("L_MLO", "right", y_l == 1),
                    ("R_MLO", "left", y_r == 1),
                ]:
                    fn = f"{pid}_{acc}_{vk}_deadbeef01.png"
                    cv2.imwrite(str(png_dir / fn), _make_synthetic_breast_u16(140, 84, chest_side=chest, bright_blob=blob))
                    rec[f"resolved_png_{vk}"] = fn
                    rec[f"dicom_{vk}"] = f"/cohort_1/{fn}.dcm"
                    ps_map[fn] = {"mm_per_px": 0.0652}
                recs.append(rec)
        return pd.DataFrame(recs)

    tr_df = make_split_df("train", 2, 4, 2)
    va_df = make_split_df("val", 2, 4, 2)
    te_df = make_split_df("test", 2, 2, 2)

    tr_ds = BilateralExamDataset16Bit(tr_df, [png_dir], ps_map, is_train=True, min_sizes_train=(84, 98), max_size_train=168, seed=42)
    va_ds = BilateralExamDataset16Bit(va_df, [png_dir], ps_map, is_train=False, min_size_test=84, max_size_test=168, seed=42)
    te_ds = BilateralExamDataset16Bit(te_df, [png_dir], ps_map, is_train=False, min_size_test=84, max_size_test=168, seed=42)

    run_dirs = {}
    for preset in ("run0_baseline", "run1_anat_mm_ms", "run2_anat_mm_spm_lora"):
        out_dir = tmp_path / preset
        mcfg = BilateralModelConfig.from_preset(preset, embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
        tcfg = TrainConfig(
            run_name=preset,
            epochs=1,
            accum_steps=4,
            pos_per_window=1,
            healthy_per_window=2,
            hard_per_window=1,
            use_bf16=False,
            n_boot_ci=20,
            n_vis_heatmaps=2,
            init_from_ckpt=str(tmp_path / "run1_anat_mm_ms" / "model_best.pth") if preset == "run2_anat_mm_spm_lora" else "",
            lora_unfreeze_epoch=0,
        )
        res = train_and_evaluate_run(
            model_cfg=mcfg,
            train_cfg=tcfg,
            train_dataset=tr_ds,
            val_dataset=va_ds,
            out_dir=out_dir,
            test_dataset=te_ds if preset == "run2_anat_mm_spm_lora" else None,
            run_sealed_test=(preset == "run2_anat_mm_spm_lora"),
            device=torch.device("cpu"),
            vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14),
        )
        run_dirs[preset] = out_dir
        assert (out_dir / "val_metrics.json").is_file()
        assert (out_dir / "confusion_matrices_300dpi.png").is_file()
        assert (out_dir / "roc_pr_calibration_300dpi.png").is_file()
        assert (out_dir / "score_distributions_300dpi.png").is_file()
        assert (out_dir / "training_curves_300dpi.png").is_file()
        assert (out_dir / "heatmaps_val_qualitative.png").is_file()
        assert (out_dir / "deployment_bundle" / "bundle_manifest_sha256.json").is_file()

    # Comparateur multi-runs
    comp = compare_runs_table(run_dirs)
    assert len(comp) == 3

    # Test de rechargement du Model Bundle SHA-256 + déterminisme + détection corruption
    bdir = tmp_path / "run2_anat_mm_spm_lora" / "deployment_bundle"
    dummy_vit = _DummyViT(dim=64, depth=24, patch_size=14)
    engine = AsymmetryInferenceEngine.from_bundle(bdir, device="cpu", verify_sha256=True, vit_model_override=dummy_vit)
    s0 = va_ds[0]
    p1 = engine.predict_from_views_tensors(s0["views"], return_heatmaps=True)
    p2 = engine.predict_from_views_tensors(s0["views"], return_heatmaps=False)
    assert abs(p1["p_exam"] - p2["p_exam"]) < 1e-6
    assert set(p1["heatmaps"].keys()) == {"L_CC", "R_CC", "L_MLO", "R_MLO"}
    assert set(p1["flags_by_operating_point"].keys()) == {"youden", "sens90", "spec90"}

    # Corruption volontaire -> doit lever ValueError
    (bdir / "config.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        AsymmetryInferenceEngine.from_bundle(bdir, device="cpu", verify_sha256=True, vit_model_override=dummy_vit)


def test_build_unified_cohort_zip_selective_and_idempotent(tmp_path: Path):
    delta_dir = tmp_path / "png_delta_16bit"
    delta_dir.mkdir(parents=True)
    staging_dir = tmp_path / "staging"
    staging_dir.mkdir(parents=True)
    src_zip = tmp_path / "images_08a.zip"
    out_zip = tmp_path / "asym_cohort_16bit.zip"
    manifest_path = tmp_path / "asym_cohort_16bit_manifest.json"

    # 2 PNG dans le dossier delta (+ 1 fichier temporaire résiduel à ignorer), 2 PNG utiles + 1 inutile dans le zip source
    for fn in ("p1_a1_L_CC_01.png", "p1_a1_R_CC_02.png"):
        cv2.imwrite(str(delta_dir / fn), np.full((16, 16), 1000, dtype=np.uint16))
    (delta_dir / "p1_a1_L_CC_01.png.tmp.1234.png").write_bytes(b"partial")

    with zipfile.ZipFile(str(src_zip), mode="w", compression=zipfile.ZIP_STORED) as zf:
        for fn in ("p1_a1_L_MLO_03.png", "p1_a1_R_MLO_04.png", "extra_unused_99.png"):
            fp = tmp_path / fn
            cv2.imwrite(str(fp), np.full((16, 16), 2000, dtype=np.uint16))
            zf.write(str(fp), arcname=f"nested/{fn}")

    cohort = pd.DataFrame(
        [
            {
                "resolved_png_L_CC": "p1_a1_L_CC_01.png",
                "resolved_png_R_CC": "p1_a1_R_CC_02.png",
                "resolved_png_L_MLO": "p1_a1_L_MLO_03.png",
                "resolved_png_R_MLO": "p1_a1_R_MLO_04.png",
            }
        ]
    )

    s1 = build_unified_cohort_zip(
        cohort_df=cohort,
        out_zip_path=out_zip,
        png_dirs=[delta_dir],
        source_zip_paths=[src_zip],
        manifest_path=manifest_path,
        staging_dir=staging_dir,
        stage_source_zips_locally=True,
        read_workers=4,
        skip_if_complete=True,
        strict=True,
    )
    assert s1["status"] == "ok"
    assert s1["needed_count"] == 4
    assert s1["written_count"] == 4
    assert s1["missing_count"] == 0
    assert s1["used_local_staging"] is True
    assert s1["staged_source_zips"] is True
    assert manifest_path.is_file()
    # Vérifier le nettoyage complet du staging local (y compris _src_tmp)
    assert list(staging_dir.glob("*")) == []

    with zipfile.ZipFile(str(out_zip), mode="r") as zf_out:
        names = set(zf_out.namelist())
    assert names == {
        "p1_a1_L_CC_01.png",
        "p1_a1_R_CC_02.png",
        "p1_a1_L_MLO_03.png",
        "p1_a1_R_MLO_04.png",
    }
    assert "extra_unused_99.png" not in names

    # Re-appel idempotent
    s2 = build_unified_cohort_zip(
        cohort_df=cohort,
        out_zip_path=out_zip,
        png_dirs=[delta_dir],
        source_zip_paths=[src_zip],
        manifest_path=manifest_path,
        skip_if_complete=True,
        strict=True,
    )
    assert s2["status"] == "already_complete"

    # Une archive contenant une entrée de taille 0 ne doit PAS être considérée complète
    zero_zip = tmp_path / "zero.zip"
    with zipfile.ZipFile(str(zero_zip), mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("p1_a1_L_CC_01.png", b"")
        zf.writestr("p1_a1_R_CC_02.png", b"x")
        zf.writestr("p1_a1_L_MLO_03.png", b"x")
        zf.writestr("p1_a1_R_MLO_04.png", b"x")
    s3 = build_unified_cohort_zip(
        cohort_df=cohort,
        out_zip_path=zero_zip,
        png_dirs=[delta_dir],
        source_zip_paths=[src_zip],
        manifest_path=tmp_path / "zero_mf.json",
        skip_if_complete=True,
        strict=True,
    )
    assert s3["status"] == "ok" and s3["written_count"] == 4

    # Fail-fast strict si un PNG manque : aucun fichier .tmp/.staging créé
    cohort_missing = cohort.copy()
    cohort_missing.loc[0, "resolved_png_R_MLO"] = "missing_999.png"
    with pytest.raises(FileNotFoundError, match="Fail-fast"):
        build_unified_cohort_zip(
            cohort_df=cohort_missing,
            out_zip_path=tmp_path / "bad.zip",
            png_dirs=[delta_dir],
            source_zip_paths=[src_zip],
            staging_dir=staging_dir,
            strict=True,
        )
    assert list(tmp_path.glob("bad.zip*")) == []
    assert list(staging_dir.glob("*")) == []

    # Récupération directe O(1) via fallback_png_dirs lorsqu'un PNG est absent du .zip source
    fb_dir = tmp_path / "fallback_08a_images"
    fb_dir.mkdir(parents=True)
    cv2.imwrite(str(fb_dir / "missing_999.png"), np.full((16, 16), 3000, dtype=np.uint16))
    s_fb = build_unified_cohort_zip(
        cohort_df=cohort_missing,
        out_zip_path=tmp_path / "recovered.zip",
        png_dirs=[delta_dir],
        source_zip_paths=[src_zip],
        fallback_png_dirs=[fb_dir],
        manifest_path=tmp_path / "recovered_mf.json",
        strict=True,
    )
    assert s_fb["status"] == "ok" and s_fb["written_count"] == 4 and s_fb["missing_count"] == 0
    assert s_fb["source_counts"].get("fallback_08a_images") == 1


def test_exam_loader_preserves_sampler_order_and_epoch_propagation():
    class _EpochAwareDS(torch.utils.data.Dataset):
        def __init__(self, n: int):
            self.n = n
            self._epoch = 0

        def set_epoch(self, epoch: int) -> None:
            self._epoch = epoch

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, idx: int):
            return (self._epoch, int(idx))

    df = pd.DataFrame(
        {
            "y_exam": [1, 1, 0, 0, 0, 0, 0, 0],
            "cohort_role": [
                "positive_t0",
                "positive_t0",
                "neg_healthy_1yr",
                "neg_healthy_1yr",
                "neg_healthy_1yr",
                "neg_false_recall",
                "neg_false_recall",
                "neg_false_recall",
            ],
        }
    )
    ds = _EpochAwareDS(len(df))
    sampler = StratifiedAccumulationSampler(df, pos_per_window=1, healthy_per_window=2, hard_per_window=1, seed=42)

    ds.set_epoch(0)
    sampler.set_epoch(0)
    out0 = list(_build_exam_loader(ds, sampler, num_workers=0, prefetch_factor=2))
    assert all(ep == 0 for ep, _ in out0)
    assert len(out0) == len(sampler)

    ds.set_epoch(1)
    sampler.set_epoch(1)
    out1 = list(_build_exam_loader(ds, sampler, num_workers=0, prefetch_factor=2))
    assert all(ep == 1 for ep, _ in out1)
    assert [i for _, i in out0] != [i for _, i in out1]


# ==============================================================================
# 6. VALIDATION DES 4 NOTEBOOKS DÉDIÉS DANS `notebooks/asym/`
# ==============================================================================
def test_asym_notebooks_nbformat_v4_zero_outputs_valid_ast():
    asym_nb_dir = Path(__file__).resolve().parents[1] / "notebooks" / "asym"
    expected = [
        "00_prepare_asym_data.ipynb",
        "01_run0_baseline_frozen.ipynb",
        "02_run1_anat_mm_ms_frozen.ipynb",
        "03_run2_anat_mm_spm_lora.ipynb",
    ]
    for fname in expected:
        nb_path = asym_nb_dir / fname
        assert nb_path.is_file(), f"Notebook manquant : {nb_path}"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 5
        for idx, cell in enumerate(nb["cells"]):
            ctype = cell["cell_type"]
            src = "".join(cell["source"])
            if ctype == "markdown":
                assert "outputs" not in cell
                assert "execution_count" not in cell
            elif ctype == "code":
                assert cell.get("outputs") == []
                assert cell.get("execution_count") is None
                cleaned = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
                ast.parse(cleaned, filename=f"{fname}#cell_{idx}")
            else:
                raise AssertionError(f"cell_type inattendu : {ctype}")
