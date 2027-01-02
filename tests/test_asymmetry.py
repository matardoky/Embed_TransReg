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
    BilateralAsymmetryLoss,
    BilateralAsymmetryNet,
    BilateralModelConfig,
    SharedBilateralCrossAttention,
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
    extract_asymmetry_regions,
    fit_temperature_scaling,
    plot_bilateral_heatmaps_300dpi,
    plot_exam_threshold_contours_300dpi,
)
from src.asymmetry.preprocessing import (
    PIXEL_MEAN_6CH,
    PIXEL_STD_6CH,
    BilateralExamDataset16Bit,
    compute_isotropic_resize_hw,
    prepare_single_view_16bit,
)
from src.asymmetry.train_eval import (
    StratifiedAccumulationSampler,
    TrainConfig,
    _build_exam_loader,
    _extract_trainable_state_dict,
    build_optimizer_and_scheduler,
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


def test_signed_residual_zero_on_identical_views_and_null_token():
    torch.manual_seed(11)
    # 1. Pre-LayerNorm + v_proj identité : résidu strictement nul dès l'init sur vues identiques uniformes
    xattn_plain = SharedBilateralCrossAttention(
        dim=32, num_heads=4, dropout=0.0, use_anatomy_bias=True, use_kv_mask=True, use_null_token=False
    ).eval()
    captured = {}

    def _capture_hook(_m, inp, _out):
        captured["feat"] = inp[0].detach()

    hook = xattn_plain.scorer[0].register_forward_hook(_capture_hook)
    f_uni = torch.linspace(-1.0, 1.0, 32).view(32, 1, 1).expand(32, 6, 4).contiguous()
    d_uni = torch.linspace(0.0, 1.0, 6).view(6, 1).expand(6, 4).contiguous()
    y_uni = torch.linspace(0.0, 1.0, 4).view(1, 4).expand(6, 4).contiguous()
    m_uni = torch.ones(6, 4)
    with torch.no_grad():
        xattn_plain(f_uni, d_uni, y_uni, m_uni, f_uni, d_uni, y_uni, m_uni)
    hook.remove()
    assert float(captured["feat"][:, :32].abs().max()) < 1e-5
    assert float(captured["feat"][:, 32:].abs().max()) < 1e-5

    # 2. Token poubelle null_kv : invariance densité de grille (s28 vs s56) + équivariance + gradients + no_decay
    xattn_null = SharedBilateralCrossAttention(
        dim=32, num_heads=4, dropout=0.0, use_anatomy_bias=False, use_kv_mask=True, use_null_token=True
    ).eval()
    pnull_vals = {}
    for tag, (h, w) in [("s56", (8, 8)), ("s28", (16, 16))]:
        cap = {}

        def _cap_null(_m, inp, _out, _cap=cap):
            _cap["feat"] = inp[0].detach()

        hk = xattn_null.scorer[0].register_forward_hook(_cap_null)
        fu = torch.linspace(-0.5, 0.5, 32).view(32, 1, 1).expand(32, h, w).contiguous()
        du = torch.zeros(h, w)
        yu = torch.zeros(h, w)
        mu = torch.ones(h, w)
        with torch.no_grad():
            xattn_null(fu, du, yu, mu, fu, du, yu, mu)
        hk.remove()
        pnull_vals[tag] = float(cap["feat"][:, -4:].mean().item())
    assert abs(pnull_vals["s28"] - pnull_vals["s56"]) < 1e-5

    # Gradients finis sur null_k, null_v, null_logit_bias et équivariance exacte sur tailles différentes
    f_l, d_l, y_l, m_l = torch.randn(32, 6, 4), torch.rand(6, 4), torch.rand(6, 4), torch.ones(6, 4)
    f_r, d_r, y_r, m_r = torch.randn(32, 7, 5), torch.rand(7, 5), torch.rand(7, 5), torch.ones(7, 5)
    a_l1, a_r1 = xattn_null(f_l, d_l, y_l, m_l, f_r, d_r, y_r, m_r)
    a_l2, a_r2 = xattn_null(f_r, d_r, y_r, m_r, f_l, d_l, y_l, m_l)
    assert a_l1.shape == (6, 4) and a_r1.shape == (7, 5)
    assert float((a_l1 - a_r2).detach().abs().max()) < 1e-5
    assert float((a_r1 - a_l2).detach().abs().max()) < 1e-5
    loss = a_l1.mean() + a_r1.mean()
    loss.backward()
    for pname, p in [("null_k", xattn_null.null_k), ("null_v", xattn_null.null_v), ("null_logit_bias", xattn_null.null_logit_bias)]:
        assert p is not None and p.grad is not None and torch.isfinite(p.grad).all(), f"Gradient manquant/invalide pour {pname}"

    # Vérification exacte weight_decay == 0.0 pour null_* dans build_optimizer_and_scheduler
    cfg_r1 = BilateralModelConfig.from_preset("run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    model_r1 = BilateralAsymmetryNet(cfg_r1, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14))
    opt, _ = build_optimizer_and_scheduler(model_r1, TrainConfig(epochs=2, lr_head=1e-4, weight_decay=1e-2), steps_per_epoch=4)
    null_param_ids = {id(model_r1.bilateral_xattn.null_k), id(model_r1.bilateral_xattn.null_v), id(model_r1.bilateral_xattn.null_logit_bias)}
    found_null = 0
    for grp in opt.param_groups:
        for p in grp["params"]:
            if id(p) in null_param_ids:
                assert grp["weight_decay"] == 0.0, f"null_* doit avoir weight_decay=0.0 (trouvé {grp['weight_decay']})"
                found_null += 1
    assert found_null == 3


def test_no_false_asymmetry_from_default_token_dropout_and_safe_mask_drop():
    torch.manual_seed(17)
    cfg = BilateralModelConfig.from_preset(
        "run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, dropout=0.0, pnl_jitter_std=0.0, y_jitter_std=0.0, use_grad_checkpoint=False
    )
    assert cfg.token_dropout_prob == 0.0
    model = BilateralAsymmetryNet(cfg, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).train()

    raw = _make_synthetic_breast_u16(224, 112, "left", bright_blob=False)
    v_cc = prepare_single_view_16bit(raw, "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_mlo = prepare_single_view_16bit(raw, "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    with torch.no_grad():
        out = model({"L_CC": v_cc, "R_CC": v_cc, "L_MLO": v_mlo, "R_MLO": v_mlo})
    assert abs(float(out["logit_left"]) - float(out["logit_right"])) < 1e-5

    # Si token_dropout_prob > 0 est activé explicitement, z28 ne doit jamais être mis à zéro/rééchelonné
    grid14, x_spm = model.extract_backbone_grid14(v_cc["image_6ch"])
    model.eval()
    with torch.no_grad():
        z_eval, _, _, m_eval = model._encode_view_to_s28(grid14, x_spm, v_cc["d_pnl_map"], v_cc["y_rel_map"], v_cc["kv_eroded_mask"])
    model.config.token_dropout_prob = 0.25
    model.train()
    with torch.no_grad():
        z_tr, _, _, m_tr = model._encode_view_to_s28(grid14, x_spm, v_cc["d_pnl_map"], v_cc["y_rel_map"], v_cc["kv_eroded_mask"])
    assert torch.allclose(z_eval, z_tr, atol=1e-6)
    assert float(m_tr.sum()) <= float(m_eval.sum())


def test_3d_concordance_joint_gating_non_negative_and_run1_to_run2_warmstart():
    torch.manual_seed(23)
    cfg_r1 = BilateralModelConfig.from_preset("run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    model_r1 = BilateralAsymmetryNet(cfg_r1, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).eval()

    dummy_v = {
        "grid14": torch.zeros(1, 64, 16, 8),
        "x_spm": torch.zeros(1, 3, 224, 112),
        "d_pnl_map": torch.full((224, 112), 0.5),
        "y_rel_map": torch.full((224, 112), 0.5),
        "kv_eroded_mask": torch.ones(224, 112),
    }
    views_feats = {vk: dummy_v for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO")}

    def _run_case(alpha_val: float, score_val: float) -> float:
        with torch.no_grad():
            model_r1.alpha_3d.fill_(alpha_val)

        def _fake_compare(*_args):
            return {
                "score_l": torch.tensor(score_val),
                "score_r": torch.tensor(score_val),
                "d_peak_l": torch.tensor(0.5),
                "d_peak_r": torch.tensor(0.5),
                "heatmap_l": torch.zeros(8, 4),
                "heatmap_r": torch.zeros(8, 4),
            }

        orig = model_r1._compare_pair
        model_r1._compare_pair = _fake_compare  # type: ignore[method-assign]
        try:
            with torch.no_grad():
                out = model_r1.forward_from_features(views_feats)
        finally:
            model_r1._compare_pair = orig  # type: ignore[method-assign]
        return float(out["logit_left"].item())

    # A) Jamais de pénalité négative même si alpha_3d = -10.0
    assert _run_case(-10.0, 3.0) > 3.0
    # B) Sein sain calme concordant : bonus quasi nul (< 1e-3)
    assert abs(_run_case(1.0, -4.0) - (-4.0)) < 1e-3
    # C) Sein positif concordant CC & MLO : amplification nette
    assert (_run_case(1.0, 3.0) - 3.0) > 0.5

    # D) Warm-start exact Run 1 -> Run 2 (100 % des poids tête + Lite-SPM transférés sans conflit)
    sd_r1 = _extract_trainable_state_dict(model_r1)
    cfg_r2 = BilateralModelConfig.from_preset("run2_anat_mm_spm_lora", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    model_r2 = BilateralAsymmetryNet(cfg_r2, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).eval()
    missing, unexpected = model_r2.load_state_dict(sd_r1, strict=False)
    assert unexpected == [], f"Clés inattendues Run 1 -> Run 2 : {unexpected}"
    missing_non_backbone = [k for k in missing if not k.startswith("backbone.model.")]
    assert missing_non_backbone == [], f"Clés tête/Lite-SPM manquantes Run 1 -> Run 2 : {missing_non_backbone}"
    for k, v in sd_r1.items():
        if not k.startswith("backbone.model."):
            assert torch.equal(model_r2.state_dict()[k].cpu(), v.cpu()), f"Divergence poids warm-start : {k}"


def test_null_token_geometric_rejection_under_dpnl_shift():
    torch.manual_seed(29)
    xattn = SharedBilateralCrossAttention(
        dim=32, num_heads=4, dropout=0.0, use_anatomy_bias=True, use_kv_mask=True, use_null_token=True
    ).eval()
    fu = torch.linspace(-0.5, 0.5, 32).view(32, 1, 1).expand(32, 6, 4).contiguous()
    yu = torch.full((6, 4), 0.5)
    mu = torch.ones(6, 4)

    def _measure_pnull(d_shift_dm: float) -> torch.Tensor:
        cap = {}

        def _cap(_m, inp, _out):
            cap["p_null"] = inp[0].detach()[:, -4:]

        hk = xattn.scorer[0].register_forward_hook(_cap)
        d_q = torch.full((6, 4), 0.5 + d_shift_dm)
        d_kv = torch.full((6, 4), 0.5)
        with torch.no_grad():
            xattn(fu, d_q, yu, mu, fu, d_kv, yu, mu)
        hk.remove()
        return cap["p_null"].mean(dim=0)

    p_aligned = _measure_pnull(0.0)
    p_shifted = _measure_pnull(0.5)  # décalage physique de 5 cm sans homologue
    assert bool((p_shifted > p_aligned).all()), f"Rejet géométrique attendu sur toutes les têtes : {p_aligned} vs {p_shifted}"
    # Facteur multiplicatif attendu ~ exp(lambda_d * 0.5) (~9.5x moyen, tête h0 la plus stricte)
    assert float(p_shifted.mean()) > 5.0 * float(p_aligned.mean())
    assert float(p_shifted[0]) > float(p_shifted[-1])


def test_extreme_kv_masks_and_bfloat16_numerical_stability():
    torch.manual_seed(31)
    m_one = torch.zeros(6, 4)
    m_one[2, 1] = 1.0
    m_zero = torch.zeros(6, 4)

    for mask_name, m_kv in [("single_pixel", m_one), ("all_zero_air", m_zero)]:
        for use_bf16 in (False, True):
            xattn = SharedBilateralCrossAttention(
                dim=32, num_heads=4, dropout=0.0, use_anatomy_bias=True, use_kv_mask=True, use_null_token=True
            ).train()
            f_q = torch.randn(32, 6, 4, requires_grad=True)
            f_kv = torch.randn(32, 6, 4, requires_grad=True)
            d_map = torch.linspace(0.0, 1.0, 6).view(6, 1).expand(6, 4).contiguous()
            y_map = torch.linspace(0.0, 1.0, 4).view(1, 4).expand(6, 4).contiguous()

            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                a_l, a_r = xattn(f_q, d_map, y_map, torch.ones(6, 4), f_kv, d_map, y_map, m_kv)
                loss = a_l.float().mean() + a_r.float().mean()

            assert torch.isfinite(a_l).all() and torch.isfinite(a_r).all(), f"NaN/Inf forward ({mask_name}, bf16={use_bf16})"
            loss.backward()
            for pname, ten in [
                ("f_q", f_q),
                ("f_kv", f_kv),
                ("null_k", xattn.null_k),
                ("null_v", xattn.null_v),
                ("null_logit_bias", xattn.null_logit_bias),
            ]:
                assert ten is not None and ten.grad is not None and torch.isfinite(ten.grad).all(), (
                    f"Gradient NaN/Inf pour {pname} ({mask_name}, bf16={use_bf16})"
                )


def test_bilateral_loss_gradient_signs_and_ranking_margin():
    crit = BilateralAsymmetryLoss(
        lambda_side=0.75, lambda_rank=0.50, rank_margin=1.0, pos_weight_exam=1.5, pos_weight_side=2.0, label_smoothing=0.02
    )
    # 1. Cancer unilatéral gauche (y_L=1, y_R=0) avec marge violée
    s_l = torch.tensor(0.0, requires_grad=True)
    s_r = torch.tensor(0.0, requires_grad=True)
    s_e = torch.tensor(0.0, requires_grad=True)
    out = crit({"logit_exam": s_e, "logit_left": s_l, "logit_right": s_r}, y_exam=1, y_left=1, y_right=0)
    assert float(out["loss_rank"]) == pytest.approx(1.0, abs=1e-6)
    out["loss"].backward()
    assert float(s_l.grad) < 0.0, "Le gradient sur le sein cancéreux doit pousser s_L vers le haut"
    assert float(s_r.grad) > 0.0, "Le gradient sur le sein sain controlatéral doit pousser s_R vers le bas"

    # 2. Marge respectée (s_L - s_R >= 1.0) -> loss_rank == 0
    out_sat = crit(
        {"logit_exam": torch.tensor(2.0), "logit_left": torch.tensor(2.0), "logit_right": torch.tensor(0.5)},
        y_exam=1, y_left=1, y_right=0,
    )
    assert float(out_sat["loss_rank"]) == 0.0

    # 3. Examen sain ou cancer bilatéral -> pas de pénalité de ranking
    out_h = crit(
        {"logit_exam": torch.tensor(-1.0), "logit_left": torch.tensor(-1.0), "logit_right": torch.tensor(-1.0)},
        y_exam=0, y_left=0, y_right=0,
    )
    out_bi = crit(
        {"logit_exam": torch.tensor(1.0), "logit_left": torch.tensor(1.0), "logit_right": torch.tensor(1.0)},
        y_exam=1, y_left=1, y_right=1,
    )
    assert float(out_h["loss_rank"]) == 0.0
    assert float(out_bi["loss_rank"]) == 0.0


def test_preprocessing_rot_photometric_air_padding_and_dataset_lr_swap(tmp_path: Path):
    # 1. Rotation + jitter photométrique + padding air EXACT (-mean/std, jamais 0.0)
    raw = _make_synthetic_breast_u16(230, 120, chest_side="right", bright_blob=True)
    rng = np.random.default_rng(123)
    v = prepare_single_view_16bit(
        raw,
        "MLO",
        min_size=115,  # volontairement non multiple de 14 -> pad_w > 0 et pad_h > 0
        max_size=215,
        pixel_spacing_mm=0.0652,
        pnl_norm_mode="mm",
        rotate_deg=4.5,
        photometric_prob=1.0,
        rng=rng,
    )
    rh, rw = v["resized_hw"]
    ph, pw = v["padded_hw"]
    assert ph > rh or pw > rw, "Le cas de test doit déclencher un padding multiple de 14"
    assert torch.isfinite(v["image_6ch"]).all()
    assert float(v["d_pnl_map"].min()) >= 0.0
    assert set(torch.unique(v["kv_eroded_mask"]).tolist()).issubset({0.0, 1.0})

    expected_air = torch.tensor([-m / s for m, s in zip(PIXEL_MEAN_6CH, PIXEL_STD_6CH)], dtype=torch.float32)
    if ph > rh:
        pad_strip_h = v["image_6ch"][:, rh:, :]
        for ci in range(6):
            assert torch.allclose(pad_strip_h[ci], torch.full_like(pad_strip_h[ci], float(expected_air[ci])), atol=1e-5)
    if pw > rw:
        pad_strip_w = v["image_6ch"][:, :, rw:]
        for ci in range(6):
            assert torch.allclose(pad_strip_w[ci], torch.full_like(pad_strip_w[ci], float(expected_air[ci])), atol=1e-5)

    # 2. Swap L <-> R dans BilateralExamDataset16Bit synchronise vues ET labels (y_left <-> y_right)
    img_dir = tmp_path / "swap_imgs"
    img_dir.mkdir(parents=True)
    names = {}
    for vk, side, blob in [("L_CC", "right", True), ("R_CC", "left", False), ("L_MLO", "right", True), ("R_MLO", "left", False)]:
        fn = f"swap_{vk}.png"
        cv2.imwrite(str(img_dir / fn), _make_synthetic_breast_u16(224, 112, side, bright_blob=blob))
        names[f"resolved_png_{vk}"] = fn
    df = pd.DataFrame([{
        "acc_str": "acc_swap", "pid_str": "pid_swap", "split": "train", "cohort_role": "positive_t0",
        "y_exam": 1, "y_left": 1, "y_right": 0, **names,
    }])
    ds_no = BilateralExamDataset16Bit(df, [img_dir], is_train=True, min_sizes_train=(112,), max_size_train=224, swap_lr_prob=0.0, rotate_deg_max=0.0, photometric_prob=0.0, seed=7)
    ds_sw = BilateralExamDataset16Bit(df, [img_dir], is_train=True, min_sizes_train=(112,), max_size_train=224, swap_lr_prob=1.0, rotate_deg_max=0.0, photometric_prob=0.0, seed=7)
    s_no, s_sw = ds_no[0], ds_sw[0]
    assert s_no["swapped_lr"] is False and s_sw["swapped_lr"] is True
    assert (s_no["y_left"], s_no["y_right"]) == (1, 0)
    assert (s_sw["y_left"], s_sw["y_right"]) == (0, 1)
    assert torch.allclose(s_no["views"]["L_CC"]["image_6ch"], s_sw["views"]["R_CC"]["image_6ch"], atol=1e-5)
    assert torch.allclose(s_no["views"]["R_MLO"]["image_6ch"], s_sw["views"]["L_MLO"]["image_6ch"], atol=1e-5)


def test_inference_predict_from_features_parity():
    torch.manual_seed(41)
    cfg = BilateralModelConfig.from_preset("run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    model = BilateralAsymmetryNet(cfg, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).eval()
    engine = AsymmetryInferenceEngine(
        model=model,
        calibration={"temperature": 1.25, "thresholds": {"youden": 0.45, "sens90": 0.30, "spec90": 0.70}},
        device=torch.device("cpu"),
        use_bf16=False,
    )
    views = {
        "L_CC": prepare_single_view_16bit(_make_synthetic_breast_u16(224, 98, "right", True), "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065),
        "R_CC": prepare_single_view_16bit(_make_synthetic_breast_u16(224, 140, "left", False), "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065),
        "L_MLO": prepare_single_view_16bit(_make_synthetic_breast_u16(224, 112, "right", True), "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065),
        "R_MLO": prepare_single_view_16bit(_make_synthetic_breast_u16(224, 140, "left", False), "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065),
    }
    res_views = engine.predict_from_views_tensors(views, return_heatmaps=True)

    views_feats = {}
    with torch.no_grad():
        for vk, vd in views.items():
            g14, x_spm = model.extract_backbone_grid14(vd["image_6ch"])
            views_feats[vk] = {
                "grid14": g14,
                "x_spm": x_spm,
                "d_pnl_map": vd["d_pnl_map"],
                "y_rel_map": vd["y_rel_map"],
                "kv_eroded_mask": vd["kv_eroded_mask"],
            }
    res_feats = engine.predict_from_features(views_feats, return_heatmaps=True)

    for key in ("p_exam", "p_left", "p_right", "logit_exam", "logit_left", "logit_right"):
        assert abs(res_views[key] - res_feats[key]) < 1e-5
    for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO"):
        assert np.allclose(res_views["heatmaps"][vk], res_feats["heatmaps"][vk], atol=1e-5)


def test_metrics_interval_isolation_fixed_sealed_calibration_and_shared_heatmap_scale(tmp_path: Path):
    rows = []
    for i in range(10):
        rows.append({
            "acc_anon": f"p{i}", "cohort_role": "positive_t0", "y_exam": 1, "y_left": 1, "y_right": 0,
            "logit_exam": 2.0 + 0.1 * i, "logit_left": 2.0 + 0.1 * i, "logit_right": -1.5,
        })
    for i in range(20):
        rows.append({
            "acc_anon": f"n{i}", "cohort_role": "neg_healthy_1yr" if i < 12 else "neg_false_recall",
            "y_exam": 0, "y_left": 0, "y_right": 0,
            "logit_exam": -2.0 + 0.05 * i, "logit_left": -2.0, "logit_right": -2.0,
        })
    df_clean = pd.DataFrame(rows)
    df_with_int = pd.concat([
        df_clean,
        pd.DataFrame([
            {"acc_anon": "int0", "cohort_role": "interval_stress_test", "y_exam": 1, "y_left": 0, "y_right": 1,
             "logit_exam": -9.0, "logit_left": -9.0, "logit_right": -9.0},
            {"acc_anon": "int1", "cohort_role": "interval_stress_test", "y_exam": 1, "y_left": 1, "y_right": 0,
             "logit_exam": 9.0, "logit_left": 9.0, "logit_right": -2.0},
        ]),
    ], ignore_index=True)

    m_clean, _ = evaluate_predictions_comprehensive(df_clean, n_boot=30, seed=42)
    m_int, _ = evaluate_predictions_comprehensive(df_with_int, n_boot=30, seed=42)
    # Les cancers d'intervalle ne doivent JAMAIS contaminer exam_global, calibration ni thresholds
    assert m_clean["exam_global"] == m_int["exam_global"]
    assert m_clean["calibration"]["temperature"] == m_int["calibration"]["temperature"]
    assert m_clean["thresholds"] == m_int["thresholds"]
    assert m_int["interval_stress_test"]["n_interval_cancers"] == 2

    # Mode Test Vierge scellé : température et seuils figés respectés exactement
    fixed_thr = {"youden": 0.42, "sens90": 0.21, "spec90": 0.77}
    m_sealed, _ = evaluate_predictions_comprehensive(
        df_with_int, temperature=1.75, fixed_thresholds=fixed_thr, n_boot=30, seed=42
    )
    assert m_sealed["calibration"]["temperature"] == 1.75
    assert m_sealed["thresholds"] == fixed_thr

    # Planche heatmaps 4 vues avec échelle bilatérale partagée (L chaud +4.5, R calme -2.5)
    vis = [{
        "tag": "TP-L",
        "subtitle": "sL=4.50 sR=-2.50",
        "images": {vk: np.full((32, 32), 0.5, dtype=np.float32) for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO")},
        "heatmaps": {
            "L_CC": np.full((8, 8), 4.5, dtype=np.float32),
            "R_CC": np.full((8, 8), -2.5, dtype=np.float32),
            "L_MLO": np.full((8, 8), 4.0, dtype=np.float32),
            "R_MLO": np.full((8, 8), -2.0, dtype=np.float32),
        },
        "masks": {vk: np.ones((8, 8), dtype=np.float32) for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO")},
    }]
    out_hm = plot_bilateral_heatmaps_300dpi(vis, tmp_path / "hm_shared.png", title_prefix="Shared Scale")
    assert out_hm.is_file() and out_hm.stat().st_size > 1000


def test_crash_safe_resume_and_run1_to_run2_lora_training_telemetry(tmp_path: Path):
    img_dir = tmp_path / "imgs_r12"
    img_dir.mkdir(parents=True)
    rows = []
    for sp, n_pos, n_neg in [("train", 2, 4), ("val", 2, 4)]:
        for i in range(n_pos + n_neg):
            is_pos = i < n_pos
            acc = f"{sp}_{i}"
            fnames = {}
            for vk, side in [("L_CC", "right"), ("R_CC", "left"), ("L_MLO", "right"), ("R_MLO", "left")]:
                fn = f"{acc}_{vk}.png"
                cv2.imwrite(str(img_dir / fn), _make_synthetic_breast_u16(224, 112, side, bright_blob=(is_pos and vk.startswith("L_"))))
                fnames[f"resolved_png_{vk}"] = fn
            rows.append({
                "acc_str": acc, "pid_str": f"p_{acc}", "split": sp,
                "cohort_role": "positive_t0" if is_pos else ("neg_healthy_1yr" if i % 2 == 0 else "neg_false_recall"),
                "manufacturer": "HOLOGIC, Inc.", "tissueden_clean": 2, "age_at_study": 60.0,
                "histology": "Invasive" if is_pos else "NonCancer", "primary_morphology": "Mass" if is_pos else "Unknown",
                "y_exam": int(is_pos), "y_left": int(is_pos), "y_right": 0, **fnames,
            })
    df = pd.DataFrame(rows)
    tr_ds = BilateralExamDataset16Bit(df[df["split"] == "train"], [img_dir], is_train=True, min_sizes_train=(112,), max_size_train=224, rotate_deg_max=0.0, photometric_prob=0.0)
    va_ds = BilateralExamDataset16Bit(df[df["split"] == "val"], [img_dir], is_train=False, min_size_test=112, max_size_test=224)

    # 1. Run 1 : 1 époque puis reprise crash-safe jusqu'à époque 2
    r1_dir = tmp_path / "run1"
    r1_cfg = BilateralModelConfig.from_preset("run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    train_and_evaluate_run(
        r1_cfg,
        TrainConfig(run_name="r1", epochs=1, accum_steps=3, pos_per_window=1, healthy_per_window=1, hard_per_window=1, lr_head=2e-4, use_bf16=False, n_boot_ci=20, n_vis_heatmaps=2),
        tr_ds, va_ds, r1_dir, device=torch.device("cpu"), vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14),
    )
    train_and_evaluate_run(
        r1_cfg,
        TrainConfig(run_name="r1", epochs=2, accum_steps=3, pos_per_window=1, healthy_per_window=1, hard_per_window=1, lr_head=2e-4, use_bf16=False, n_boot_ci=20, n_vis_heatmaps=2),
        tr_ds, va_ds, r1_dir, device=torch.device("cpu"), vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14),
    )
    ck1 = torch.load(r1_dir / "last_checkpoint.pth", map_location="cpu", weights_only=False)
    assert ck1["epoch"] == 1 and len(ck1["history"]) == 2
    assert ck1["history"][-1]["bonus_3d"] is not None
    assert ck1["history"][-1]["spm_gate_abs_mean"] is not None
    assert ck1["history"][-1]["null_bias_mean"] is not None

    # 2. Run 2 : warm-start depuis Run 1/model_best.pth + LoRA actif, vérification lr_head != lr_lora
    r2_dir = tmp_path / "run2"
    r2_cfg = BilateralModelConfig.from_preset("run2_anat_mm_spm_lora", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    train_and_evaluate_run(
        r2_cfg,
        TrainConfig(
            run_name="r2", epochs=1, warmup_epochs=0.0, accum_steps=3, pos_per_window=1, healthy_per_window=1, hard_per_window=1,
            lr_head=1e-4, lr_spm=1e-4, lr_lora=2e-5, init_from_ckpt=str(r1_dir / "model_best.pth"), lora_unfreeze_epoch=0,
            use_bf16=False, n_boot_ci=20, n_vis_heatmaps=2,
        ),
        tr_ds, va_ds, r2_dir, device=torch.device("cpu"), vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14),
    )
    hist2 = [json.loads(ln) for ln in (r2_dir / "train_history.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(hist2) == 1
    assert hist2[0]["lr_lora"] is not None and hist2[0]["lr_head"] > hist2[0]["lr_lora"] * 2.0

    # 3. Comparateur automatique compare_runs_table sur les deux runs
    tbl = compare_runs_table({"run1": r1_dir, "run2": r2_dir})
    assert list(tbl["run"]) == ["run1", "run2"]
    assert "AUROC_vs_FauxRappels" in tbl.columns and "Lat_Acc" in tbl.columns


def test_v2_telemetry_api_zero_param_overhead_and_lr_equivariance():
    torch.manual_seed(53)
    for preset in ("run0_baseline", "run1_anat_mm_ms", "run2_anat_mm_spm_lora"):
        cfg = BilateralModelConfig.from_preset(preset, embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
        model = BilateralAsymmetryNet(cfg, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).eval()
        tel = model.get_internal_telemetry()
        assert len(tel["level_weights"]) == 4 and abs(sum(tel["level_weights"]) - 1.0) < 1e-3
        assert 0.5 <= tel["exam_lse_beta"] <= 10.0
        assert tel["spm_gate_abs_mean"] is not None
        if preset == "run0_baseline":
            assert tel["scale_weights"] is None and tel["lambda_d_heads"] is None and tel["bonus_3d"] is None
        else:
            assert len(tel["scale_weights"]) == 2 and abs(sum(tel["scale_weights"]) - 1.0) < 1e-3
            assert len(tel["lambda_d_heads"]) == 4 and len(tel["lambda_y_heads"]) == 4
            assert len(tel["null_bias_heads"]) == 4 and tel["bonus_3d"] > 0.0

    # Équivariance L <-> R exacte des nouveaux champs de télémétrie (d_peak, p_null, conc_bonus)
    cfg_r1 = BilateralModelConfig.from_preset("run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    model_r1 = BilateralAsymmetryNet(cfg_r1, vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14)).eval()
    v_lcc = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 98, "right", True), "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_rcc = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 140, "left", False), "CC", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_lmlo = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 112, "right", True), "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065)
    v_rmlo = prepare_single_view_16bit(_make_synthetic_breast_u16(224, 140, "left", False), "MLO", min_size=112, max_size=224, pixel_spacing_mm=0.065)

    with torch.no_grad():
        o1 = model_r1({"L_CC": v_lcc, "R_CC": v_rcc, "L_MLO": v_lmlo, "R_MLO": v_rmlo})
        o2 = model_r1({"L_CC": v_rcc, "R_CC": v_lcc, "L_MLO": v_rmlo, "R_MLO": v_lmlo})

    for k_l, k_r in [
        ("d_peak_L_CC_dm", "d_peak_R_CC_dm"),
        ("d_peak_L_MLO_dm", "d_peak_R_MLO_dm"),
        ("p_null_L_CC", "p_null_R_CC"),
        ("p_null_L_MLO", "p_null_R_MLO"),
        ("conc_bonus_L", "conc_bonus_R"),
    ]:
        assert abs(float(o1[k_l]) - float(o2[k_r])) < 1e-5, f"Équivariance cassée pour {k_l}/{k_r}"
        assert abs(float(o1[k_r]) - float(o2[k_l])) < 1e-5, f"Équivariance cassée pour {k_r}/{k_l}"


def test_v2_diagnostics_saved_in_history_parquet_and_val_metrics(tmp_path: Path):
    img_dir = tmp_path / "imgs_v2diag"
    img_dir.mkdir(parents=True)
    rows = []
    for sp, n_pos, n_neg in [("train", 2, 4), ("val", 2, 4)]:
        for i in range(n_pos + n_neg):
            is_pos = i < n_pos
            acc = f"{sp}_{i}"
            fnames = {}
            for vk, side in [("L_CC", "right"), ("R_CC", "left"), ("L_MLO", "right"), ("R_MLO", "left")]:
                fn = f"{acc}_{vk}.png"
                cv2.imwrite(str(img_dir / fn), _make_synthetic_breast_u16(224, 112, side, bright_blob=(is_pos and vk.startswith("L_"))))
                fnames[f"resolved_png_{vk}"] = fn
            rows.append({
                "acc_str": acc, "pid_str": f"p_{acc}", "split": sp,
                "cohort_role": "positive_t0" if is_pos else "neg_healthy_1yr",
                "manufacturer": "HOLOGIC, Inc.", "tissueden_clean": 2, "age_at_study": 60.0,
                "histology": "Invasive" if is_pos else "NonCancer", "primary_morphology": "Mass" if is_pos else "Unknown",
                "y_exam": int(is_pos), "y_left": int(is_pos), "y_right": 0, **fnames,
            })
    df = pd.DataFrame(rows)
    tr_ds = BilateralExamDataset16Bit(df[df["split"] == "train"], [img_dir], is_train=True, min_sizes_train=(112,), max_size_train=224, rotate_deg_max=0.0, photometric_prob=0.0)
    va_ds = BilateralExamDataset16Bit(df[df["split"] == "val"], [img_dir], is_train=False, min_size_test=112, max_size_test=224)

    out_dir = tmp_path / "run1_v2diag"
    cfg = BilateralModelConfig.from_preset("run1_anat_mm_ms", embed_dim=64, proj_dim=32, num_heads=4, use_grad_checkpoint=False)
    train_and_evaluate_run(
        cfg,
        TrainConfig(run_name="r1_v2", epochs=1, accum_steps=3, pos_per_window=1, healthy_per_window=1, hard_per_window=1, use_bf16=False, n_boot_ci=20, n_vis_heatmaps=2),
        tr_ds, va_ds, out_dir, device=torch.device("cpu"), vit_model_override=_DummyViT(dim=64, depth=24, patch_size=14),
    )

    # 1. train_history.jsonl : décomposition loss + priors internes
    hist = [json.loads(ln) for ln in (out_dir / "train_history.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for key in ("train_loss_exam", "train_loss_side", "train_loss_rank", "level_weights", "scale_weights", "lambda_d_heads", "lambda_y_heads", "null_bias_heads", "exam_lse_beta"):
        assert key in hist[0] and hist[0][key] is not None, f"Clé manquante dans train_history.jsonl : {key}"

    # 2. val_predictions.parquet : 14 nouvelles colonnes par vue/profondeur/p_null/conc_bonus
    pred_df = pd.read_parquet(out_dir / "val_predictions.parquet")
    for col in (
        "logit_L_CC", "logit_R_CC", "logit_L_MLO", "logit_R_MLO",
        "d_peak_L_CC_dm", "d_peak_R_CC_dm", "d_peak_L_MLO_dm", "d_peak_R_MLO_dm",
        "p_null_L_CC", "p_null_R_CC", "p_null_L_MLO", "p_null_R_MLO",
        "conc_bonus_L", "conc_bonus_R",
    ):
        assert col in pred_df.columns, f"Colonne manquante dans val_predictions.parquet : {col}"

    # 3. val_metrics.json["v2_diagnostics"] : 3 audits automatiques
    vm = json.loads((out_dir / "val_metrics.json").read_text(encoding="utf-8"))
    v2d = vm.get("v2_diagnostics", {})
    assert set(v2d.keys()) >= {"view_postproc_ablation", "concordance_3d_audit", "null_token_audit"}
    assert set(v2d["view_postproc_ablation"].keys()) == {"auroc_cc_only", "auroc_mlo_only", "auroc_mean_views", "auroc_max_views", "auroc_lse_views"}
    assert "median_delta_dpnl_mm_pos_ipsi" in v2d["concordance_3d_audit"]
    assert "mean_p_null_pos_ipsi" in v2d["null_token_audit"]


def test_extract_asymmetry_regions_and_threshold_contour_overlays(tmp_path: Path):
    # Carte synthétique : sein gauche avec 1 foyer chaud (+4.0) au centre (y=32, x=24), sein droit sain (-2.5)
    h, w = 64, 48
    mask = np.ones((h, w), dtype=np.float32)
    mask[:, -6:] = 0.0  # bande d'air exclue

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    hm_left = np.full((h, w), -2.5, dtype=np.float32)
    hotspot = ((yy - 32.0) ** 2 + (xx - 20.0) ** 2) <= 7.0 ** 2
    hm_left[hotspot] = 4.0
    hm_right = np.full((h, w), -2.5, dtype=np.float32)

    # 1. Mode probabiliste calibré (T=1.0) : 1 région détectée sur sein gauche, 0 faux contour sur sein sain droit !
    reg_l_50 = extract_asymmetry_regions(hm_left, mask, target_hw=(h, w), threshold=0.50, threshold_mode="prob", temperature=1.0, smooth_sigma=0.8)
    reg_l_85 = extract_asymmetry_regions(hm_left, mask, target_hw=(h, w), threshold=0.85, threshold_mode="prob", temperature=1.0, smooth_sigma=0.8)
    reg_r_50 = extract_asymmetry_regions(hm_right, mask, target_hw=(h, w), threshold=0.50, threshold_mode="prob", temperature=1.0, smooth_sigma=0.8)

    assert reg_l_50["n_regions"] == 1
    assert reg_l_85["n_regions"] == 1
    assert reg_r_50["n_regions"] == 0, "Un sein sain négatif ne doit produire aucun faux contour"

    r0 = reg_l_50["regions"][0]
    px, py = r0["peak_xy"]
    assert abs(px - 20) <= 2 and abs(py - 32) <= 2
    x1, y1, x2, y2 = r0["bbox_xyxy"]
    assert x1 <= 20 <= x2 and y1 <= 32 <= y2
    # Plus le seuil monte (0.50 -> 0.85), plus la région se resserre
    assert reg_l_85["regions"][0]["area_px"] <= reg_l_50["regions"][0]["area_px"]

    # 2. Mode relatif avec échelle partagée (L, R) : le sein droit sain reste à 0 région aussi
    lo, hi = float(np.percentile(np.concatenate([hm_left[mask > 0.5], hm_right[mask > 0.5]]), 5.0)), float(
        np.percentile(np.concatenate([hm_left[mask > 0.5], hm_right[mask > 0.5]]), 99.5)
    )
    reg_l_rel = extract_asymmetry_regions(hm_left, mask, target_hw=(h, w), threshold=0.70, threshold_mode="relative", scale_lo_hi=(lo, hi), smooth_sigma=0.8)
    reg_r_rel = extract_asymmetry_regions(hm_right, mask, target_hw=(h, w), threshold=0.70, threshold_mode="relative", scale_lo_hi=(lo, hi), smooth_sigma=0.8)
    assert reg_l_rel["n_regions"] == 1 and reg_r_rel["n_regions"] == 0

    # 3. Génération planche multi-seuils 4 vues + superposition contours/boîtes
    imgs = {vk: np.full((h, w), 0.4, dtype=np.float32) for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO")}
    hms = {"L_CC": hm_left, "R_CC": hm_right, "L_MLO": hm_left, "R_MLO": hm_right}
    mks = {vk: mask for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO")}
    out_sweep = plot_exam_threshold_contours_300dpi(
        imgs, hms, mks, tmp_path / "contour_sweep.png",
        thresholds=(0.35, 0.50, 0.80), threshold_mode="prob", temperature=1.0, draw_bboxes=True, title_prefix="Test Sweep",
    )
    assert Path(out_sweep["out_path"]).is_file() and Path(out_sweep["out_path"]).stat().st_size > 1000
    assert len(out_sweep["regions_by_threshold"]["0.50"]["L_CC"]) == 1
    assert len(out_sweep["regions_by_threshold"]["0.50"]["R_CC"]) == 0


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
