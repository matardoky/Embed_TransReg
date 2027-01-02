"""Batterie complète de métriques de classification, calibration, matrices de confusion et planches 300 DPI.

Couvre :
- AUROC + IC 95 % bootstrap (1,000×) : Global, Cancer vs Sains 1 an, Cancer vs Faux rappels, niveau sein.
- AUPRC / Average Precision.
- Calibration : Temperature Scaling sur Val, Brier Score, ECE, Reliability Diagram.
- Matrices de confusion (brutes + normalisées %) à 3 seuils calibrés sur Val :
  `youden`, `sens90` (Sensibilité >= 90 %), `spec90` (Spécificité >= 90 %).
- Métriques bilatérales : Lateralization Accuracy (`L` vs `R`), cancers d'intervalle 1 an,
  audits stratifiés (densité, histologie, morphologie, constructeur, âge).
- Planches 300 DPI : ROC/PR/Calibration, Matrices de confusion, Distribution des scores,
  Courbes d'entraînement, Heatmaps `L <-> R`, et comparateur automatique `Run 0 vs Run 1 vs Run 2`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Calibre un scalaire de température `T > 0` par minimisation de la NLL binaire sur Val."""
    l_arr = np.asarray(logits, dtype=np.float64).reshape(-1)
    y_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    if len(l_arr) < 4 or len(np.unique(y_arr)) < 2:
        return 1.0

    def _nll(t_val: float) -> float:
        p = np.clip(_sigmoid(l_arr / t_val), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y_arr * np.log(p) + (1.0 - y_arr) * np.log(1.0 - p)))

    # Recherche logarithmique grossière puis affinement doré (convexe, 100 % déterministe sans scipy)
    grid = np.exp(np.linspace(math.log(0.15), math.log(8.0), 120))
    losses = [_nll(float(t)) for t in grid]
    best_i = int(np.argmin(losses))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(40):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if _nll(c) < _nll(d):
            hi = d
        else:
            lo = c
    return round(float(0.5 * (lo + hi)), 5)


def bootstrap_auroc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Calcule AUROC et son intervalle de confiance à 95 % par bootstrap stratifié."""
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    ys = np.asarray(y_score, dtype=np.float64).reshape(-1)
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return {"auroc": None, "ci_low": None, "ci_high": None, "n_pos": n_pos, "n_neg": n_neg}

    base_auc = float(roc_auc_score(yt, ys))
    rng = np.random.default_rng(int(seed))
    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    aucs: List[float] = []
    for _ in range(max(10, int(n_boot))):
        ip = rng.choice(pos_idx, size=n_pos, replace=True)
        in_ = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([ip, in_])
        aucs.append(float(roc_auc_score(yt[idx], ys[idx])))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {
        "auroc": round(base_auc, 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "n_pos": n_pos,
        "n_neg": n_neg,
    }


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Calcule Brier Score, ECE (Expected Calibration Error) et statistiques par bin."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).reshape(-1), 0.0, 1.0)
    if len(yt) == 0:
        return {"brier": None, "ece": None, "bins": []}

    brier = float(brier_score_loss(yt, yp))
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    bins_out: List[Dict[str, float]] = []
    n_tot = float(len(yt))
    for i in range(int(n_bins)):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        conf = float(yp[mask].mean())
        acc = float(yt[mask].mean())
        ece += (cnt / n_tot) * abs(acc - conf)
        bins_out.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "mean_pred": round(conf, 4), "obs_rate": round(acc, 4)})
    return {"brier": round(brier, 5), "ece": round(float(ece), 5), "bins": bins_out}


def find_operating_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Calibre 3 seuils cliniques sur Val : `youden`, `sens90` (Sens >= 90 %), `spec90` (Spec >= 90 %)."""
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if len(np.unique(yt)) < 2:
        return {"youden": 0.5, "sens90": 0.3, "spec90": 0.7}

    fpr, tpr, thr = roc_curve(yt, yp)
    # Filtrer les seuils infinis éventuels
    finite = np.isfinite(thr)
    fpr, tpr, thr = fpr[finite], tpr[finite], thr[finite]
    if len(thr) == 0:
        return {"youden": 0.5, "sens90": 0.3, "spec90": 0.7}

    spec = 1.0 - fpr
    youden_idx = int(np.argmax(tpr + spec - 1.0))
    tau_youden = float(thr[youden_idx])

    # Seuil le plus élevé atteignant Sens >= 0.90 (maximise la spécificité à Sens >= 90 %)
    mask_s90 = tpr >= 0.90
    if np.any(mask_s90):
        cand_s90 = np.where(mask_s90)[0]
        best_s90 = cand_s90[int(np.argmax(spec[cand_s90]))]
        tau_sens90 = float(thr[best_s90])
    else:
        tau_sens90 = float(thr[int(np.argmax(tpr))])

    # Seuil le plus bas atteignant Spec >= 0.90 (maximise la sensibilité à Spec >= 90 %)
    mask_sp90 = spec >= 0.90
    if np.any(mask_sp90):
        cand_sp90 = np.where(mask_sp90)[0]
        best_sp90 = cand_sp90[int(np.argmax(tpr[cand_sp90]))]
        tau_spec90 = float(thr[best_sp90])
    else:
        tau_spec90 = float(thr[int(np.argmax(spec))])

    return {
        "youden": round(float(np.clip(tau_youden, 1e-5, 1.0 - 1e-5)), 5),
        "sens90": round(float(np.clip(tau_sens90, 1e-5, 1.0 - 1e-5)), 5),
        "spec90": round(float(np.clip(tau_spec90, 1e-5, 1.0 - 1e-5)), 5),
    }


def compute_confusion_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Calcule la matrice de confusion et l'ensemble des métriques binaires à un seuil donné."""
    yt = np.asarray(y_true, dtype=np.int32).reshape(-1)
    yp = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    pred = (yp >= float(threshold)).astype(np.int32)
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    ppv = tp / max(tp + fp, 1)
    npv = tn / max(tn + fn, 1)
    f1 = (2.0 * ppv * sens) / max(ppv + sens, 1e-12)
    bal_acc = 0.5 * (sens + spec)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    mcc = float(matthews_corrcoef(yt, pred)) if len(np.unique(pred)) > 1 and len(np.unique(yt)) > 1 else 0.0

    return {
        "threshold": round(float(threshold), 5),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "ppv": round(float(ppv), 4),
        "npv": round(float(npv), 4),
        "f1": round(float(f1), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "accuracy": round(float(acc), 4),
        "mcc": round(float(mcc), 4),
        "fpr": round(float(1.0 - spec), 4),
    }


def evaluate_predictions_comprehensive(
    records_df: pd.DataFrame,
    temperature: Optional[float] = None,
    fixed_thresholds: Optional[Mapping[str, float]] = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Évalue un DataFrame de prédictions 4-vues et retourne `(metrics_dict, calibrated_df)`.

    Colonnes attendues dans `records_df` :
    `acc_anon, cohort_role, y_exam, y_left, y_right, logit_exam, logit_left, logit_right`
    (+ optionnelles : `tissueden_clean, histology, primary_morphology, manufacturer, age_at_study`).
    """
    df = records_df.copy().reset_index(drop=True)
    main_mask = df["cohort_role"].astype(str) != "interval_stress_test"
    df_main = df[main_mask].copy()
    df_int = df[~main_mask].copy()

    # 1. Calibration Temperature Scaling (ajustée sur Val, figée sur Test)
    temp = float(temperature) if (temperature is not None and float(temperature) > 0) else fit_temperature_scaling(
        df_main["logit_exam"].to_numpy(), df_main["y_exam"].to_numpy()
    )
    df["prob_exam"] = _sigmoid(df["logit_exam"].to_numpy() / temp)
    df["prob_left"] = _sigmoid(df["logit_left"].to_numpy() / temp)
    df["prob_right"] = _sigmoid(df["logit_right"].to_numpy() / temp)

    df_main = df[main_mask].copy()
    df_int = df[~main_mask].copy()

    y_main = df_main["y_exam"].to_numpy(dtype=np.int32)
    p_main = df_main["prob_exam"].to_numpy(dtype=np.float64)

    # 2. Seuils opératoires (calibrés sur Val ou figés depuis Val pour Test)
    thresholds = (
        {k: float(v) for k, v in fixed_thresholds.items()}
        if fixed_thresholds is not None
        else find_operating_thresholds(y_main, p_main)
    )

    # 3. Métriques examen globales
    roc_global = bootstrap_auroc_ci(y_main, p_main, n_boot=n_boot, seed=seed)
    auprc_global = round(float(average_precision_score(y_main, p_main)), 4) if len(np.unique(y_main)) > 1 else None
    calib = compute_calibration_metrics(y_main, p_main, n_bins=10)
    op_points = {name: compute_confusion_metrics(y_main, p_main, tau) for name, tau in thresholds.items()}

    # 4. Sous-tâches cliniques (Cancer vs Sains 1 an, Cancer vs Faux rappels/Biopsies bénignes)
    sub_h = df_main[df_main["cohort_role"].isin(["positive_t0", "positive_interval_1yr", "neg_healthy_1yr"])]
    roc_vs_healthy = bootstrap_auroc_ci(sub_h["y_exam"].to_numpy(), sub_h["prob_exam"].to_numpy(), n_boot=n_boot, seed=seed + 1)
    auprc_vs_healthy = (
        round(float(average_precision_score(sub_h["y_exam"].to_numpy(), sub_h["prob_exam"].to_numpy())), 4)
        if len(np.unique(sub_h["y_exam"])) > 1
        else None
    )

    sub_hard = df_main[df_main["cohort_role"].isin(["positive_t0", "positive_interval_1yr", "neg_false_recall", "neg_benign_biopsy"])]
    roc_vs_hard = bootstrap_auroc_ci(sub_hard["y_exam"].to_numpy(), sub_hard["prob_exam"].to_numpy(), n_boot=n_boot, seed=seed + 2)
    auprc_vs_hard = (
        round(float(average_precision_score(sub_hard["y_exam"].to_numpy(), sub_hard["prob_exam"].to_numpy())), 4)
        if len(np.unique(sub_hard["y_exam"])) > 1
        else None
    )

    # 5. Niveau sein (2 * N seins L & R)
    y_br = np.concatenate([df_main["y_left"].to_numpy(dtype=np.int32), df_main["y_right"].to_numpy(dtype=np.int32)])
    p_br = np.concatenate([df_main["prob_left"].to_numpy(dtype=np.float64), df_main["prob_right"].to_numpy(dtype=np.float64)])
    roc_breast = bootstrap_auroc_ci(y_br, p_br, n_boot=n_boot, seed=seed + 3)
    auprc_breast = round(float(average_precision_score(y_br, p_br)), 4) if len(np.unique(y_br)) > 1 else None

    # 6. Lateralization Accuracy sur cancers strictement unilatéraux (annule âge & constructeur)
    unilat = df_main[df_main["y_left"] != df_main["y_right"]].copy()
    if len(unilat) > 0:
        cancer_is_left = unilat["y_left"].to_numpy() == 1
        l_logit = unilat["logit_left"].to_numpy(dtype=np.float64)
        r_logit = unilat["logit_right"].to_numpy(dtype=np.float64)
        margin = np.where(cancer_is_left, l_logit - r_logit, r_logit - l_logit)
        lat_acc = float((margin > 0.0).mean())
        lat_res = {
            "n_unilateral_cancers": int(len(unilat)),
            "lateralization_accuracy": round(lat_acc, 4),
            "mean_logit_margin": round(float(margin.mean()), 4),
            "median_logit_margin": round(float(np.median(margin)), 4),
        }
    else:
        lat_res = {
            "n_unilateral_cancers": 0,
            "lateralization_accuracy": None,
            "mean_logit_margin": None,
            "median_logit_margin": None,
        }

    # 7. Audits par sous-groupes (Densité, Histologie, Morphologie, Constructeur, Âge)
    subgroups: Dict[str, Any] = {}
    if "tissueden_clean" in df_main.columns:
        den_res = {}
        for grp_name, vals in [("Fatty_AB", [1, 2]), ("Dense_CD", [3, 4])]:
            s = df_main[df_main["tissueden_clean"].isin(vals)]
            den_res[grp_name] = bootstrap_auroc_ci(s["y_exam"].to_numpy(), s["prob_exam"].to_numpy(), n_boot=min(300, n_boot), seed=seed)
        subgroups["density"] = den_res

    if "manufacturer" in df_main.columns:
        vend_res = {}
        for grp_name, cond in [
            ("Hologic", df_main["manufacturer"].astype(str).str.upper().str.contains("HOLOGIC")),
            ("Non_Hologic", ~df_main["manufacturer"].astype(str).str.upper().str.contains("HOLOGIC")),
        ]:
            s = df_main[cond]
            vend_res[grp_name] = bootstrap_auroc_ci(s["y_exam"].to_numpy(), s["prob_exam"].to_numpy(), n_boot=min(300, n_boot), seed=seed)
        subgroups["manufacturer"] = vend_res

    if "age_at_study" in df_main.columns and df_main["age_at_study"].notna().any():
        age_res = {}
        ages = pd.to_numeric(df_main["age_at_study"], errors="coerce")
        for grp_name, cond in [("<55", ages < 55), ("55_65", (ages >= 55) & (ages <= 65)), (">65", ages > 65)]:
            s = df_main[cond]
            age_res[grp_name] = bootstrap_auroc_ci(s["y_exam"].to_numpy(), s["prob_exam"].to_numpy(), n_boot=min(300, n_boot), seed=seed)
        subgroups["age_group"] = age_res

    # Sensibilité par histologie & morphologie parmi les positifs (au seuil Youden et Sens90)
    pos_df = df_main[df_main["y_exam"] == 1]
    neg_df = df_main[df_main["y_exam"] == 0]
    for col_name in ("histology", "primary_morphology"):
        if col_name in df_main.columns and len(pos_df) > 0:
            grp_out = {}
            for val, sp in pos_df.groupby(col_name):
                comb = pd.concat([sp, neg_df], ignore_index=True)
                auc_v = float(roc_auc_score(comb["y_exam"], comb["prob_exam"])) if len(neg_df) > 0 else None
                grp_out[str(val)] = {
                    "n_pos": int(len(sp)),
                    "auroc_vs_all_neg": round(auc_v, 4) if auc_v is not None else None,
                    "sens_at_youden": round(float((sp["prob_exam"] >= thresholds["youden"]).mean()), 4),
                    "sens_at_sens90": round(float((sp["prob_exam"] >= thresholds["sens90"]).mean()), 4),
                }
            subgroups[col_name] = grp_out

    # 8. Stress-test cancers d'intervalle 1 an
    if len(df_int) > 0:
        int_p = df_int["prob_exam"].to_numpy(dtype=np.float64)
        comb_int = pd.concat([df_int, neg_df], ignore_index=True)
        int_auc = float(roc_auc_score(comb_int["y_exam"], comb_int["prob_exam"])) if len(neg_df) > 0 else None
        interval_res = {
            "n_interval_cancers": int(len(df_int)),
            "auroc_vs_neg": round(int_auc, 4) if int_auc is not None else None,
            "mean_prob": round(float(int_p.mean()), 4),
            "sens_at_youden": round(float((int_p >= thresholds["youden"]).mean()), 4),
            "sens_at_sens90": round(float((int_p >= thresholds["sens90"]).mean()), 4),
            "sens_at_spec90": round(float((int_p >= thresholds["spec90"]).mean()), 4),
        }
    else:
        interval_res = {"n_interval_cancers": 0}

    # 9. Diagnostics v2 & Post-traitement (rétro-compatibles : calculés si colonnes par vue présentes)
    v2_diag: Dict[str, Any] = {}
    view_cols = ("logit_L_CC", "logit_R_CC", "logit_L_MLO", "logit_R_MLO")
    if all(c in df_main.columns for c in view_cols) and len(np.unique(y_main)) > 1:
        l_cc = df_main["logit_L_CC"].to_numpy(dtype=np.float64)
        r_cc = df_main["logit_R_CC"].to_numpy(dtype=np.float64)
        l_mlo = df_main["logit_L_MLO"].to_numpy(dtype=np.float64)
        r_mlo = df_main["logit_R_MLO"].to_numpy(dtype=np.float64)

        def _lse2(a: np.ndarray, b: np.ndarray, tau: float = 2.0) -> np.ndarray:
            m = np.maximum(a, b)
            return m + (np.log(np.exp(tau * (a - m)) + np.exp(tau * (b - m))) - math.log(2.0)) / tau

        s_cc = np.maximum(l_cc, r_cc)
        s_mlo = np.maximum(l_mlo, r_mlo)
        s_mean = np.maximum(0.5 * (l_cc + l_mlo), 0.5 * (r_cc + r_mlo))
        s_max = np.maximum(s_cc, s_mlo)
        s_lse = np.maximum(_lse2(l_cc, l_mlo, 2.0), _lse2(r_cc, r_mlo, 2.0))
        v2_diag["view_postproc_ablation"] = {
            "auroc_cc_only": round(float(roc_auc_score(y_main, s_cc)), 4),
            "auroc_mlo_only": round(float(roc_auc_score(y_main, s_mlo)), 4),
            "auroc_mean_views": round(float(roc_auc_score(y_main, s_mean)), 4),
            "auroc_max_views": round(float(roc_auc_score(y_main, s_max)), 4),
            "auroc_lse_views": round(float(roc_auc_score(y_main, s_lse)), 4),
        }

    if {"delta_dpnl_L_dm", "delta_dpnl_R_dm"}.issubset(df_main.columns):
        neg_m = df_main[df_main["y_exam"] == 0]
        unil_m = df_main[df_main["y_left"] != df_main["y_right"]]
        conc_audit: Dict[str, Any] = {}
        if len(unil_m) > 0:
            is_l = unil_m["y_left"].to_numpy() == 1
            dl = unil_m["delta_dpnl_L_dm"].to_numpy(dtype=np.float64) * 100.0
            dr = unil_m["delta_dpnl_R_dm"].to_numpy(dtype=np.float64) * 100.0
            conc_audit["median_delta_dpnl_mm_pos_ipsi"] = round(float(np.median(np.where(is_l, dl, dr))), 2)
            conc_audit["median_delta_dpnl_mm_pos_contra"] = round(float(np.median(np.where(is_l, dr, dl))), 2)
            if {"conc_bonus_L", "conc_bonus_R"}.issubset(df_main.columns):
                bl = unil_m["conc_bonus_L"].to_numpy(dtype=np.float64)
                br = unil_m["conc_bonus_R"].to_numpy(dtype=np.float64)
                conc_audit["mean_conc_bonus_pos_ipsi"] = round(float(np.mean(np.where(is_l, bl, br))), 4)
        if len(neg_m) > 0:
            dn = np.concatenate([
                neg_m["delta_dpnl_L_dm"].to_numpy(dtype=np.float64),
                neg_m["delta_dpnl_R_dm"].to_numpy(dtype=np.float64),
            ]) * 100.0
            conc_audit["median_delta_dpnl_mm_neg"] = round(float(np.median(dn)), 2)
            if {"conc_bonus_L", "conc_bonus_R"}.issubset(df_main.columns):
                bn = np.concatenate([
                    neg_m["conc_bonus_L"].to_numpy(dtype=np.float64),
                    neg_m["conc_bonus_R"].to_numpy(dtype=np.float64),
                ])
                conc_audit["mean_conc_bonus_neg"] = round(float(np.mean(bn)), 4)
        v2_diag["concordance_3d_audit"] = conc_audit

    pnull_cols = ("p_null_L_CC", "p_null_R_CC", "p_null_L_MLO", "p_null_R_MLO")
    if all(c in df_main.columns for c in pnull_cols):
        neg_m = df_main[df_main["y_exam"] == 0]
        unil_m = df_main[df_main["y_left"] != df_main["y_right"]]
        null_audit: Dict[str, Any] = {}
        if len(unil_m) > 0:
            is_l = unil_m["y_left"].to_numpy() == 1
            pl = 0.5 * (unil_m["p_null_L_CC"].to_numpy(dtype=np.float64) + unil_m["p_null_L_MLO"].to_numpy(dtype=np.float64))
            pr = 0.5 * (unil_m["p_null_R_CC"].to_numpy(dtype=np.float64) + unil_m["p_null_R_MLO"].to_numpy(dtype=np.float64))
            null_audit["mean_p_null_pos_ipsi"] = round(float(np.mean(np.where(is_l, pl, pr))), 5)
            null_audit["mean_p_null_pos_contra"] = round(float(np.mean(np.where(is_l, pr, pl))), 5)
        if len(neg_m) > 0:
            pn = np.concatenate([neg_m[c].to_numpy(dtype=np.float64) for c in pnull_cols])
            null_audit["mean_p_null_neg"] = round(float(np.mean(pn)), 5)
        v2_diag["null_token_audit"] = null_audit

    metrics: Dict[str, Any] = {
        "calibration": {
            "temperature": round(temp, 5),
            "brier": calib["brier"],
            "ece": calib["ece"],
            "bins": calib["bins"],
        },
        "thresholds": thresholds,
        "exam_global": {**roc_global, "auprc": auprc_global},
        "exam_vs_healthy_1yr": {**roc_vs_healthy, "auprc": auprc_vs_healthy},
        "exam_vs_hard_neg": {**roc_vs_hard, "auprc": auprc_vs_hard},
        "breast_level": {**roc_breast, "auprc": auprc_breast},
        "lateralization": lat_res,
        "operating_points": op_points,
        "subgroups": subgroups,
        "interval_stress_test": interval_res,
        "v2_diagnostics": v2_diag,
    }
    return metrics, df


# ==============================================================================
# PLANCHES 300 DPI (ROC/PR/CALIBRATION, MATRICES DE CONFUSION, SCORES, HEATMAPS)
# ==============================================================================
def plot_roc_pr_calibration_300dpi(
    calib_df: pd.DataFrame,
    metrics: Mapping[str, Any],
    out_path: str | Path,
    title_prefix: str = "",
) -> Path:
    """Planche 3 panneaux 300 DPI : ROC (3 cohortes), Precision-Recall, Reliability Diagram."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_m = calib_df[calib_df["cohort_role"].astype(str) != "interval_stress_test"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=300)

    # Panneau 1 : ROC superposées
    ax = axes[0]
    curves = [
        ("Global (75/25)", df_m, "#1f77b4", metrics["exam_global"]),
        ("vs Sains 1 an (N/B)", df_m[df_m["cohort_role"].isin(["positive_t0", "positive_interval_1yr", "neg_healthy_1yr"])], "#2ca02c", metrics["exam_vs_healthy_1yr"]),
        ("vs Faux rappels (A)", df_m[df_m["cohort_role"].isin(["positive_t0", "positive_interval_1yr", "neg_false_recall", "neg_benign_biopsy"])], "#d62728", metrics["exam_vs_hard_neg"]),
    ]
    for lbl, sub, color, mdoc in curves:
        yt = sub["y_exam"].to_numpy()
        yp = sub["prob_exam"].to_numpy()
        if len(np.unique(yt)) >= 2:
            fpr, tpr, _ = roc_curve(yt, yp)
            auc_s = f"{mdoc['auroc']:.3f} [{mdoc['ci_low']:.3f}-{mdoc['ci_high']:.3f}]" if mdoc.get("auroc") is not None else "N/A"
            ax.plot(fpr, tpr, lw=2.0, color=color, label=f"{lbl}: {auc_s}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.0)
    ax.set_xlabel("Taux de Faux Positifs (1 - Spécificité)")
    ax.set_ylabel("Sensibilité (Recall)")
    ax.set_title("Courbes ROC (AUROC + IC 95 %)")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panneau 2 : Precision-Recall
    ax = axes[1]
    yt_all = df_m["y_exam"].to_numpy()
    yp_all = df_m["prob_exam"].to_numpy()
    if len(np.unique(yt_all)) >= 2:
        prec, rec, _ = precision_recall_curve(yt_all, yp_all)
        ap = metrics["exam_global"].get("auprc")
        ax.plot(rec, prec, lw=2.0, color="#1f77b4", label=f"AUPRC = {ap:.3f}" if ap is not None else "PR")
        ax.axhline(float(yt_all.mean()), ls="--", color="gray", lw=1.0, label=f"Prévalence = {yt_all.mean():.3f}")
    ax.set_xlabel("Sensibilité (Recall)")
    ax.set_ylabel("Précision (PPV)")
    ax.set_title("Courbe Precision-Recall")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(alpha=0.3)

    # Panneau 3 : Calibration (Reliability Diagram)
    ax = axes[2]
    bins = metrics.get("calibration", {}).get("bins", [])
    if bins:
        xs = [b["mean_pred"] for b in bins]
        ys = [b["obs_rate"] for b in bins]
        ax.plot(xs, ys, "o-", lw=2.0, color="#9467bd", label=f"T={metrics['calibration']['temperature']:.2f} | Brier={metrics['calibration']['brier']:.4f} | ECE={metrics['calibration']['ece']:.4f}")
    ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.0, label="Calibration parfaite")
    ax.set_xlabel("Probabilité prédite calibrée")
    ax.set_ylabel("Taux observé de cancer")
    ax.set_title("Calibration (Temperature Scaling)")
    ax.legend(loc="upper left", fontsize=8.0)
    ax.grid(alpha=0.3)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_confusion_matrices_300dpi(
    metrics: Mapping[str, Any],
    out_path: str | Path,
    title_prefix: str = "",
) -> Path:
    """Trace les 3 matrices de confusion (Youden, Sens >= 90 %, Spec >= 90 %) avec effectifs bruts et %."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ops = metrics.get("operating_points", {})
    panels = [
        ("youden", "Seuil Youden (J optimal)"),
        ("sens90", "Haute Sensibilité (Sens >= 90 %)"),
        ("spec90", "Haute Spécificité (Spec >= 90 %)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=300)
    for ax, (key, label) in zip(axes, panels):
        m = ops.get(key)
        if not m:
            ax.axis("off")
            continue
        mat = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.int64)
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1)
        mat_pct = 100.0 * mat / row_sums

        im = ax.imshow(mat_pct, cmap="Blues", vmin=0.0, vmax=100.0)
        for i in range(2):
            for j in range(2):
                txt_color = "white" if mat_pct[i, j] > 55.0 else "black"
                ax.text(j, i, f"{mat[i, j]}\n({mat_pct[i, j]:.1f}%)", ha="center", va="center", color=txt_color, fontsize=11, fontweight="bold")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Prédit Nég.", "Prédit Cancer"])
        ax.set_yticklabels(["Vrai Nég.", "Vrai Cancer"])
        ax.set_title(
            f"{label}\nτ={m['threshold']:.3f} | Sens={m['sensitivity']:.1%} | Spec={m['specificity']:.1%}\n"
            f"PPV={m['ppv']:.1%} | NPV={m['npv']:.1%} | F1={m['f1']:.3f} | MCC={m['mcc']:.3f}",
            fontsize=9.0,
        )
    if title_prefix:
        fig.suptitle(title_prefix, fontsize=12, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_score_distributions_300dpi(
    calib_df: pd.DataFrame,
    metrics: Mapping[str, Any],
    out_path: str | Path,
    title_prefix: str = "",
) -> Path:
    """Histogrammes superposés des probabilités calibrées : Cancers vs Faux rappels vs Sains 1 an."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_m = calib_df[calib_df["cohort_role"].astype(str) != "interval_stress_test"]
    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=300)

    groups = [
        ("Sains confirmés 1 an (N/B)", df_m[df_m["cohort_role"] == "neg_healthy_1yr"]["prob_exam"], "#2ca02c"),
        ("Faux rappels / Biopsies bénignes (A)", df_m[df_m["cohort_role"].isin(["neg_false_recall", "neg_benign_biopsy"])]["prob_exam"], "#ff7f0e"),
        ("Cancers prouvés t=0", df_m[df_m["y_exam"] == 1]["prob_exam"], "#d62728"),
    ]
    bins = np.linspace(0.0, 1.0, 26)
    for lbl, s, col in groups:
        if len(s) > 0:
            ax.hist(s.to_numpy(), bins=bins, density=True, alpha=0.45, color=col, edgecolor=col, label=f"{lbl} (n={len(s)})")
    for k, ls in [("sens90", ":"), ("youden", "--"), ("spec90", "-.")]:
        tau = metrics.get("thresholds", {}).get(k)
        if tau is not None:
            ax.axvline(tau, color="black", ls=ls, lw=1.4, label=f"Seuil {k} = {tau:.3f}")
    ax.set_xlabel("Probabilité calibrée de cancer (niveau examen)")
    ax.set_ylabel("Densité")
    ax.set_title(title_prefix or "Distribution des scores par groupe clinique")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves_300dpi(
    history: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    title_prefix: str = "",
) -> Path:
    """Trace les courbes Train/Val Loss, AUROC/AUPRC, Lateralization Acc et LR/GradNorm."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hdf = pd.DataFrame(list(history))
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6), dpi=300)
    if len(hdf) == 0:
        plt.close(fig)
        return out

    ep = hdf["epoch"].to_numpy()
    axes[0].plot(ep, hdf["train_loss"], "o-", label="Train Loss", color="#1f77b4")
    if "val_loss" in hdf.columns:
        axes[0].plot(ep, hdf["val_loss"], "s-", label="Val Loss", color="#d62728")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Évolution de la perte")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "val_auroc" in hdf.columns:
        axes[1].plot(ep, hdf["val_auroc"], "o-", label="Val AUROC global", color="#1f77b4")
    if "val_auroc_hard_neg" in hdf.columns:
        axes[1].plot(ep, hdf["val_auroc_hard_neg"], "s--", label="Val AUROC vs Faux rappels", color="#ff7f0e")
    if "val_auprc" in hdf.columns:
        axes[1].plot(ep, hdf["val_auprc"], "^-", label="Val AUPRC", color="#2ca02c")
    axes[1].set_xlabel("Époque")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Discrimination sur Val")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    if "val_lat_acc" in hdf.columns:
        axes[2].plot(ep, hdf["val_lat_acc"], "o-", label="Lateralization Acc (L/R)", color="#9467bd")
        axes[2].axhline(0.5, ls="--", color="gray", lw=1.0, label="Hasard (50 %)")
    axes[2].set_xlabel("Époque")
    axes[2].set_ylabel("Accuracy")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("Latéralisation intra-patiente (L vs R)")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(alpha=0.3)

    if title_prefix:
        fig.suptitle(title_prefix, fontsize=12, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def extract_asymmetry_regions(
    heatmap: np.ndarray,
    mask: np.ndarray,
    target_hw: Optional[Tuple[int, int]] = None,
    threshold: float = 0.50,
    threshold_mode: str = "prob",
    temperature: float = 1.0,
    scale_lo_hi: Optional[Tuple[float, float]] = None,
    min_area_frac: float = 0.002,
    smooth_sigma: float = 1.0,
) -> Dict[str, Any]:
    """Seuille une carte de dissimilarité `L <-> R` et extrait contours, boîtes `bbox_xyxy` et pics.

    Modes de seuillage supportés (`threshold_mode`) :
    - `"prob"` *(recommandé par défaut)* : probabilité calibrée `sigmoid(heatmap / T) >= threshold`
      (un sein sain négatif ne génère aucun faux contour fantôme).
    - `"logit"` : seuillage direct sur le logit brut (`heatmap >= threshold`).
    - `"relative"` : seuillage dans `[0, 1]` après normalisation par `scale_lo_hi` (idéalement
      partagée sur la paire `(L, R)`) ou percentiles locaux `[5 %, 99.5 %]`.
    """
    hm = np.asarray(heatmap, dtype=np.float32)
    mk = np.asarray(mask, dtype=np.float32)
    th, tw = (int(target_hw[0]), int(target_hw[1])) if target_hw is not None else (int(hm.shape[0]), int(hm.shape[1]))

    hm_rs = cv2.resize(hm, (tw, th), interpolation=cv2.INTER_LINEAR) if hm.shape[:2] != (th, tw) else hm.copy()
    mk_rs = (
        cv2.resize(mk, (tw, th), interpolation=cv2.INTER_NEAREST) > 0.5
        if mk.shape[:2] != (th, tw)
        else (mk > 0.5)
    )

    if float(smooth_sigma) > 0.0 and min(th, tw) >= 8:
        hm_sm = cv2.GaussianBlur(hm_rs, ksize=(0, 0), sigmaX=float(smooth_sigma), borderType=cv2.BORDER_REPLICATE)
    else:
        hm_sm = hm_rs

    mode = str(threshold_mode).lower().strip()
    if mode == "prob":
        t_val = max(float(temperature), 1e-4)
        score_map = _sigmoid(hm_sm / t_val).astype(np.float32)
    elif mode == "logit":
        score_map = hm_sm.astype(np.float32)
    elif mode == "relative":
        if scale_lo_hi is not None:
            lo, hi = float(scale_lo_hi[0]), float(scale_lo_hi[1])
        else:
            valid_vals = hm_sm[mk_rs] if np.any(mk_rs) else hm_sm.reshape(-1)
            lo, hi = np.percentile(valid_vals, [5.0, 99.5]) if len(valid_vals) > 0 else (0.0, 1.0)
        score_map = np.clip((hm_sm - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)
    else:
        raise ValueError(f"threshold_mode inconnu : {threshold_mode!r} (attendu 'prob', 'logit' ou 'relative')")

    binary = (score_map >= float(threshold)) & mk_rs
    breast_px = max(int(mk_rs.sum()), 1)
    min_area_px = max(4, int(round(float(min_area_frac) * breast_px)))

    contours, _ = cv2.findContours(binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: List[Dict[str, Any]] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        # Utiliser le masque rempli exact pour compter pixels et stats internes (fiable même sur petits contours)
        reg_mask = np.zeros((th, tw), dtype=np.uint8)
        cv2.drawContours(reg_mask, [cnt], contourIdx=-1, color=1, thickness=-1)
        pix_mask = (reg_mask > 0) & mk_rs
        area_px = int(pix_mask.sum())
        if max(area_px, int(round(area))) < min_area_px or area_px == 0:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        ys_r, xs_r = np.where(pix_mask)
        vals_r = score_map[ys_r, xs_r]
        logits_r = hm_sm[ys_r, xs_r]
        best_i = int(np.argmax(vals_r))
        peak_val = float(vals_r[best_i])
        tie_mask = vals_r >= (peak_val - 1e-5)
        peak_x = int(round(float(xs_r[tie_mask].mean())))
        peak_y = int(round(float(ys_r[tie_mask].mean())))
        pts_xy = cnt.reshape(-1, 2).astype(np.int32)

        regions.append(
            {
                "contour_xy": pts_xy,
                "bbox_xyxy": [int(x), int(y), int(x + w), int(y + h)],
                "area_px": area_px,
                "area_frac_breast": round(float(area_px) / float(breast_px), 5),
                "peak_score": round(peak_val, 5),
                "mean_score": round(float(vals_r.mean()), 5),
                "peak_logit": round(float(logits_r[best_i]), 5),
                "peak_xy": (peak_x, peak_y),
            }
        )

    regions.sort(key=lambda r: r["peak_score"], reverse=True)
    return {
        "threshold": float(threshold),
        "threshold_mode": mode,
        "temperature": float(temperature),
        "score_map": score_map,
        "binary_mask": binary,
        "regions": regions,
        "n_regions": len(regions),
    }


def _draw_contours_on_axis(
    ax: Any,
    img_hw: Tuple[int, int],
    hmap: np.ndarray,
    mask: np.ndarray,
    thresholds: Sequence[float],
    threshold_mode: str,
    temperature: float,
    scale_lo_hi: Tuple[float, float],
    draw_bboxes: bool = False,
    min_area_frac: float = 0.002,
) -> int:
    """Superpose les iso-contours seuillés (et boîtes englobantes optionnelles) sur un axe matplotlib."""
    from matplotlib.patches import Rectangle

    palette = ("#ffe600", "#00f5ff", "#ff3b30", "#39ff14")
    n_primary = 0
    top_peak_xy: Optional[Tuple[int, int]] = None

    for idx_t, tau in enumerate(sorted(float(t) for t in thresholds)):
        col = palette[idx_t % len(palette)]
        lw = 1.4 + 0.5 * idx_t
        ext = extract_asymmetry_regions(
            heatmap=hmap,
            mask=mask,
            target_hw=img_hw,
            threshold=tau,
            threshold_mode=threshold_mode,
            temperature=temperature,
            scale_lo_hi=scale_lo_hi,
            min_area_frac=min_area_frac,
        )
        if idx_t == 0:
            n_primary = int(ext["n_regions"])
        for reg in ext["regions"]:
            pts = reg["contour_xy"]
            if len(pts) >= 2:
                xs = np.append(pts[:, 0], pts[0, 0])
                ys = np.append(pts[:, 1], pts[0, 1])
                ax.plot(xs, ys, color=col, lw=lw, alpha=0.95)
            if draw_bboxes:
                x1, y1, x2, y2 = reg["bbox_xyxy"]
                ax.add_patch(Rectangle((x1, y1), max(1, x2 - x1), max(1, y2 - y1), fill=False, edgecolor=col, ls="--", lw=1.1))
            if top_peak_xy is None:
                top_peak_xy = reg["peak_xy"]

    if top_peak_xy is not None:
        ax.plot(top_peak_xy[0], top_peak_xy[1], marker="+", color="white", markersize=7.5, markeredgewidth=1.6)
    return n_primary


def plot_bilateral_heatmaps_300dpi(
    vis_samples: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    title_prefix: str = "",
    temperature: float = 1.0,
    contour_thresholds: Sequence[float] = (0.50, 0.75),
    contour_mode: str = "prob",
    draw_bboxes: bool = False,
    min_area_frac: float = 0.002,
) -> Path:
    """Planche qualitative 4 vues (`L_CC, R_CC, L_MLO, R_MLO`) avec heatmaps `L <-> R` et contours seuillés."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = len(vis_samples)
    if n == 0:
        return out

    fig, axes = plt.subplots(n, 4, figsize=(14.0, 3.8 * n), dpi=200)
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    view_order = ("L_CC", "R_CC", "L_MLO", "R_MLO")
    thr_sorted = [float(t) for t in sorted(contour_thresholds)]
    for r_idx, sample in enumerate(vis_samples):
        tag = sample.get("tag", "")
        meta = sample.get("subtitle", "")

        # Échelle COMMUNE par paire bilatérale (L, R) afin que le contraste vrai L <-> R reste visible
        resized_hm: Dict[str, np.ndarray] = {}
        resized_mk: Dict[str, np.ndarray] = {}
        for vkey in view_order:
            img = sample["images"][vkey]
            hmap = sample["heatmaps"][vkey]
            mask = sample["masks"][vkey]
            resized_hm[vkey] = cv2.resize(hmap.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            resized_mk[vkey] = cv2.resize(mask.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5

        pair_scales: Dict[str, Tuple[float, float]] = {}
        for v_l, v_r in (("L_CC", "R_CC"), ("L_MLO", "R_MLO")):
            vals_l = resized_hm[v_l][resized_mk[v_l]] if np.any(resized_mk[v_l]) else resized_hm[v_l].reshape(-1)
            vals_r = resized_hm[v_r][resized_mk[v_r]] if np.any(resized_mk[v_r]) else resized_hm[v_r].reshape(-1)
            both = np.concatenate([vals_l, vals_r]) if (len(vals_l) > 0 or len(vals_r) > 0) else np.array([0.0, 1.0])
            lo, hi = np.percentile(both, [5.0, 99.5])
            pair_scales[v_l] = (float(lo), float(hi))
            pair_scales[v_r] = (float(lo), float(hi))

        for c_idx, vkey in enumerate(view_order):
            ax = axes[r_idx, c_idx]
            img = sample["images"][vkey]  # (H, W) float in [0, 1]
            hm_rs = resized_hm[vkey]
            mk_rs = resized_mk[vkey]
            lo, hi = pair_scales[vkey]
            hm_norm = np.clip((hm_rs - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
            hm_norm = np.where(mk_rs, hm_norm, np.nan)

            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            ax.imshow(hm_norm, cmap="jet", alpha=0.40, vmin=0.0, vmax=1.0)
            n_reg = 0
            if thr_sorted:
                n_reg = _draw_contours_on_axis(
                    ax=ax,
                    img_hw=(int(img.shape[0]), int(img.shape[1])),
                    hmap=sample["heatmaps"][vkey],
                    mask=sample["masks"][vkey],
                    thresholds=thr_sorted,
                    threshold_mode=contour_mode,
                    temperature=temperature,
                    scale_lo_hi=(lo, hi),
                    draw_bboxes=draw_bboxes,
                    min_area_frac=min_area_frac,
                )

            title_c = f"{vkey}" + (f" ({n_reg} ROI)" if n_reg > 0 else "")
            if c_idx == 0:
                title_c = f"[{tag}] {title_c}"
            if c_idx == 1 and meta:
                title_c = f"{title_c} | {meta}"
            ax.set_title(title_c, fontsize=8.5)
            ax.axis("off")

    thr_info = ""
    if thr_sorted:
        thr_lbl = " / ".join(f"{t:.2f}" for t in thr_sorted)
        thr_info = f" | Contours ({contour_mode}, T={temperature:.2f}): {thr_lbl}"
    if title_prefix or thr_info:
        fig.suptitle(f"{title_prefix}{thr_info}".strip(" |"), fontsize=11.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_exam_threshold_contours_300dpi(
    images_4v: Mapping[str, np.ndarray],
    heatmaps_4v: Mapping[str, np.ndarray],
    masks_4v: Mapping[str, np.ndarray],
    out_path: str | Path,
    thresholds: Sequence[float] = (0.35, 0.50, 0.65, 0.80),
    threshold_mode: str = "prob",
    temperature: float = 1.0,
    draw_bboxes: bool = True,
    min_area_frac: float = 0.002,
    title_prefix: str = "",
) -> Dict[str, Any]:
    """Explore plusieurs seuils de contour sur un examen 4 vues (post-traitement & inspection ROI)."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    thrs = [float(t) for t in thresholds]
    view_order = ("L_CC", "R_CC", "L_MLO", "R_MLO")

    resized_hm = {
        vk: cv2.resize(np.asarray(heatmaps_4v[vk], dtype=np.float32), (images_4v[vk].shape[1], images_4v[vk].shape[0]), interpolation=cv2.INTER_LINEAR)
        for vk in view_order
    }
    resized_mk = {
        vk: cv2.resize(np.asarray(masks_4v[vk], dtype=np.float32), (images_4v[vk].shape[1], images_4v[vk].shape[0]), interpolation=cv2.INTER_NEAREST) > 0.5
        for vk in view_order
    }
    pair_scales: Dict[str, Tuple[float, float]] = {}
    for v_l, v_r in (("L_CC", "R_CC"), ("L_MLO", "R_MLO")):
        vals_l = resized_hm[v_l][resized_mk[v_l]] if np.any(resized_mk[v_l]) else resized_hm[v_l].reshape(-1)
        vals_r = resized_hm[v_r][resized_mk[v_r]] if np.any(resized_mk[v_r]) else resized_hm[v_r].reshape(-1)
        both = np.concatenate([vals_l, vals_r]) if (len(vals_l) > 0 or len(vals_r) > 0) else np.array([0.0, 1.0])
        lo, hi = np.percentile(both, [5.0, 99.5])
        pair_scales[v_l] = (float(lo), float(hi))
        pair_scales[v_r] = (float(lo), float(hi))

    fig, axes = plt.subplots(len(thrs), 4, figsize=(14.0, 3.6 * len(thrs)), dpi=200)
    if len(thrs) == 1:
        axes = np.expand_dims(axes, axis=0)

    summary_by_thr: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for r_idx, tau in enumerate(thrs):
        thr_key = f"{tau:.2f}"
        summary_by_thr[thr_key] = {}
        for c_idx, vkey in enumerate(view_order):
            ax = axes[r_idx, c_idx]
            img = np.asarray(images_4v[vkey], dtype=np.float32)
            lo, hi = pair_scales[vkey]
            hm_norm = np.clip((resized_hm[vkey] - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
            hm_norm = np.where(resized_mk[vkey], hm_norm, np.nan)

            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            ax.imshow(hm_norm, cmap="jet", alpha=0.36, vmin=0.0, vmax=1.0)
            ext = extract_asymmetry_regions(
                heatmap=heatmaps_4v[vkey],
                mask=masks_4v[vkey],
                target_hw=(int(img.shape[0]), int(img.shape[1])),
                threshold=tau,
                threshold_mode=threshold_mode,
                temperature=temperature,
                scale_lo_hi=(lo, hi),
                min_area_frac=min_area_frac,
            )
            _draw_contours_on_axis(
                ax=ax,
                img_hw=(int(img.shape[0]), int(img.shape[1])),
                hmap=heatmaps_4v[vkey],
                mask=masks_4v[vkey],
                thresholds=(tau,),
                threshold_mode=threshold_mode,
                temperature=temperature,
                scale_lo_hi=(lo, hi),
                draw_bboxes=draw_bboxes,
                min_area_frac=min_area_frac,
            )
            summary_by_thr[thr_key][vkey] = [
                {k: v for k, v in reg.items() if k != "contour_xy"} for reg in ext["regions"]
            ]
            lbl = f"{vkey} | {ext['n_regions']} ROI"
            if c_idx == 0:
                lbl = f"[τ={tau:.2f} ({threshold_mode})] {lbl}"
            ax.set_title(lbl, fontsize=8.5)
            ax.axis("off")

    if title_prefix:
        fig.suptitle(f"{title_prefix} — Balayage des seuils de contour ({threshold_mode}, T={temperature:.2f})", fontsize=11.5, fontweight="bold", y=1.005)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"out_path": str(out), "regions_by_threshold": summary_by_thr}


def compare_runs_table(run_dirs: Mapping[str, str | Path]) -> pd.DataFrame:
    """Charge `val_metrics.json` de chaque run disponible et retourne un tableau d'ablation comparatif."""
    rows: List[Dict[str, Any]] = []
    for run_name, rdir in run_dirs.items():
        mp = Path(rdir) / "val_metrics.json"
        if not mp.is_file():
            continue
        with open(mp, "r", encoding="utf-8") as f:
            m = json.load(f)
        youd = m.get("operating_points", {}).get("youden", {})
        s90 = m.get("operating_points", {}).get("sens90", {})
        rows.append(
            {
                "run": run_name,
                "AUROC_global": m.get("exam_global", {}).get("auroc"),
                "AUROC_vs_Sains": m.get("exam_vs_healthy_1yr", {}).get("auroc"),
                "AUROC_vs_FauxRappels": m.get("exam_vs_hard_neg", {}).get("auroc"),
                "AUROC_sein": m.get("breast_level", {}).get("auroc"),
                "AUPRC": m.get("exam_global", {}).get("auprc"),
                "Lat_Acc": m.get("lateralization", {}).get("lateralization_accuracy"),
                "F1_Youden": youd.get("f1"),
                "MCC_Youden": youd.get("mcc"),
                "Spec_at_Sens90": s90.get("specificity"),
                "Brier": m.get("calibration", {}).get("brier"),
                "ECE": m.get("calibration", {}).get("ece"),
            }
        )
    return pd.DataFrame(rows)
