"""Diagnostic Causal `SymRoI-XAttn`, Calibration Val-only & Évaluation Finale Verrouillée Test Vierge (CLAIM).

Protocole strict en 2 phases post-entraînement :
1. `run_val_causal_and_calibration(cfg_dict)` (Val uniquement — Test Vierge 100 % scellé) :
   - compare `model_best.pth` vs `model_final.pth` sur Val ;
   - exécute le test causal 3 conditions (`Bridge ON` vs `Bridge OFF` vs `Shuffled Companion`) ;
   - mesure `|Δlogit|`, l'AUROC de `Δlogit` (boîtes GT vs fond) et le taux d'appariement `CC <-> MLO` ;
   - émet un verdict d'architecte actionnable avant de consommer le Test Vierge ;
   - balaie `alpha_scale ∈ {0.5, 0.75, 1.0, 1.25}` (garde != 1.0 uniquement si gain Val >= +0.3 pt)
     et `NMS_THRESH_TEST ∈ {0.25, 0.30, 0.35, 0.40, 0.45}` sur CPU ;
   - verrouille seuils globaux `tau_Val`, seuils adaptatifs densité (`A/B` vs `C/D`) et Platt scaling
     dans `rapports/sym_roi_xattn_val_locked_config.json`.
2. `run_locked_test_vierge_eval(cfg_dict)` (1 seule passe officielle Test Vierge) :
   - recharge `sym_roi_xattn_val_locked_config.json` ;
   - applique exactement checkpoint + `alpha_scale` + `nms_thresh` + seuils verrouillés ;
   - exporte `sym_roi_xattn_test_summary.json`, prédictions et tous les CSV d'audit CLAIM.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.build_4view_manifest import collect_ipsilateral_pairs
from src.evaluation.clinical_froc import (
    compute_ap_and_froc,
    evaluate_at_fixed_threshold,
)


def _box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    aa = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    ab = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    return (inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-6)).astype(np.float32)
from src.multiview_4v.roi_xattn import (
    SiameseRoIXAttnDetector,
    accumulate_correspondence_pair,
    summarize_correspondence,
)


# ==============================================================================
# 1. UTILITAIRES PURS (NMS CPU, SHUFFLE CAUSAL, AUROC ROI, PLATT & DENSITÉ)
# ==============================================================================
def set_detector_nms_thresh(
    model: SiameseRoIXAttnDetector,
    nms_thresh: float,
    topk_per_image: Optional[int] = None,
) -> List[Tuple[Any, float, Optional[int]]]:
    """Met à jour `test_nms_thresh` (et optionnellement `test_topk_per_image`) sur tous les prédicteurs RoI."""
    prev: List[Tuple[Any, float, Optional[int]]] = []
    roi_heads = getattr(model.base_detector, "roi_heads", None)
    if roi_heads is None:
        return prev
    bp = getattr(roi_heads, "box_predictor", None)
    preds = list(bp) if isinstance(bp, (list, tuple, torch.nn.ModuleList)) else ([bp] if bp is not None else [])
    for p in preds:
        if hasattr(p, "test_nms_thresh"):
            old_nms = float(p.test_nms_thresh)
            old_topk = int(p.test_topk_per_image) if (topk_per_image is not None and hasattr(p, "test_topk_per_image")) else None
            prev.append((p, old_nms, old_topk))
            p.test_nms_thresh = float(nms_thresh)
            if topk_per_image is not None and hasattr(p, "test_topk_per_image"):
                p.test_topk_per_image = int(topk_per_image)
    return prev


def restore_detector_nms_thresh(prev: Sequence[Tuple[Any, ...]]) -> None:
    for item in prev:
        p, old_v = item[0], item[1]
        p.test_nms_thresh = float(old_v)
        if len(item) >= 3 and item[2] is not None and hasattr(p, "test_topk_per_image"):
            p.test_topk_per_image = int(item[2])


def _nms_xyxy_np(boxes: np.ndarray, scores: np.ndarray, iou_thr: float, max_dets: int = 100) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores, kind="mergesort")
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep: List[int] = []
    while order.size > 0 and len(keep) < max_dets:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        iou = inter / union
        order = rest[iou <= float(iou_thr)]
    return np.asarray(keep, dtype=np.int64)


def apply_nms_to_preds(
    preds_by_id: Dict[int, Dict[str, Any]],
    nms_thresh: float,
    score_thresh: float = 0.01,
    max_dets: int = 100,
) -> Dict[int, Dict[str, Any]]:
    """Applique NMS sur CPU à un dictionnaire `{image_id: {boxes, scores}}`."""
    out: Dict[int, Dict[str, Any]] = {}
    for iid, pr in preds_by_id.items():
        b = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
        s = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
        m = s >= float(score_thresh)
        b, s = b[m], s[m]
        if len(b) == 0:
            out[int(iid)] = {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
            continue
        keep = _nms_xyxy_np(b, s, iou_thr=float(nms_thresh), max_dets=int(max_dets))
        out[int(iid)] = {"boxes": b[keep], "scores": s[keep]}
    return out


def make_shuffled_companion_pairs(pairs: Sequence[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
    """Construit des paires de contrôle causal où chaque vue supervisée appariée reçoit une vue
    orthogonale (`CC <-> MLO`) de **même latéralité (`L/R`)** issue d'une **autre patiente** (`empi_anon` différent, `supervise=False`).

    Préserve strictement 100 % des `image_id` `supervise=True` (invariant 1:1 exact).
    """
    rng = random.Random(int(seed))
    pool_by_view: Dict[str, List[Tuple[str, str, Dict[str, Any]]]] = {"CC": [], "MLO": []}
    for p in pairs:
        empi = str(p.get("empi_anon", ""))
        p_side = str(p.get("side", "")).strip().upper()
        for k in ("view_a", "view_b"):
            v = p.get(k)
            if isinstance(v, dict):
                cvw = "MLO" if "MLO" in str(v.get("canonical_view", "")).upper() else "CC"
                v_side = str(v.get("side") or p_side).strip().upper()
                pool_by_view[cvw].append((empi, v_side, v))

    def _pick_other(empi_cur: str, target_cview: str, target_side: str) -> Optional[Dict[str, Any]]:
        orth = "MLO" if target_cview == "CC" else "CC"
        cands = [v for e, s, v in pool_by_view[orth] if e != empi_cur and (not target_side or s == target_side)]
        if not cands:
            cands = [v for e, _, v in pool_by_view[orth] if e != empi_cur]
        if not cands:
            cands = [v for _, _, v in pool_by_view[orth]]
        if not cands:
            return None
        chosen = dict(rng.choice(cands))
        chosen["supervise"] = False
        chosen["gt_boxes"] = []
        chosen["gt_cancers"] = []
        chosen["gt_subtypes"] = []
        chosen["gt_massshapes"] = []
        return chosen

    shuffled: List[Dict[str, Any]] = []
    for p in pairs:
        empi = str(p.get("empi_anon", ""))
        p_side = str(p.get("side", "")).strip().upper()
        va, vb = p.get("view_a"), p.get("view_b")
        if vb is None:
            shuffled.append(dict(p))
            continue

        sup_a = bool(va and va.get("supervise", False))
        sup_b = bool(vb and vb.get("supervise", False))
        if sup_a:
            cv_a = "MLO" if "MLO" in str(va.get("canonical_view", "")).upper() else "CC"
            sd_a = str(va.get("side") or p_side).strip().upper()
            fake_b = _pick_other(empi, cv_a, sd_a)
            shuffled.append({
                **p,
                "pair_id": f"{p['pair_id']}__shufA",
                "pair_mode": "single_with_companion" if fake_b is not None else "mono_fallback",
                "n_supervised": 1,
                "view_a": dict(va),
                "view_b": fake_b,
            })
        if sup_b:
            cv_b = "MLO" if "MLO" in str(vb.get("canonical_view", "")).upper() else "CC"
            sd_b = str(vb.get("side") or p_side).strip().upper()
            fake_a = _pick_other(empi, cv_b, sd_b)
            shuffled.append({
                **p,
                "pair_id": f"{p['pair_id']}__shufB",
                "pair_mode": "single_with_companion" if fake_a is not None else "mono_fallback",
                "n_supervised": 1,
                "view_a": dict(vb),
                "view_b": fake_a,
            })
    return shuffled


def _rank_auroc_np(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """AUROC exact de Mann–Whitney U en NumPy pur (gestion des ex-aequo par rang moyen)."""
    n_pos = int(pos_scores.size)
    n_neg = int(neg_scores.size)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    all_s = np.concatenate([pos_scores, neg_scores]).astype(np.float64)
    order = np.argsort(all_s, kind="mergesort")
    sorted_s = all_s[order]
    ranks = np.empty_like(sorted_s, dtype=np.float64)
    i = 0
    n_tot = sorted_s.size
    while i < n_tot:
        j = i + 1
        while j < n_tot and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-indexed
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(inv_ranks[:n_pos].sum())
    u_stat = sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)
    return float(u_stat / (n_pos * n_neg))


def compute_roi_delta_s_auroc(
    roi_samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Tuple[int, int]]],
    iou_pos: float = 0.20,
    iou_neg: float = 0.10,
) -> Dict[str, Any]:
    """AUROC de la correction `delta_logit` sur les RoI (`IoU >= 0.20` vs `< 0.10`)."""
    pos_list: List[np.ndarray] = []
    neg_list: List[np.ndarray] = []
    for boxes_rs, ds_arr, has_in_arr, gt_boxes, (nh, nw), (oh, ow) in roi_samples:
        if len(gt_boxes) == 0 or len(boxes_rs) == 0:
            continue
        b_rs = np.asarray(boxes_rs, dtype=np.float32).reshape(-1, 4).copy()
        ds_v = np.asarray(ds_arr, dtype=np.float32).reshape(-1)
        hin = np.asarray(has_in_arr, dtype=bool).reshape(-1)
        if not np.any(hin):
            continue
        b_rs[:, [0, 2]] *= float(ow) / max(float(nw), 1.0)
        b_rs[:, [1, 3]] *= float(oh) / max(float(nh), 1.0)
        g_b = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        max_iou = _box_iou_matrix(b_rs, g_b).max(axis=1)
        pos_m = hin & (max_iou >= float(iou_pos))
        neg_m = hin & (max_iou < float(iou_neg))
        if np.any(pos_m):
            pos_list.append(ds_v[pos_m])
        if np.any(neg_m):
            neg_list.append(ds_v[neg_m])

    if not pos_list or not neg_list:
        return {"auroc": None, "mean_gt": None, "mean_bg": None, "delta_mean": None, "n_gt_rois": 0, "n_bg_rois": 0}
    pos_all = np.concatenate(pos_list)
    neg_all = np.concatenate(neg_list)
    auroc = _rank_auroc_np(pos_all, neg_all)
    m_gt = float(pos_all.mean())
    m_bg = float(neg_all.mean())
    return {
        "auroc": None if math.isnan(auroc) else round(auroc, 4),
        "mean_gt": round(m_gt, 4),
        "mean_bg": round(m_bg, 4),
        "delta_mean": round(m_gt - m_bg, 4),
        "n_gt_rois": int(pos_all.size),
        "n_bg_rois": int(neg_all.size),
    }


def _spearman_corr_np(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    """Corrélation de Spearman en NumPy pur (sans dépendance scipy)."""
    xv = np.asarray(x, dtype=np.float64).reshape(-1)
    yv = np.asarray(y, dtype=np.float64).reshape(-1)
    m = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[m], yv[m]
    if xv.size < 3:
        return None
    if float(np.std(xv)) < 1e-12 or float(np.std(yv)) < 1e-12:
        return None
    rx = np.argsort(np.argsort(xv)).astype(np.float64)
    ry = np.argsort(np.argsort(yv)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return round(float((rx * ry).sum() / denom), 4) if denom > 1e-12 else None


def _summarize_delta_array(vals: np.ndarray, pm_vals: Optional[np.ndarray] = None) -> Dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "n": 0, "mean": None, "std": None,
            "p05": None, "p25": None, "p50": None, "p75": None, "p95": None,
            "frac_pos": None, "frac_neg": None, "spearman_pmatch": None,
        }
    p05, p25, p50, p75, p95 = np.percentile(arr, (5, 25, 50, 75, 95))
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "std": round(float(arr.std()), 4),
        "p05": round(float(p05), 4),
        "p25": round(float(p25), 4),
        "p50": round(float(p50), 4),
        "p75": round(float(p75), 4),
        "p95": round(float(p95), 4),
        "frac_pos": round(float((arr > 0.0).mean()), 4),
        "frac_neg": round(float((arr < 0.0).mean()), 4),
        "spearman_pmatch": _spearman_corr_np(pm_vals, vals) if pm_vals is not None else None,
    }


def summarize_delta_logit_distribution(
    dist_samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Tuple[int, int], Tuple[int, int]]],
    iou_pos: float = 0.20,
    iou_neg: float = 0.10,
    match_thr: float = 0.50,
    return_raw: bool = False,
) -> Dict[str, Any]:
    """Résume la distribution complète de `delta_logit` stratifiée `GT / BG × Match / Null`."""
    all_d, all_p = [], []
    gt_d, gt_p = [], []
    bg_d, bg_p = [], []
    for boxes_rs, ds_arr, pm_arr, has_in_arr, gt_boxes, (nh, nw), (oh, ow) in dist_samples:
        if len(boxes_rs) == 0:
            continue
        ds_v = np.asarray(ds_arr, dtype=np.float32).reshape(-1)
        pm_v = np.asarray(pm_arr, dtype=np.float32).reshape(-1)
        hin = np.asarray(has_in_arr, dtype=bool).reshape(-1)
        n_m = min(len(boxes_rs), len(ds_v), len(pm_v), len(hin))
        if n_m == 0:
            continue
        b_rs = np.asarray(boxes_rs[:n_m], dtype=np.float32).reshape(-1, 4).copy()
        ds_v, pm_v, hin = ds_v[:n_m], pm_v[:n_m], hin[:n_m]
        if not np.any(hin):
            continue
        all_d.append(ds_v[hin])
        all_p.append(pm_v[hin])

        g_b = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
        if len(g_b) == 0:
            bg_d.append(ds_v[hin])
            bg_p.append(pm_v[hin])
            continue
        b_rs[:, [0, 2]] *= float(ow) / max(float(nw), 1.0)
        b_rs[:, [1, 3]] *= float(oh) / max(float(nh), 1.0)
        max_iou = _box_iou_matrix(b_rs, g_b).max(axis=1)
        pos_m = hin & (max_iou >= float(iou_pos))
        neg_m = hin & (max_iou < float(iou_neg))
        if np.any(pos_m):
            gt_d.append(ds_v[pos_m])
            gt_p.append(pm_v[pos_m])
        if np.any(neg_m):
            bg_d.append(ds_v[neg_m])
            bg_p.append(pm_v[neg_m])

    empty_f = np.zeros((0,), dtype=np.float32)
    a_d = np.concatenate(all_d) if all_d else empty_f
    a_p = np.concatenate(all_p) if all_p else empty_f
    g_d = np.concatenate(gt_d) if gt_d else empty_f
    g_p = np.concatenate(gt_p) if gt_p else empty_f
    b_d = np.concatenate(bg_d) if bg_d else empty_f
    b_p = np.concatenate(bg_p) if bg_p else empty_f

    thr = float(match_thr)
    gm = g_p >= thr
    bm = b_p >= thr
    summary = {
        "match_thr": thr,
        "all": _summarize_delta_array(a_d, a_p),
        "gt": _summarize_delta_array(g_d, g_p),
        "bg": _summarize_delta_array(b_d, b_p),
        "gt_matched": _summarize_delta_array(g_d[gm], g_p[gm]),
        "gt_unmatched": _summarize_delta_array(g_d[~gm], g_p[~gm]),
        "bg_matched": _summarize_delta_array(b_d[bm], b_p[bm]),
        "bg_unmatched": _summarize_delta_array(b_d[~bm], b_p[~bm]),
    }
    if return_raw:
        summary["_raw"] = {
            "gt_d": g_d, "gt_p": g_p, "bg_d": b_d, "bg_p": b_p, "match_thr": thr,
        }
    return summary


def plot_delta_logit_distribution_300dpi(
    raw_by_stage: Dict[str, Dict[str, Any]],
    out_path: Union[str, Path],
) -> str:
    """Trace la planche 300 DPI de distribution `delta_logit` (`GT/BG`, 2×2 `Match/Null`, courbe `vs p_match`)."""
    import matplotlib.pyplot as plt

    stages = [k for k in ("s2", "s3") if k in raw_by_stage and (len(raw_by_stage[k]["gt_d"]) > 0 or len(raw_by_stage[k]["bg_d"]) > 0)]
    if not stages:
        return ""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(stages), 3, figsize=(16.5, 4.4 * len(stages)), dpi=150, squeeze=False)
    for row_i, st in enumerate(stages):
        rd = raw_by_stage[st]
        g_d, g_p = rd["gt_d"], rd["gt_p"]
        b_d, b_p = rd["bg_d"], rd["bg_p"]
        thr = float(rd.get("match_thr", 0.50))

        # Panneau 1 : Histogrammes GT vs BG
        ax0 = axes[row_i, 0]
        pooled = np.concatenate([v for v in (g_d, b_d) if v.size > 0])
        lo, hi = np.percentile(pooled, (1, 99)) if pooled.size > 1 else (-1.0, 1.0)
        if abs(hi - lo) < 1e-4:
            lo, hi = lo - 0.1, hi + 0.1
        bins = np.linspace(float(lo), float(hi), 40)
        if b_d.size > 0:
            ax0.hist(b_d, bins=bins, density=True, alpha=0.45, color="#78909c", label=f"BG (n={b_d.size:,}, méd={np.median(b_d):+.3f})")
            ax0.axvline(float(np.median(b_d)), color="#455a64", linestyle="--", lw=1.4)
        if g_d.size > 0:
            ax0.hist(g_d, bins=bins, density=True, alpha=0.55, color="#e53935", label=f"GT (n={g_d.size:,}, méd={np.median(g_d):+.3f})")
            ax0.axvline(float(np.median(g_d)), color="#b71c1c", linestyle="-", lw=1.6)
        ax0.axvline(0.0, color="black", linestyle=":", lw=1.2)
        ax0.set_title(f"[{st.upper()}] Distribution Δlogit : GT vs BG")
        ax0.set_xlabel("delta_logit")
        ax0.set_ylabel("Densité")
        ax0.grid(alpha=0.25)
        ax0.legend(fontsize=7.5)

        # Panneau 2 : Boxplots 2×2 (GT/BG × Match/Null)
        ax1 = axes[row_i, 1]
        gm = g_p >= thr if g_p.size > 0 else np.zeros((0,), dtype=bool)
        bm = b_p >= thr if b_p.size > 0 else np.zeros((0,), dtype=bool)
        groups = [
            ("GT+Match", g_d[gm], "#2e7d32"),
            ("GT+Null", g_d[~gm], "#fb8c00"),
            ("BG+Match", b_d[bm], "#5e35b1"),
            ("BG+Null", b_d[~bm], "#546e7a"),
        ]
        non_empty = [(lbl, vals, col) for lbl, vals, col in groups if vals.size > 0]
        if non_empty:
            bp = ax1.boxplot(
                [vals for _, vals, _ in non_empty],
                tick_labels=[f"{lbl}\n(n={vals.size:,})" for lbl, vals, _ in non_empty],
                showfliers=False,
                patch_artist=True,
                medianprops={"color": "black", "linewidth": 1.6},
            )
            for patch, (_, _, col) in zip(bp["boxes"], non_empty):
                patch.set_facecolor(col)
                patch.set_alpha(0.55)
        ax1.axhline(0.0, color="black", linestyle=":", lw=1.2)
        ax1.set_title(f"[{st.upper()}] Amplification vs Pénalité (p_match ≥ {thr:.2f})")
        ax1.set_ylabel("delta_logit")
        ax1.grid(alpha=0.25, axis="y")

        # Panneau 3 : Courbe moyennée par tranches delta_logit vs p_match
        ax2 = axes[row_i, 2]
        edges = np.linspace(0.0, 1.0, 11)
        for lbl, d_v, p_v, col in (("GT", g_d, g_p, "#e53935"), ("BG", b_d, b_p, "#546e7a")):
            if d_v.size == 0:
                continue
            xs, ys, q25, q75 = [], [], [], []
            for bi in range(len(edges) - 1):
                lo_e, hi_e = edges[bi], edges[bi + 1]
                sel = (p_v >= lo_e) & (p_v <= hi_e if bi == len(edges) - 2 else p_v < hi_e)
                if int(sel.sum()) >= 5:
                    sub = d_v[sel]
                    xs.append(0.5 * (lo_e + hi_e))
                    ys.append(float(np.median(sub)))
                    q25.append(float(np.percentile(sub, 25)))
                    q75.append(float(np.percentile(sub, 75)))
            if xs:
                ax2.plot(xs, ys, "o-", color=col, lw=1.6, label=f"{lbl} (méd ± IQR)")
                ax2.fill_between(xs, q25, q75, color=col, alpha=0.18)
        ax2.axhline(0.0, color="black", linestyle=":", lw=1.2)
        ax2.axvline(thr, color="#757575", linestyle="--", lw=1.0, alpha=0.7)
        ax2.set_title(f"[{st.upper()}] Δlogit en fonction de p_match")
        ax2.set_xlabel("p_match (probabilité d'attention compagne)")
        ax2.set_ylabel("delta_logit (médiane ± IQR)")
        ax2.set_xlim(0.0, 1.0)
        ax2.grid(alpha=0.25)
        ax2.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(out_p)


def _find_tau_for_fppi(preds: List[Dict[str, Any]], tgts: List[Dict[str, Any]], target_fppi: float, iou_froc: float = 0.20) -> Tuple[float, float]:
    """Trouve le seuil exact sur un sous-ensemble atteignant `target_fppi` + la sensibilité réalisée."""
    n_imgs = max(len(tgts), 1)
    n_gt = sum(len(t["boxes"]) for t in tgts)
    records: List[Tuple[float, int]] = []
    for pr, tg in zip(preds, tgts):
        p_boxes = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
        p_scores = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
        g_boxes = np.asarray(tg["boxes"], dtype=np.float32).reshape(-1, 4)
        order = np.argsort(-p_scores)
        matched = np.zeros(len(g_boxes), dtype=bool)
        iou_mat = _box_iou_matrix(p_boxes[order], g_boxes) if (len(order) > 0 and len(g_boxes) > 0) else None
        for rk, idx in enumerate(order):
            sc = float(p_scores[idx])
            is_tp = 0
            if iou_mat is not None:
                best_j = int(np.argmax(iou_mat[rk]))
                if float(iou_mat[rk, best_j]) >= iou_froc and not matched[best_j]:
                    matched[best_j] = True
                    is_tp = 1
            records.append((sc, is_tp))
    if not records:
        return 0.5, 0.0
    records.sort(key=lambda r: -r[0])
    tp_c = fp_c = 0
    best_tau = records[-1][0]
    best_sens = 0.0
    for sc, is_tp in records:
        if is_tp:
            tp_c += 1
        else:
            fp_c += 1
        fppi = fp_c / float(n_imgs)
        sens = tp_c / float(max(n_gt, 1))
        if fppi <= float(target_fppi) + 1e-9:
            best_tau = sc
            best_sens = sens
        else:
            break
    return round(float(best_tau), 4), round(float(best_sens), 4)


def _fit_platt_1d(scores: np.ndarray, labels: np.ndarray) -> Dict[str, Any]:
    """Ajustement Platt `sigmoid(a * logit(s) + b)` en PyTorch pur (déterministe, zéro dépendance sklearn)."""
    n = int(len(scores))
    if n < 20 or labels.sum() < 2 or (n - labels.sum()) < 2:
        return {"a": 1.0, "b": 0.0, "n": n}
    s_clip = np.clip(scores.astype(np.float64), 1e-4, 1.0 - 1e-4)
    x = torch.from_numpy(np.log(s_clip / (1.0 - s_clip))).float()
    y = torch.from_numpy(labels.astype(np.float32))
    a = torch.tensor(1.0, dtype=torch.float32, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.5, max_iter=60, line_search_fn="strong_wolfe")
    bce = torch.nn.BCEWithLogitsLoss()

    def _closure():
        opt.zero_grad()
        loss = bce(a * x + b, y) + 1e-4 * ((a - 1.0) ** 2 + b ** 2)
        loss.backward()
        return loss

    try:
        opt.step(_closure)
        av = float(a.detach().clamp(0.2, 5.0).item())
        bv = float(b.detach().clamp(-5.0, 5.0).item())
    except Exception:
        av, bv = 1.0, 0.0
    return {"a": round(av, 4), "b": round(bv, 4), "n": n}


def apply_platt_by_density(
    preds_by_id: Dict[int, Dict[str, Any]],
    tgts_all: Sequence[Dict[str, Any]],
    platt_params: Dict[str, Dict[str, Any]],
) -> Dict[int, Dict[str, Any]]:
    """Applique la calibration Platt par densité (`A/B` vs `C/D`) aux scores sans toucher aux boîtes."""
    den_by_id = {int(t["image_id"]): int(t.get("tissueden", 2)) for t in tgts_all}
    out: Dict[int, Dict[str, Any]] = {}
    for iid, pr in preds_by_id.items():
        b = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
        s = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
        grp = "dense_cd" if den_by_id.get(int(iid), 2) in (3, 4) else "non_dense_ab"
        pp = platt_params.get(grp, {"a": 1.0, "b": 0.0})
        if len(s) > 0:
            sc = np.clip(s.astype(np.float64), 1e-4, 1.0 - 1e-4)
            z = float(pp["a"]) * np.log(sc / (1.0 - sc)) + float(pp["b"])
            s_cal = (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)
        else:
            s_cal = s.copy()
        out[int(iid)] = {"boxes": b.copy(), "scores": s_cal}
    return out


def apply_density_logit_shift(
    preds_by_id: Dict[int, Dict[str, Any]],
    tgts_all: Sequence[Dict[str, Any]],
    delta_cd: float,
) -> Dict[int, Dict[str, Any]]:
    """Décale en espace logit uniquement les scores des clichés denses `C/D` (`tissueden in (3, 4)`)."""
    d_val = float(delta_cd)
    out: Dict[int, Dict[str, Any]] = {}
    empty = {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
    for t in tgts_all:
        iid = int(t["image_id"])
        pr = preds_by_id.get(iid, empty)
        b = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
        s = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
        if len(s) > 0 and d_val != 0.0 and int(t.get("tissueden", 2)) in (3, 4):
            sc = np.clip(s, 1e-5, 1.0 - 1e-5)
            z = np.log(sc / (1.0 - sc)) + d_val
            s_cal = (1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))).astype(np.float32)
        else:
            s_cal = s.copy()
        out[iid] = {"boxes": b.copy(), "scores": s_cal}
    return out


def fit_density_calibration_val(
    tgts_all: Sequence[Dict[str, Any]],
    preds_by_id: Dict[int, Dict[str, Any]],
    iou_froc: float = 0.20,
    select_froc_weight: float = 0.65,
    select_ap50_weight: float = 0.35,
) -> Dict[str, Any]:
    """Calibre sur `Val` uniquement : ratio optimal `(tau_AB, tau_CD)`, shift logit `δ_CD` et Platt."""
    empty = {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
    ab_t, ab_p, cd_t, cd_p = [], [], [], []
    for t in tgts_all:
        pr = preds_by_id.get(int(t["image_id"]), empty)
        if int(t.get("tissueden", 2)) in (3, 4):
            cd_t.append(t)
            cd_p.append(pr)
        else:
            ab_t.append(t)
            ab_p.append(pr)

    n_tot = max(len(tgts_all), 1)
    w_ab = float(len(ab_t)) / float(n_tot)
    w_cd = float(len(cd_t)) / float(n_tot)
    ratio_grid = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)
    target_budgets = {
        "adaptive_screening_0.5fp": 0.50,
        "adaptive_balanced_1.0fp": 1.00,
        "adaptive_high_recall_1.5fp": 1.50,
    }
    adaptive_modes: Dict[str, Any] = {}
    for mname, target_fppi in target_budgets.items():
        best_obj = -1.0
        best_entry: Dict[str, Any] = {}
        for r in ratio_grid:
            if len(ab_t) > 0 and len(cd_t) > 0:
                fp_ab = float(target_fppi) / max(w_ab + float(r) * w_cd, 1e-6)
                fp_cd = float(r) * fp_ab
            else:
                fp_ab = float(target_fppi)
                fp_cd = float(target_fppi)
            tau_ab, sens_ab = _find_tau_for_fppi(ab_p, ab_t, fp_ab, iou_froc=iou_froc)
            tau_cd, sens_cd = _find_tau_for_fppi(cd_p, cd_t, fp_cd, iou_froc=iou_froc)
            filt_preds = []
            for t in tgts_all:
                pr = preds_by_id.get(int(t["image_id"]), empty)
                tau = tau_cd if int(t.get("tissueden", 2)) in (3, 4) else tau_ab
                b = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
                s = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
                keep = s >= tau
                filt_preds.append({"boxes": b[keep], "scores": s[keep]})
            ev_all = evaluate_at_fixed_threshold(filt_preds, tgts_all, 0.0, iou_froc=iou_froc, cancer_only=False)
            ev_can = evaluate_at_fixed_threshold(filt_preds, tgts_all, 0.0, iou_froc=iou_froc, cancer_only=True)
            l_sens = 0.0 if math.isnan(float(ev_all["sensitivity"])) else float(ev_all["sensitivity"])
            c_sens = 0.0 if math.isnan(float(ev_can["sensitivity"])) else float(ev_can["sensitivity"])
            h_spec_raw = ev_all["healthy_specificity"]
            h_spec = 0.0 if (h_spec_raw is None or math.isnan(float(h_spec_raw))) else float(h_spec_raw)
            obj = 0.50 * l_sens + 0.35 * c_sens + 0.15 * h_spec
            if (not best_entry) or (obj > best_obj):
                best_obj = obj
                best_entry = {
                    "tau_ab": round(float(tau_ab), 4),
                    "tau_cd": round(float(tau_cd), 4),
                    "val_opt_ratio_cd_ab": float(r),
                    "val_target_fppi_ab": round(float(fp_ab), 4),
                    "val_target_fppi_cd": round(float(fp_cd), 4),
                    "val_sens_ab": round(float(sens_ab), 4),
                    "val_sens_cd": round(float(sens_cd), 4),
                    "val_lesion_sens": round(l_sens, 4),
                    "val_cancer_sens": round(c_sens, 4),
                    "val_healthy_spec": round(h_spec, 4),
                }
        adaptive_modes[mname] = best_entry

    # Balayage monotone à 1 scalaire δ_CD (alignement logit des scores C/D vs A/B sur Val)
    preds_raw_list = [preds_by_id.get(int(t["image_id"]), empty) for t in tgts_all]
    m_raw = compute_ap_and_froc(preds_raw_list, tgts_all, iou_ap=0.50, iou_froc=iou_froc, cancer_only=False)
    mc_raw = compute_ap_and_froc(preds_raw_list, tgts_all, iou_ap=0.50, iou_froc=iou_froc, cancer_only=True)
    froc_0 = 0.0 if math.isnan(m_raw["froc_mean"]) else float(m_raw["froc_mean"])
    ap50_0 = 0.0 if math.isnan(m_raw["ap"]) else float(m_raw["ap"])
    can1_0 = 0.0 if math.isnan(mc_raw.get("sens@1.0", float("nan"))) else float(mc_raw["sens@1.0"])
    sel_0 = float(select_froc_weight) * froc_0 + float(select_ap50_weight) * ap50_0

    delta_grid = (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.00, 1.20)
    delta_sweep: Dict[str, Any] = {}
    locked_delta_cd = 0.0
    best_sel = sel_0
    best_can1 = can1_0
    best_froc = froc_0
    for d_cd in delta_grid:
        p_sh_map = apply_density_logit_shift(preds_by_id, tgts_all, d_cd)
        p_sh_list = [p_sh_map.get(int(t["image_id"]), empty) for t in tgts_all]
        ms = compute_ap_and_froc(p_sh_list, tgts_all, iou_ap=0.50, iou_froc=iou_froc, cancer_only=False)
        msc = compute_ap_and_froc(p_sh_list, tgts_all, iou_ap=0.50, iou_froc=iou_froc, cancer_only=True)
        fv = 0.0 if math.isnan(ms["froc_mean"]) else float(ms["froc_mean"])
        av = 0.0 if math.isnan(ms["ap"]) else float(ms["ap"])
        cv = 0.0 if math.isnan(msc.get("sens@1.0", float("nan"))) else float(msc["sens@1.0"])
        sv = float(select_froc_weight) * fv + float(select_ap50_weight) * av
        delta_sweep[f"{d_cd:.2f}"] = {
            "froc_mean": round(fv, 4),
            "ap50": round(av, 4),
            "select_score": round(sv, 4),
            "cancer_sens_1.0fp": round(cv, 4),
        }
        if d_cd == 0.0:
            continue
        if (sv > sel_0 + 0.0005) and (sv > best_sel or (abs(sv - best_sel) <= 1e-6 and cv > best_can1)):
            locked_delta_cd = float(d_cd)
            best_sel = sv
            best_froc = fv
            best_can1 = cv

    dense_logit_shift = {
        "locked_delta_cd": round(locked_delta_cd, 4),
        "val_select_before": round(sel_0, 4),
        "val_select_after": round(best_sel, 4),
        "val_froc_before": round(froc_0, 4),
        "val_froc_after": round(best_froc, 4),
        "val_can1fp_before": round(can1_0, 4),
        "val_can1fp_after": round(best_can1, 4),
        "sweep": delta_sweep,
    }

    # Platt par densité
    def _collect_xy(sub_p, sub_t):
        xs, ys = [], []
        for pr, tg in zip(sub_p, sub_t):
            pb = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
            ps = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
            gb = np.asarray(tg["boxes"], dtype=np.float32).reshape(-1, 4)
            if len(ps) == 0:
                continue
            order = np.argsort(-ps)
            matched = np.zeros(len(gb), dtype=bool)
            iou_m = _box_iou_matrix(pb[order], gb) if len(gb) > 0 else None
            for rk, idx in enumerate(order):
                is_tp = 0.0
                if iou_m is not None:
                    bj = int(np.argmax(iou_m[rk]))
                    if float(iou_m[rk, bj]) >= iou_froc and not matched[bj]:
                        matched[bj] = True
                        is_tp = 1.0
                xs.append(float(ps[idx]))
                ys.append(is_tp)
        return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)

    x_ab, y_ab = _collect_xy(ab_p, ab_t)
    x_cd, y_cd = _collect_xy(cd_p, cd_t)
    platt = {
        "non_dense_ab": _fit_platt_1d(x_ab, y_ab),
        "dense_cd": _fit_platt_1d(x_cd, y_cd),
    }

    preds_cal_map = apply_platt_by_density(preds_by_id, tgts_all, platt)
    preds_cal_list = [preds_cal_map.get(int(t["image_id"]), empty) for t in tgts_all]
    m_cal = compute_ap_and_froc(preds_cal_list, tgts_all, iou_ap=0.50, iou_froc=iou_froc, cancer_only=False)

    return {
        "adaptive_modes": adaptive_modes,
        "dense_logit_shift": dense_logit_shift,
        "platt": platt,
        "val_platt_check": {
            "froc_before": round(froc_0, 4),
            "froc_after": round(0.0 if math.isnan(m_cal["froc_mean"]) else float(m_cal["froc_mean"]), 4),
            "ap50_before": round(ap50_0, 4),
            "ap50_after": round(0.0 if math.isnan(m_cal["ap"]) else float(m_cal["ap"]), 4),
        },
    }


def evaluate_density_adaptive_locked(
    tgts_all: Sequence[Dict[str, Any]],
    preds_by_id: Dict[int, Dict[str, Any]],
    density_cal: Dict[str, Any],
    iou_froc: float = 0.20,
) -> List[Dict[str, Any]]:
    """Évalue les modes adaptatifs densité (`A/B` vs `C/D`) verrouillés sur Val sur un split cible."""
    empty = {"boxes": np.zeros((0, 4), dtype=np.float32), "scores": np.zeros((0,), dtype=np.float32)}
    rows: List[Dict[str, Any]] = []
    for mname, cfg_m in density_cal.get("adaptive_modes", {}).items():
        tau_ab = float(cfg_m["tau_ab"])
        tau_cd = float(cfg_m["tau_cd"])
        # Filtre chaque image selon sa densité puis évalue au seuil 0.0 (déjà filtré)
        filt_preds = []
        for t in tgts_all:
            pr = preds_by_id.get(int(t["image_id"]), empty)
            tau = tau_cd if int(t.get("tissueden", 2)) in (3, 4) else tau_ab
            b = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
            s = np.asarray(pr["scores"], dtype=np.float32).reshape(-1)
            keep = s >= tau
            filt_preds.append({"boxes": b[keep], "scores": s[keep]})
        ev_all = evaluate_at_fixed_threshold(filt_preds, tgts_all, 0.0, iou_froc=iou_froc, cancer_only=False)
        ev_can = evaluate_at_fixed_threshold(filt_preds, tgts_all, 0.0, iou_froc=iou_froc, cancer_only=True)
        rows.append({
            "Mode": mname,
            "Tau_AB": round(tau_ab, 4),
            "Tau_CD": round(tau_cd, 4),
            "Realized_FPPI": ev_all["realized_fppi"],
            "Lesion_Sens": ev_all["sensitivity"],
            "Cancer_Sens": ev_can["sensitivity"],
            "Healthy_Spec_0FP": ev_all["healthy_specificity"],
        })
    return rows


def build_architect_verdict(causal: Dict[str, Any], gates: Dict[str, Any]) -> Dict[str, Any]:
    """Synthèse automatique d'architecte Deep Learning à partir du diagnostic causal Val."""
    on = causal["bridge_on"]
    off = causal["bridge_off"]
    shuf = causal["shuffled_companion"]
    auroc_ds = (causal.get("delta_s_spatial_p4") or {}).get("auroc")
    corr = causal.get("correspondence_val") or {}
    w_zero = float(gates.get("w_norm_zero_cls", 0.0))
    d_logit_abs = float(causal.get("delta_logit_abs_mean") or 0.0)

    d_froc_off = float(on["froc_mean"]) - float(off["froc_mean"])
    d_ap50_off = float(on["ap50"]) - float(off["ap50"])
    d_sel_off = float(on["select_score"]) - float(off["select_score"])
    d_sel_shuf = float(on["select_score"]) - float(shuf["select_score"])

    notes: List[str] = []
    status = "READY_FOR_TEST"

    if w_zero < 0.01 or (d_logit_abs > 0.0 and d_logit_abs < 1e-3):
        status = "ITERATE_ARCHITECTURE"
        notes.append(f"⚠️ Module SymRoI-XAttn encore timide (||W_zero_cls||={w_zero:.4f}, |Δlogit|={d_logit_abs:.4f}) -> vérifiez lr_bridge.")
    elif d_sel_shuf <= 0.001:
        status = "WARN_CHECK_BEFORE_TEST"
        notes.append(f"⚠️ Bridge ON ({100*on['select_score']:.2f}%) ≈ Shuffled ({100*shuf['select_score']:.2f}%) : vérifiez l'appariement PNL.")
    else:
        notes.append(f"✅ Signal causal bi-vue confirmé : ON ({100*on['select_score']:.2f}%) > Shuffled ({100*shuf['select_score']:.2f}%) [+{100*d_sel_shuf:.2f} pt].")

    if d_froc_off > 0.005 and d_ap50_off < -0.008:
        if status == "READY_FOR_TEST":
            status = "WARN_CHECK_BEFORE_TEST"
        notes.append(f"⚠️ FROC monte (+{100*d_froc_off:.2f} pt vs OFF) mais AP50 recule ({100*d_ap50_off:.2f} pt) -> alpha_scale < 1.0 recommandé.")
    elif d_sel_off > 0.0:
        notes.append(f"✅ Gain net sur Val vs OFF : ΔFROC={100*d_froc_off:+.2f} pt | ΔAP50={100*d_ap50_off:+.2f} pt | ΔSelect={100*d_sel_off:+.2f} pt.")
    else:
        if status == "READY_FOR_TEST":
            status = "WARN_CHECK_BEFORE_TEST"
        notes.append(f"⚠️ Gain Select vs OFF faible ou négatif ({100*d_sel_off:+.2f} pt) — inspectez l'audit C/D et Healthy_Spec avant Test Vierge.")

    if auroc_ds is not None:
        notes.append(f"🔎 Pouvoir discriminant Δlogit cross-vue (GT vs fond) : AUROC = {auroc_ds:.4f}.")
    if corr.get("hit_rate") is not None:
        notes.append(f"🔗 Appariement top-1 Val : {100*corr['hit_rate']:.1f}% (hasard {100*corr['chance_rate']:.1f}%, p_match={corr['mean_match_prob']:.3f}).")
    return {"status": status, "notes": notes}


# ==============================================================================
# 2. ORCHESTRATEURS VAL (ÉTAPE 5.5) & TEST VIERGE VERROUILLÉ (ÉTAPE 6)
# ==============================================================================
def _pick_report_file(rep_dir: Path, primary: str, legacy: str) -> Path:
    p = rep_dir / primary
    return p if p.is_file() else (rep_dir / legacy if (rep_dir / legacy).is_file() else p)


def _build_eval_model_and_loaders(cfg_dict: Dict[str, Any]):
    from src.data.extract_pixel_spacing import load_pixel_spacing_cache
    from src.multiview_4v.train_sym_roi_xattn import (
        IpsilateralPairDataset16Bit,
        build_siamese_detector,
        pair_collate_fn,
    )

    search_dirs = [Path(d) for d in cfg_dict["image_search_dirs"]]
    val_pairs = collect_ipsilateral_pairs(cfg_dict["val_exams_json"])
    test_pairs = collect_ipsilateral_pairs(cfg_dict["test_exams_json"])
    smoke_pairs = cfg_dict.get("smoke_test_pairs")
    if smoke_pairs:
        n_s = max(4, int(smoke_pairs) // 2)
        val_pairs, test_pairs = val_pairs[:n_s], test_pairs[:n_s]

    model, d2_cfg = build_siamese_detector(cfg_dict, use_grad_checkpoint_override=False)
    min_t = (int(d2_cfg.INPUT.MIN_SIZE_TEST),)
    max_t = int(d2_cfg.INPUT.MAX_SIZE_TEST)
    erode = float(cfg_dict.get("skin_erosion_frac", 0.03))
    ps_cache = load_pixel_spacing_cache(cfg_dict.get("pixel_spacing_cache_path"))
    pnl_norm_mode = str(cfg_dict.get("pnl_norm_mode", "pnl")).lower()
    mm_scale_ref = float(cfg_dict.get("mm_scale_ref", 100.0))
    nw = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))

    val_ds = IpsilateralPairDataset16Bit(
        val_pairs, search_dirs, is_train=False, min_sizes=min_t, max_size=max_t,
        skin_erosion_frac=erode, pixel_spacing_cache=ps_cache,
        pnl_norm_mode=pnl_norm_mode, mm_scale_ref=mm_scale_ref,
    )
    test_ds = IpsilateralPairDataset16Bit(
        test_pairs, search_dirs, is_train=False, min_sizes=min_t, max_size=max_t,
        skin_erosion_frac=erode, pixel_spacing_cache=ps_cache,
        pnl_norm_mode=pnl_norm_mode, mm_scale_ref=mm_scale_ref,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    return model, val_pairs, test_pairs, val_loader, test_loader, search_dirs


@torch.inference_mode()
def _eval_with_internal_metrics(
    model: SiameseRoIXAttnDetector,
    pairs: Sequence[Dict[str, Any]],
    loader: DataLoader,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    collect_internal: bool = False,
    log_every_pairs: int = 50,
    desc: str = "Val Diag SymRoI-XAttn",
):
    from src.multiview_4v.train_sym_roi_xattn import (
        _collect_supervised_targets_from_pairs,
        _format_eta,
        evaluate_predictions_clinical,
    )

    model.eval()
    device = model.device
    preds_by_id: Dict[int, Dict[str, Any]] = {}
    tgts_all = _collect_supervised_targets_from_pairs(pairs)
    gt_by_id = {int(t["image_id"]): t for t in tgts_all}

    dlogit_list: List[float] = []
    roi_samples = []
    dist_samples_by_stage: Dict[str, List[Any]] = {"s2": [], "s3": []}
    corr_hits, corr_chance, corr_total, corr_pairs = 0, 0.0, 0, 0
    corr_pm: List[float] = []
    t0 = time.perf_counter()
    total_pairs = len(loader)
    step_log = max(1, int(log_every_pairs))

    for idx, (pair, batch) in enumerate(zip(pairs, loader), start=1):
        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
            outs = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=collect_internal)
        if collect_internal:
            h, c, n, pm, used = accumulate_correspondence_pair(pair, batch, outs)
            corr_hits, corr_chance, corr_total = corr_hits + h, corr_chance + c, corr_total + n
            corr_pm.extend(pm)
            corr_pairs += int(used)
        for item in outs:
            iid = int(item["image_id"])
            inst = item["instances"].to("cpu")
            boxes = inst.pred_boxes.tensor.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32)
            scores = inst.scores.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0,), dtype=np.float32)
            preds_by_id[iid] = {"boxes": boxes, "scores": scores}

            if collect_internal and item.get("attention") is not None:
                att = item["attention"]
                if "delta_logit_abs_mean" in att:
                    dlogit_list.append(float(att["delta_logit_abs_mean"]))
                v_match = batch["view_a"] if int(batch["view_a"]["image_id"]) == iid else batch["view_b"]
                tg = gt_by_id.get(iid)
                xd = att.get("xattn")
                if xd is not None and v_match is not None and tg is not None:
                    oh_v, ow_v = int(v_match["height"]), int(v_match["width"])
                    if len(tg["boxes"]) > 0:
                        roi_samples.append((
                            xd["roi_boxes_rs"].numpy(),
                            xd["delta_s"].numpy(),
                            xd["has_in"].numpy(),
                            tg["boxes"],
                            tuple(xd["resized_hw"]),
                            (oh_v, ow_v),
                        ))
                    st_map = xd.get("stages") or {"s3": xd}
                    for st_k, st_d in st_map.items():
                        if st_k in dist_samples_by_stage and "match_prob" in st_d:
                            dist_samples_by_stage[st_k].append((
                                st_d["roi_boxes_rs"].numpy(),
                                st_d["delta_s"].numpy(),
                                st_d["match_prob"].numpy(),
                                st_d["has_in"].numpy(),
                                tg["boxes"],
                                tuple(st_d["resized_hw"]),
                                (oh_v, ow_v),
                            ))

        if idx % step_log == 0 or idx == total_pairs:
            elapsed = time.perf_counter() - t0
            sec_per_pair = elapsed / idx
            if idx == total_pairs:
                print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | Total: {_format_eta(elapsed)}", flush=True)
            else:
                eta_s = sec_per_pair * (total_pairs - idx)
                print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | ETA: {_format_eta(eta_s)}", flush=True)

    dist_summary: Dict[str, Any] = {}
    dist_raw: Dict[str, Any] = {}
    for st_k, st_samples in dist_samples_by_stage.items():
        if st_samples:
            s_doc = summarize_delta_logit_distribution(st_samples, return_raw=True)
            dist_raw[st_k] = s_doc.pop("_raw")
            dist_summary[st_k] = s_doc

    eval_res = evaluate_predictions_clinical(tgts_all, preds_by_id)
    internal = {
        "delta_logit_abs_mean": round(float(np.mean(dlogit_list)), 4) if dlogit_list else None,
        "delta_s_spatial_p4": compute_roi_delta_s_auroc(roi_samples) if roi_samples else None,
        "delta_logit_distribution": dist_summary if dist_summary else None,
        "_delta_logit_raw": dist_raw,
        "correspondence_val": (
            summarize_correspondence(corr_hits, corr_chance, corr_total, corr_pairs, corr_pm)
            if collect_internal else None
        ),
    }
    return eval_res, preds_by_id, tgts_all, internal


def run_val_causal_and_calibration(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Étape 5.5 — Diagnostic causal SymRoI-XAttn + Calibration hyperparamètres sur `Val` uniquement (zéro fuite Test)."""
    from src.multiview_4v.train_sym_roi_xattn import (
        IpsilateralPairDataset16Bit,
        _atomic_write_json,
        _load_trainable_state_dict,
        _resolve_amp_dtype,
        _save_preds_json,
        evaluate_predictions_clinical,
        pair_collate_fn,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))

    model, val_pairs, _, val_loader, _, search_dirs = _build_eval_model_and_loaders(cfg_dict)
    eval_log_every = max(1, int(cfg_dict.get("eval_log_every_pairs", 50)))

    # 1. Comparaison model_best.pth vs model_final.pth sur Val (collecte les métriques internes dès cette passe)
    ckpt_candidates = [name for name in ("model_best.pth", "model_final.pth") if (out_dir / name).is_file()]
    assert ckpt_candidates, f"❌ Aucun checkpoint (model_best.pth / model_final.pth) trouvé dans {out_dir}"

    ckpt_scores: Dict[str, Any] = {}
    ckpt_runs: Dict[str, Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]] = {}
    best_ckpt_name = ckpt_candidates[0]
    best_ckpt_sel = -1.0
    for cname in ckpt_candidates:
        ck = torch.load(str(out_dir / cname), map_location="cpu", weights_only=False)
        _load_trainable_state_dict(model, ck["model"])
        model.bridge.eval_alpha_scale = 1.0
        ev_c, _, tgts_c, int_c = _eval_with_internal_metrics(
            model, val_pairs, val_loader, amp_enabled, amp_dtype,
            collect_internal=True, log_every_pairs=eval_log_every, desc=f"Val Ckpt {cname}",
        )
        ckpt_scores[cname] = ev_c["clinical"]
        ckpt_runs[cname] = (ev_c, tgts_c, int_c)
        if float(ev_c["clinical"]["select_score"]) > best_ckpt_sel:
            best_ckpt_sel = float(ev_c["clinical"]["select_score"])
            best_ckpt_name = cname

    # Recharge le checkpoint gagnant (réutilise directement son résultat Bridge ON + appariement)
    ck_win = torch.load(str(out_dir / best_ckpt_name), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck_win["model"])
    gates = model.bridge.gate_summary()
    print(f"🏆 Checkpoint Val retenu : {best_ckpt_name} (Select={100*best_ckpt_sel:.2f}%)")

    # 2. Diagnostic causal 3 conditions sur Val : Bridge ON (réutilisé), Bridge OFF (0.0), Shuffled (même résolution exacte)
    ev_on, tgts_val, internal_on = ckpt_runs[best_ckpt_name]
    corr_val = internal_on["correspondence_val"]

    model.bridge.eval_alpha_scale = 0.0
    ev_off, _, _, _ = _eval_with_internal_metrics(
        model, val_pairs, val_loader, amp_enabled, amp_dtype,
        collect_internal=False, log_every_pairs=eval_log_every, desc="Val Diag OFF",
    )

    model.bridge.eval_alpha_scale = 1.0
    shuf_pairs = make_shuffled_companion_pairs(val_pairs, seed=int(cfg_dict.get("seed", 42)))
    shuf_ds = IpsilateralPairDataset16Bit(
        shuf_pairs, search_dirs, is_train=False,
        min_sizes=tuple(val_loader.dataset.min_sizes),
        max_size=int(val_loader.dataset.max_size),
        skin_erosion_frac=float(cfg_dict.get("skin_erosion_frac", 0.03)),
        pixel_spacing_cache=getattr(val_loader.dataset, "pixel_spacing_cache", None),
        pnl_norm_mode=str(getattr(val_loader.dataset, "pnl_norm_mode", "pnl")),
        mm_scale_ref=float(getattr(val_loader.dataset, "mm_scale_ref", 100.0)),
    )
    nw = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))
    shuf_loader = DataLoader(shuf_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    ev_shuf, _, _, _ = _eval_with_internal_metrics(
        model, shuf_pairs, shuf_loader, amp_enabled, amp_dtype,
        collect_internal=False, log_every_pairs=eval_log_every, desc="Val Diag Shuffled",
    )

    dist_fig_path = ""
    if internal_on.get("_delta_logit_raw"):
        dist_fig_path = plot_delta_logit_distribution_300dpi(
            internal_on["_delta_logit_raw"],
            out_dir / "figures_300dpi" / "delta_logit_distribution_val_300dpi.png",
        )

    causal_doc = {
        "checkpoint": best_ckpt_name,
        "ckpt_comparison": ckpt_scores,
        "bridge_on": ev_on["clinical"],
        "bridge_off": ev_off["clinical"],
        "shuffled_companion": ev_shuf["clinical"],
        "delta_logit_abs_mean": internal_on["delta_logit_abs_mean"],
        "delta_s_spatial_p4": internal_on["delta_s_spatial_p4"],
        "delta_logit_distribution": internal_on.get("delta_logit_distribution"),
        "delta_logit_distribution_fig": dist_fig_path,
        "correspondence_val": corr_val,
        "gates": gates,
    }
    causal_doc["architect_verdict"] = build_architect_verdict(causal_doc, gates)

    # 3. Balayage alpha_scale sur Val (verrouillé != 1.0 uniquement si gain Val >= +0.3 pt de select_score)
    alpha_grid = [float(v) for v in cfg_dict.get("val_alpha_scale_grid", (0.5, 0.75, 1.0, 1.25))]
    alpha_sweep: Dict[str, Any] = {"1.0": ev_on["clinical"]}
    for asc in alpha_grid:
        if abs(asc - 1.0) < 1e-6:
            continue
        model.bridge.eval_alpha_scale = asc
        ev_a, _, _, _ = _eval_with_internal_metrics(
            model, val_pairs, val_loader, amp_enabled, amp_dtype,
            collect_internal=False, log_every_pairs=eval_log_every, desc=f"Val Alpha={asc}",
        )
        alpha_sweep[str(asc)] = ev_a["clinical"]

    locked_alpha_scale = 1.0
    base_sel = float(ev_on["clinical"]["select_score"])
    min_gain = float(cfg_dict.get("val_alpha_min_gain", 0.003))
    for k_str, cl_a in alpha_sweep.items():
        if float(cl_a["select_score"]) >= base_sel + min_gain and float(cl_a["select_score"]) > float(alpha_sweep[str(locked_alpha_scale)]["select_score"]):
            locked_alpha_scale = float(k_str)
    model.bridge.eval_alpha_scale = locked_alpha_scale

    # 4. Balayage NMS rapide sur CPU (1 seule passe Val à NMS=0.50, topk=300 anti-troncature, puis balayage 0.25..0.45)
    nms_grid = [float(v) for v in cfg_dict.get("val_nms_grid", (0.25, 0.30, 0.35, 0.40, 0.45))]
    prev_nms = set_detector_nms_thresh(model, max(0.50, max(nms_grid)), topk_per_image=300)
    _, val_preds_raw, _, _ = _eval_with_internal_metrics(
        model, val_pairs, val_loader, amp_enabled, amp_dtype,
        collect_internal=False, log_every_pairs=eval_log_every, desc="Val NMS Pre-Pass",
    )
    restore_detector_nms_thresh(prev_nms)

    nms_sweep: Dict[str, Any] = {}
    locked_nms = float(cfg_dict.get("nms_thresh_test", 0.35))
    best_nms_sel = -1.0
    locked_val_preds = val_preds_raw
    locked_val_eval = ev_on
    for nms_v in nms_grid:
        pr_n = apply_nms_to_preds(val_preds_raw, nms_thresh=nms_v, score_thresh=float(cfg_dict.get("score_thresh_test", 0.01)))
        ev_n = evaluate_predictions_clinical(tgts_val, pr_n)
        nms_sweep[f"{nms_v:.2f}"] = ev_n["clinical"]
        if float(ev_n["clinical"]["select_score"]) > best_nms_sel:
            best_nms_sel = float(ev_n["clinical"]["select_score"])
            locked_nms = float(nms_v)
            locked_val_preds = pr_n
            locked_val_eval = ev_n

    # 5. Calibration densité A/B vs C/D (ratio optimal + shift logit δ_CD + Platt) sur Val verrouillé
    density_cal = fit_density_calibration_val(
        tgts_val,
        locked_val_preds,
        select_froc_weight=float(cfg_dict.get("select_froc_weight", 0.65)),
        select_ap50_weight=float(cfg_dict.get("select_ap50_weight", 0.35)),
    )

    locked_cfg = {
        "schema": "sym_roi_xattn_val_locked_config_v1",
        "exp_tag": cfg_dict.get("exp_tag", out_dir.name),
        "locked_checkpoint": best_ckpt_name,
        "locked_alpha_scale": locked_alpha_scale,
        "locked_nms_thresh": locked_nms,
        "val_clinical_locked": locked_val_eval["clinical"],
        "operating_thresholds": locked_val_eval["operating_thresholds"],
        "density_calibration": density_cal,
        "alpha_sweep": alpha_sweep,
        "nms_sweep": nms_sweep,
        "architect_verdict": causal_doc["architect_verdict"],
    }

    _atomic_write_json(rep_dir / "sym_roi_xattn_val_causal_diagnostic.json", causal_doc)
    _atomic_write_json(rep_dir / "sym_roi_xattn_val_locked_config.json", locked_cfg)
    _atomic_write_json(rep_dir / "sym_roi_xattn_val_operating_thresholds.json", locked_val_eval["operating_thresholds"])
    _save_preds_json(locked_val_preds, rep_dir / "sym_roi_xattn_val_predictions.json", {"split": "val", "ckpt": best_ckpt_name, "alpha_scale": locked_alpha_scale, "nms": locked_nms})

    print("\n=== DIAGNOSTIC CAUSAL VAL (TEST VIERGE SCELLÉ) ===")
    print(f"  • Bridge ON  (réel)     : FROC={100*ev_on['clinical']['froc_mean']:.2f}% | AP50={100*ev_on['clinical']['ap50']:.2f}% | Select={100*ev_on['clinical']['select_score']:.2f}%")
    print(f"  • Bridge OFF (mono)     : FROC={100*ev_off['clinical']['froc_mean']:.2f}% | AP50={100*ev_off['clinical']['ap50']:.2f}% | Select={100*ev_off['clinical']['select_score']:.2f}%")
    print(f"  • Compagne permutée     : FROC={100*ev_shuf['clinical']['froc_mean']:.2f}% | AP50={100*ev_shuf['clinical']['ap50']:.2f}% | Select={100*ev_shuf['clinical']['select_score']:.2f}%")
    print(
        f"  • |Δlogit| moyen        : {internal_on['delta_logit_abs_mean']} "
        f"| λd={gates.get('lambda_d_s2', gates.get('lambda_s2'))}/{gates.get('lambda_d_s3', gates.get('lambda_s3'))} "
        f"| λr={gates.get('lambda_r_s2')}/{gates.get('lambda_r_s3')}"
    )
    for st_k, st_dist in (internal_on.get("delta_logit_distribution") or {}).items():
        gm_s = st_dist.get("gt_matched") or {}
        bn_s = st_dist.get("bg_unmatched") or {}
        gt_s = st_dist.get("gt") or {}
        print(
            f"  • Distribution Δlogit {st_k.upper()} : "
            f"GT+Match méd={gm_s.get('p50')} (%pos={100 * gm_s['frac_pos']:.1f}% n={gm_s.get('n', 0)}) | "
            f"BG+Null méd={bn_s.get('p50')} (%neg={100 * bn_s['frac_neg']:.1f}% n={bn_s.get('n', 0)}) | "
            f"Spearman(GT, p_match)={gt_s.get('spearman_pmatch')}"
            if (gm_s.get("frac_pos") is not None and bn_s.get("frac_neg") is not None)
            else f"  • Distribution Δlogit {st_k.upper()} : GT méd={gt_s.get('p50')} (n={gt_s.get('n', 0)}) | BG méd={(st_dist.get('bg') or {}).get('p50')}"
        )
    if dist_fig_path:
        print(f"  • Figure Δlogit 300 DPI : {dist_fig_path}")
    ds_cal = density_cal.get("dense_logit_shift") or {}
    if ds_cal:
        print(
            f"  • Alignement logit C/D (Val)    : δ_CD={ds_cal['locked_delta_cd']:.2f} | "
            f"Sel {100*ds_cal['val_select_before']:.2f}% → {100*ds_cal['val_select_after']:.2f}% | "
            f"FROC {100*ds_cal['val_froc_before']:.2f}% → {100*ds_cal['val_froc_after']:.2f}% | "
            f"Can@1FP {100*ds_cal['val_can1fp_before']:.2f}% → {100*ds_cal['val_can1fp_after']:.2f}%"
        )
    print(f"  • Verrou Val retenu     : ckpt={best_ckpt_name} | alpha_scale={locked_alpha_scale} | NMS={locked_nms:.2f} -> Select={100*locked_val_eval['clinical']['select_score']:.2f}%")
    print(f"  • Verdict Architecte    : {causal_doc['architect_verdict']['status']}")
    for n in causal_doc["architect_verdict"]["notes"]:
        print(f"      {n}")
    return {"causal": causal_doc, "locked_config": locked_cfg}


def run_locked_test_vierge_eval(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Étape 6 — Évaluation finale UNIQUE sur Test Vierge avec hyperparamètres verrouillés sur Val."""
    from src.multiview_4v.train_sym_roi_xattn import (
        _atomic_write_csv,
        _atomic_write_json,
        _collect_supervised_targets_from_pairs,
        _load_trainable_state_dict,
        _resolve_amp_dtype,
        _save_preds_json,
        _write_run_state,
        evaluate_model_on_pairs,
        evaluate_predictions_clinical,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))

    locked_p = _pick_report_file(rep_dir, "sym_roi_xattn_val_locked_config.json", "ec_cross_se_val_locked_config.json")
    if not locked_p.is_file():
        print("ℹ️ sym_roi_xattn_val_locked_config.json absent -> exécution préalable de la calibration Val (Étape 5.5)...")
        run_val_causal_and_calibration(cfg_dict)
        locked_p = rep_dir / "sym_roi_xattn_val_locked_config.json"
    locked_cfg = json.loads(locked_p.read_text(encoding="utf-8"))

    model, _, test_pairs, _, test_loader, _ = _build_eval_model_and_loaders(cfg_dict)
    eval_ckpt = out_dir / str(locked_cfg["locked_checkpoint"])
    assert eval_ckpt.is_file(), f"❌ Checkpoint verrouillé introuvable : {eval_ckpt}"
    ck_eval = torch.load(str(eval_ckpt), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck_eval["model"])

    model.bridge.eval_alpha_scale = float(locked_cfg.get("locked_alpha_scale", 1.0))
    locked_nms = float(locked_cfg.get("locked_nms_thresh", cfg_dict.get("nms_thresh_test", 0.35)))
    prev_nms = set_detector_nms_thresh(model, locked_nms)
    eval_log_every = max(1, int(cfg_dict.get("eval_log_every_pairs", 50)))
    test_res, test_preds = evaluate_model_on_pairs(
        model, test_pairs, test_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        locked_val_thresholds=locked_cfg["operating_thresholds"],
        log_every_pairs=eval_log_every, desc="Test Vierge Locked",
    )
    restore_detector_nms_thresh(prev_nms)

    tgts_test = _collect_supervised_targets_from_pairs(test_pairs)
    den_cal = locked_cfg.get("density_calibration") or {}
    density_adaptive_rows = evaluate_density_adaptive_locked(tgts_test, test_preds, den_cal) if den_cal else []
    locked_delta_cd = float((den_cal.get("dense_logit_shift") or {}).get("locked_delta_cd", 0.0))
    dense_shift_test_clinical = None
    if den_cal.get("dense_logit_shift") is not None:
        preds_dshift = apply_density_logit_shift(test_preds, tgts_test, locked_delta_cd)
        dense_shift_test_clinical = evaluate_predictions_clinical(tgts_test, preds_dshift)["clinical"]
    platt_test_clinical = None
    if den_cal.get("platt"):
        preds_platt = apply_platt_by_density(test_preds, tgts_test, den_cal["platt"])
        platt_test_clinical = evaluate_predictions_clinical(tgts_test, preds_platt)["clinical"]

    _save_preds_json(test_preds, rep_dir / "sym_roi_xattn_test_predictions.json", {
        "split": "test", "ckpt": eval_ckpt.name,
        "alpha_scale": float(locked_cfg.get("locked_alpha_scale", 1.0)), "nms": locked_nms,
    })

    summary = {
        "schema": "sym_roi_xattn_test_summary_v1",
        "exp_tag": cfg_dict.get("exp_tag", out_dir.name),
        "dataset_variant": cfg_dict.get("dataset_variant", "1class_focal"),
        "stage_epochs": cfg_dict.get("stage_epochs", [3.0, 12.0]),
        "eval_ckpt": eval_ckpt.name,
        "locked_alpha_scale": float(locked_cfg.get("locked_alpha_scale", 1.0)),
        "locked_nms_thresh": locked_nms,
        "locked_dense_logit_shift": round(locked_delta_cd, 4),
        "gates": model.bridge.gate_summary(),
        "val_clinical": locked_cfg.get("val_clinical_locked"),
        "test_clinical": test_res["clinical"],
        "test_clinical_dense_shift": dense_shift_test_clinical,
        "test_clinical_platt": platt_test_clinical,
        "locked_test_eval": test_res["locked_test_eval"],
        "density_adaptive_test_eval": density_adaptive_rows,
        "audits": test_res["audits"],
    }
    _atomic_write_json(rep_dir / "sym_roi_xattn_test_summary.json", summary)
    for k, rows in test_res["audits"].items():
        if rows:
            _atomic_write_csv(pd.DataFrame(rows), rep_dir / f"sym_roi_xattn_test_{k}_audit.csv")
    if test_res["locked_test_eval"]:
        _atomic_write_csv(pd.DataFrame(test_res["locked_test_eval"]), rep_dir / "sym_roi_xattn_test_locked_eval.csv")
    if density_adaptive_rows:
        _atomic_write_csv(pd.DataFrame(density_adaptive_rows), rep_dir / "sym_roi_xattn_test_density_adaptive_eval.csv")

    rs_path = out_dir / "run_state.json"
    rs_old = json.loads(rs_path.read_text(encoding="utf-8")) if rs_path.is_file() else {}
    _write_run_state(
        out_dir, "eval_completed",
        int(rs_old.get("epoch", 0)), 0, float(rs_old.get("total_epochs", 0.0)),
        int(rs_old.get("global_opt_step", 0)), 2, eval_ckpt.name, rs_old.get("best_state", {}),
        early_stopped=bool(rs_old.get("early_stopped", False)),
    )
    print("\n✅ TEST VIERGE SymRoI-XAttn (VERROUILLÉ VAL) :", json.dumps(test_res["clinical"], indent=2))
    if dense_shift_test_clinical:
        print(
            f"🎛️ Alignement logit C/D (δ_CD={locked_delta_cd:.2f}) Test Vierge : "
            f"FROC {100*test_res['clinical']['froc_mean']:.2f}% → {100*dense_shift_test_clinical['froc_mean']:.2f}% | "
            f"AP50 {100*dense_shift_test_clinical['ap50']:.2f}% | Can@1FP {100*dense_shift_test_clinical['cancer_sens_1.0fp']:.2f}%"
        )
    if platt_test_clinical:
        print(f"🌡️ Platt Densité Test Vierge : FROC {100*test_res['clinical']['froc_mean']:.2f}% → {100*platt_test_clinical['froc_mean']:.2f}% | AP50 {100*platt_test_clinical['ap50']:.2f}%")
    return summary


# ==============================================================================
# 3. TTA + WBF NATIF BI-VUE (ISOLÉ : PRÉFIXE sym_roi_xattn_tta_*)
# ==============================================================================
def weighted_boxes_fusion_1class(
    boxes_list: Sequence[Any],
    scores_list: Sequence[Any],
    weights: Optional[Sequence[float]] = None,
    iou_thr: float = 0.50,
    skip_box_thr: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """Weighted Boxes Fusion (Solovyev et al., 2021) 1 classe en pur NumPy (parité 1:1 avec 08f v3)."""
    n_views = len(boxes_list)
    if n_views == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    ws = [1.0] * n_views if weights is None else [float(w) for w in weights]
    total_w = float(sum(ws))
    if total_w <= 0.0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    dets: List[Tuple[float, float, float, np.ndarray]] = []
    for bs, ss, w in zip(boxes_list, scores_list, ws):
        if w <= 0.0:
            continue
        ba = np.asarray(bs, dtype=np.float32).reshape(-1, 4)
        sa = np.asarray(ss, dtype=np.float32).reshape(-1)
        for b, s in zip(ba, sa):
            sf = float(s)
            if sf >= float(skip_box_thr):
                dets.append((sf * w, sf, w, b))
    if not dets:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    dets.sort(key=lambda x: x[0], reverse=True)
    clusters_box: List[np.ndarray] = []
    clusters_ws: List[float] = []
    clusters_wbox: List[np.ndarray] = []
    for ws_val, _s_raw, _w, box in dets:
        best_ci = -1
        if clusters_box:
            cf = np.asarray(clusters_box, dtype=np.float32)
            ix1 = np.maximum(box[0], cf[:, 0])
            iy1 = np.maximum(box[1], cf[:, 1])
            ix2 = np.minimum(box[2], cf[:, 2])
            iy2 = np.minimum(box[3], cf[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_b = max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))
            area_c = np.maximum(0.0, cf[:, 2] - cf[:, 0]) * np.maximum(0.0, cf[:, 3] - cf[:, 1])
            union = area_b + area_c - inter
            ious = inter / np.maximum(union, 1e-6)
            ci = int(np.argmax(ious))
            if float(ious[ci]) >= float(iou_thr):
                best_ci = ci
        if best_ci >= 0:
            clusters_ws[best_ci] += ws_val
            clusters_wbox[best_ci] = clusters_wbox[best_ci] + ws_val * box
            clusters_box[best_ci] = clusters_wbox[best_ci] / max(clusters_ws[best_ci], 1e-12)
        else:
            clusters_ws.append(ws_val)
            clusters_wbox.append(ws_val * box.copy())
            clusters_box.append(box.copy())

    out_boxes = np.asarray(clusters_box, dtype=np.float32).reshape(-1, 4)
    out_scores = np.asarray([min(1.0, ws_v / total_w) for ws_v in clusters_ws], dtype=np.float32)
    order = np.argsort(-out_scores, kind="mergesort")
    return out_boxes[order], out_scores[order]


def fuse_tta_views_wbf(
    views_by_id: Dict[str, List[Dict[str, Any]]],
    img_ids: Sequence[int],
    iou_thr: float,
    skip_box_thr: float = 0.01,
) -> Dict[int, Dict[str, Any]]:
    """Fusionne par WBF les prédictions multi-vues TTA pour chaque `image_id`."""
    fused: Dict[int, Dict[str, Any]] = {}
    for iid in img_ids:
        vlist = views_by_id.get(str(int(iid)), [])
        if not vlist:
            fused[int(iid)] = {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
            }
            continue
        b_list = [v.get("boxes", []) for v in vlist]
        s_list = [v.get("scores", []) for v in vlist]
        bx, sc = weighted_boxes_fusion_1class(
            b_list, s_list, weights=None, iou_thr=float(iou_thr), skip_box_thr=float(skip_box_thr)
        )
        fused[int(iid)] = {"boxes": bx, "scores": sc}
    return fused


def compute_iou_recall_bands(
    preds_list: Sequence[Dict[str, Any]],
    tgts_list: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Calcule la distribution du rappel plafond par bandes d'IoU (parité 1:1 avec 08f v3)."""
    best_ious: List[float] = []
    for pr, gt in zip(preds_list, tgts_list):
        pb = np.asarray(pr["boxes"], dtype=np.float32).reshape(-1, 4)
        for gb in gt["boxes"]:
            if len(pb) == 0:
                best_ious.append(0.0)
                continue
            ix1 = np.maximum(gb[0], pb[:, 0])
            iy1 = np.maximum(gb[1], pb[:, 1])
            ix2 = np.minimum(gb[2], pb[:, 2])
            iy2 = np.minimum(gb[3], pb[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = (gb[2] - gb[0]) * (gb[3] - gb[1]) + (pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]) - inter
            best_ious.append(float((inter / np.maximum(union, 1e-6)).max()))
    ious_a = np.asarray(best_ious, dtype=np.float32) if best_ious else np.zeros((1,), dtype=np.float32)
    return {
        "n_gt": int(len(best_ious)),
        "iou_ge_020": round(float((ious_a >= 0.20).mean()), 4),
        "iou_band_020_050": round(float(((ious_a >= 0.20) & (ious_a < 0.50)).mean()), 4),
        "iou_ge_050": round(float((ious_a >= 0.50).mean()), 4),
        "iou_ge_075": round(float((ious_a >= 0.75).mean()), 4),
    }


def unflip_boxes_horizontal(boxes: np.ndarray, orig_width: float) -> np.ndarray:
    """Inverse exactement un FlipH sur des boîtes `[x1, y1, x2, y2]` en coordonnées originales."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(arr) == 0:
        return arr
    w_f = float(orig_width)
    x1_new = np.clip(w_f - arr[:, 2], 0.0, w_f)
    x2_new = np.clip(w_f - arr[:, 0], 0.0, w_f)
    arr[:, 0] = x1_new
    arr[:, 2] = x2_new
    return arr


def _prepare_raw_view_for_tta(
    vmeta: Optional[Dict[str, Any]],
    search_dirs: Sequence[Path],
    skin_erosion_frac: float = 0.03,
    pixel_spacing_mm: Optional[float] = None,
    pnl_norm_mode: str = "pnl",
    mm_scale_ref: float = 100.0,
) -> Optional[Dict[str, Any]]:
    """Lit un cliché 16-bit une seule fois et précalcule canaux `dual_16bit` pleine rés. + anatomie/flip."""
    from src.multiview_4v.anatomy_pnl import compute_anatomical_pnl_maps, flip_anatomy_maps_horizontal
    from src.multiview_4v.train_sym_roi_xattn import _resolve_image_path

    if vmeta is None:
        return None
    fp = _resolve_image_path(vmeta["file_name"], search_dirs)
    if fp is None:
        return None
    raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None
    img = raw[:, :, 0] if raw.ndim == 3 else raw
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])

    anat_orig = compute_anatomical_pnl_maps(
        img,
        canonical_view=str(vmeta.get("canonical_view", "CC")),
        skin_erosion_frac=float(skin_erosion_frac),
        pixel_spacing_mm=pixel_spacing_mm,
        pnl_norm_mode=pnl_norm_mode,
        mm_scale_ref=mm_scale_ref,
    )
    anat_flip = flip_anatomy_maps_horizontal(anat_orig, orig_width=float(orig_w))

    # Encodage 6 canaux dual_16bit identique 1:1 à build_dual_16bit_view_and_anatomy
    step = max(1, min(orig_h, orig_w) // 300)
    sub = img[::step, ::step]
    lo_g, hi_g = np.percentile(sub, (1.0, 99.0))
    img_f32 = img.astype(np.float32)
    f_glob = np.clip((img_f32 - np.float32(lo_g)) / np.float32(max(float(hi_g - lo_g), 1e-6)), 0.0, 1.0)
    ch_r = (f_glob * np.float32(255.0)).astype(np.float32)

    fg_mask = sub > lo_g
    fg = sub[fg_mask] if int(fg_mask.sum()) >= 64 else sub
    lo_d, hi_d = np.percentile(fg, (25.0, 99.5))
    f_dense = np.clip((img_f32 - np.float32(lo_d)) / np.float32(max(float(hi_d - lo_d), 1e-6)), 0.0, 1.0)
    ch_g = (f_dense * np.float32(255.0)).astype(np.float32)

    u16_norm = np.round(f_glob * np.float32(65535.0)).astype(np.uint16)
    clahe16 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    ch_b = (clahe16.apply(u16_norm).astype(np.float32) * np.float32(255.0 / 65535.0)).astype(np.float32)

    return {
        "image_id": int(vmeta["image_id"]),
        "file_name": str(vmeta["file_name"]),
        "canonical_view": str(vmeta.get("canonical_view", "CC")),
        "side": str(vmeta.get("side", "L")),
        "supervise": bool(vmeta.get("supervise", False)),
        "height": orig_h,
        "width": orig_w,
        "ch_r": ch_r,
        "ch_g": ch_g,
        "ch_b": ch_b,
        "anat_orig": anat_orig,
        "anat_flip": anat_flip,
    }


class _TTAPairDataset16Bit(Dataset):
    """Prépare en une seule lecture disque les `N` passes `(scale, do_flip)` synchronisées bi-vue."""

    def __init__(
        self,
        pairs: Sequence[Dict[str, Any]],
        search_dirs: Sequence[Path],
        scales: Sequence[int] = (704, 800, 896),
        base_min_size: int = 800,
        base_max_size: int = 1333,
        hflip: bool = True,
        skin_erosion_frac: float = 0.03,
        pixel_spacing_cache: Optional[Dict[str, float]] = None,
        pnl_norm_mode: str = "pnl",
        mm_scale_ref: float = 100.0,
    ):
        self.pairs = list(pairs)
        self.search_dirs = [Path(d) for d in search_dirs]
        self.scales = tuple(int(s) for s in scales)
        self.base_min_size = max(1, int(base_min_size))
        self.base_max_size = max(1, int(base_max_size))
        self.hflip = bool(hflip)
        self.skin_erosion_frac = float(skin_erosion_frac)
        self.pixel_spacing_cache: Dict[str, float] = dict(pixel_spacing_cache) if pixel_spacing_cache else {}
        self.pnl_norm_mode = str(pnl_norm_mode or "pnl").lower()
        self.mm_scale_ref = float(mm_scale_ref)

    def __len__(self) -> int:
        return len(self.pairs)

    def _build_scaled_tensor(self, prep: Dict[str, Any], min_s: int, max_s: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
        from src.multiview_4v.train_sym_roi_xattn import _compute_resize_hw

        nh, nw = _compute_resize_hw(prep["height"], prep["width"], int(min_s), int(max_s))
        ch_r_rs = cv2.resize(prep["ch_r"], (nw, nh), interpolation=cv2.INTER_LINEAR)
        ch_g_rs = cv2.resize(prep["ch_g"], (nw, nh), interpolation=cv2.INTER_LINEAR)
        ch_b_rs = cv2.resize(prep["ch_b"], (nw, nh), interpolation=cv2.INTER_LINEAR)
        arr6 = np.stack([ch_r_rs, ch_r_rs, ch_r_rs, ch_b_rs, ch_g_rs, ch_r_rs], axis=0)
        return torch.from_numpy(np.ascontiguousarray(arr6, dtype=np.float32)), (nh, nw)

    def _pack_view(self, prep: Dict[str, Any], tensor: torch.Tensor, rhw: Tuple[int, int], do_flip: bool) -> Dict[str, Any]:
        return {
            "image_id": prep["image_id"],
            "file_name": prep["file_name"],
            "canonical_view": prep["canonical_view"],
            "side": prep["side"],
            "supervise": prep["supervise"],
            "image": tensor,
            "height": prep["height"],
            "width": prep["width"],
            "resized_hw": rhw,
            "anatomy": prep["anat_flip"] if do_flip else prep["anat_orig"],
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pair = self.pairs[idx]
        ps_a = self.pixel_spacing_cache.get(str(pair["view_a"]["file_name"]))
        prep_a = _prepare_raw_view_for_tta(
            pair["view_a"], self.search_dirs, self.skin_erosion_frac,
            pixel_spacing_mm=ps_a, pnl_norm_mode=self.pnl_norm_mode, mm_scale_ref=self.mm_scale_ref,
        )
        if prep_a is None:
            raise FileNotFoundError(f"Image supervisée introuvable : {pair['view_a']['file_name']}")
        ps_b = self.pixel_spacing_cache.get(str(pair["view_b"]["file_name"])) if pair.get("view_b") is not None else None
        prep_b = _prepare_raw_view_for_tta(
            pair["view_b"], self.search_dirs, self.skin_erosion_frac,
            pixel_spacing_mm=ps_b, pnl_norm_mode=self.pnl_norm_mode, mm_scale_ref=self.mm_scale_ref,
        )
        if pair.get("view_b") is not None and prep_b is None:
            raise FileNotFoundError(f"Image compagne introuvable : {pair['view_b']['file_name']}")

        flip_modes = (False, True) if self.hflip else (False,)
        passes: List[Dict[str, Any]] = []
        for s_int in self.scales:
            max_s = int(round(float(self.base_max_size) * float(s_int) / float(self.base_min_size)))
            ta_base, rhw_a = self._build_scaled_tensor(prep_a, s_int, max_s)
            tb_base, rhw_b = (self._build_scaled_tensor(prep_b, s_int, max_s) if prep_b is not None else (None, (0, 0)))
            for do_flip in flip_modes:
                ta_in = torch.flip(ta_base, dims=[2]).contiguous() if do_flip else ta_base
                va_p = self._pack_view(prep_a, ta_in, rhw_a, do_flip)
                if prep_b is not None and tb_base is not None:
                    tb_in = torch.flip(tb_base, dims=[2]).contiguous() if do_flip else tb_base
                    vb_p = self._pack_view(prep_b, tb_in, rhw_b, do_flip)
                else:
                    vb_p = None
                passes.append({
                    "scale": int(s_int),
                    "do_flip": bool(do_flip),
                    "view_a": va_p,
                    "view_b": vb_p,
                })
        return {"pair_id": pair["pair_id"], "pair_mode": pair["pair_mode"], "passes": passes}


def _tta_cache_matches(
    cache_doc: Any,
    ckpt_name: str,
    alpha_scale: float,
    scales: Sequence[int],
    hflip: bool,
    pre_nms: float,
    img_ids: Sequence[int],
) -> bool:
    if not isinstance(cache_doc, dict):
        return False
    meta = cache_doc.get("meta", {})
    if str(meta.get("ckpt", "")) != str(ckpt_name):
        return False
    if abs(float(meta.get("alpha_scale", -1.0)) - float(alpha_scale)) > 1e-6:
        return False
    if [int(x) for x in meta.get("tta_scales", [])] != [int(x) for x in scales]:
        return False
    if bool(meta.get("tta_hflip", False)) != bool(hflip):
        return False
    if abs(float(meta.get("tta_pre_nms", -1.0)) - float(pre_nms)) > 1e-6:
        return False
    expected_n = len(scales) * (2 if hflip else 1)
    views = cache_doc.get("views_by_id", {})
    return all(str(int(iid)) in views and len(views[str(int(iid))]) == expected_n for iid in img_ids)


def _resolve_tta_ckpt_and_alpha(
    out_dir: Path,
    rep_dir: Path,
    fallback_ckpt: str = "model_best.pth",
) -> Tuple[str, float]:
    lcfg_p = _pick_report_file(rep_dir, "sym_roi_xattn_val_locked_config.json", "ec_cross_se_val_locked_config.json")
    cands: List[str] = []
    alpha_scale = 1.0
    if lcfg_p.is_file():
        try:
            lc = json.loads(lcfg_p.read_text(encoding="utf-8"))
            if lc.get("locked_checkpoint"):
                cands.append(str(lc["locked_checkpoint"]))
            if lc.get("locked_alpha_scale") is not None:
                alpha_scale = float(lc["locked_alpha_scale"])
        except Exception:
            pass
    cands.extend([str(fallback_ckpt), "model_best.pth", "model_final.pth"])
    for nm in cands:
        if (out_dir / nm).is_file():
            return nm, alpha_scale
    raise FileNotFoundError(f"❌ Aucun checkpoint trouvé dans {out_dir} parmi {cands}")


@torch.inference_mode()
def _collect_tta_views_for_pairs(
    model: SiameseRoIXAttnDetector,
    pairs: Sequence[Dict[str, Any]],
    search_dirs: Sequence[Path],
    cfg_dict: Dict[str, Any],
    scales: Sequence[int],
    hflip: bool,
    pre_nms: float,
    score_thr: float,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    base_min_size: Optional[int] = None,
    base_max_size: Optional[int] = None,
    log_every_pairs: int = 25,
    desc: str = "TTA SymRoI-XAttn",
) -> Dict[str, List[Dict[str, Any]]]:
    from src.data.extract_pixel_spacing import load_pixel_spacing_cache
    from src.multiview_4v.train_sym_roi_xattn import _format_eta, pair_collate_fn

    model.eval()
    device = model.device
    prev_nms = set_detector_nms_thresh(model, float(pre_nms), topk_per_image=150)
    ps_cache = load_pixel_spacing_cache(cfg_dict.get("pixel_spacing_cache_path"))

    tta_ds = _TTAPairDataset16Bit(
        pairs=pairs,
        search_dirs=search_dirs,
        scales=scales,
        base_min_size=int(base_min_size if base_min_size is not None else cfg_dict.get("min_size_test", 800)),
        base_max_size=int(base_max_size if base_max_size is not None else cfg_dict.get("max_size_test", 1333)),
        hflip=bool(hflip),
        skin_erosion_frac=float(cfg_dict.get("skin_erosion_frac", 0.03)),
        pixel_spacing_cache=ps_cache,
        pnl_norm_mode=str(cfg_dict.get("pnl_norm_mode", "pnl")).lower(),
        mm_scale_ref=float(cfg_dict.get("mm_scale_ref", 100.0)),
    )
    nw = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))
    loader = DataLoader(tta_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)

    views_by_id: Dict[str, List[Dict[str, Any]]] = {}
    t0 = time.perf_counter()
    total_pairs = len(loader)
    step_log = max(1, int(log_every_pairs))

    try:
        for idx, batch in enumerate(loader, start=1):
            for pass_item in batch["passes"]:
                do_flip = bool(pass_item["do_flip"])
                va = pass_item["view_a"]
                vb = pass_item["view_b"]
                w_by_id = {int(va["image_id"]): float(va["width"])}
                if vb is not None:
                    w_by_id[int(vb["image_id"])] = float(vb["width"])
                with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
                    outs = model.forward_pair(va, vb, return_attention=False)
                for item in outs:
                    iid = int(item["image_id"])
                    inst = item["instances"].to("cpu")
                    if len(inst) > 0:
                        boxes = inst.pred_boxes.tensor.float().numpy().copy()
                        scores = inst.scores.float().numpy().copy()
                        keep = scores >= float(score_thr)
                        boxes, scores = boxes[keep], scores[keep]
                        if do_flip and len(boxes) > 0:
                            boxes = unflip_boxes_horizontal(boxes, w_by_id.get(iid, 1.0))
                    else:
                        boxes = np.zeros((0, 4), dtype=np.float32)
                        scores = np.zeros((0,), dtype=np.float32)
                    views_by_id.setdefault(str(iid), []).append({
                        "boxes": np.round(boxes, 2).tolist(),
                        "scores": np.round(scores, 4).tolist(),
                    })

            if idx % step_log == 0 or idx == total_pairs:
                elapsed = time.perf_counter() - t0
                sec_per_pair = elapsed / idx
                if idx == total_pairs:
                    print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | Total: {_format_eta(elapsed)}", flush=True)
                else:
                    eta_s = sec_per_pair * (total_pairs - idx)
                    print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | ETA: {_format_eta(eta_s)}", flush=True)
    finally:
        restore_detector_nms_thresh(prev_nms)

    return views_by_id


def run_tta_val_calibration(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Étape 6B (1/2) — Calibration `6× TTA-WBF` bi-vue sur `Val` uniquement (namespace isolé `sym_roi_xattn_tta_*`)."""
    from src.multiview_4v.train_sym_roi_xattn import (
        _atomic_write_json,
        _collect_supervised_targets_from_pairs,
        _load_trainable_state_dict,
        _resolve_amp_dtype,
        _save_preds_json,
        evaluate_predictions_clinical,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))

    scales = [int(s) for s in cfg_dict.get("tta_scales", (704, 800, 896))]
    assert len(scales) >= 1, "tta_scales ne peut pas être vide"
    hflip = bool(cfg_dict.get("tta_hflip", True))
    pre_nms = float(cfg_dict.get("tta_pre_nms", 0.45))
    reuse_cache = bool(cfg_dict.get("tta_reuse_cache", True))
    score_thr = float(cfg_dict.get("score_thresh_test", 0.01))
    sel_w_f = float(cfg_dict.get("select_froc_weight", 0.65))
    sel_w_a = float(cfg_dict.get("select_ap50_weight", 0.35))
    eval_log_every = max(1, int(cfg_dict.get("eval_log_every_pairs", 25)))
    n_views = len(scales) * (2 if hflip else 1)

    ckpt_name, locked_alpha_scale = _resolve_tta_ckpt_and_alpha(
        out_dir, rep_dir, fallback_ckpt=str(cfg_dict.get("eval_ckpt_name", "model_best.pth"))
    )
    search_dirs = [Path(d) for d in cfg_dict["image_search_dirs"]]
    val_pairs = collect_ipsilateral_pairs(cfg_dict["val_exams_json"])
    smoke_pairs = cfg_dict.get("smoke_test_pairs")
    if smoke_pairs:
        val_pairs = val_pairs[: max(4, int(smoke_pairs) // 2)]
    tgts_val = _collect_supervised_targets_from_pairs(val_pairs)
    img_ids = [int(t["image_id"]) for t in tgts_val]

    cache_path = rep_dir / "sym_roi_xattn_tta_val_views_cache.json"
    views_by_id: Optional[Dict[str, List[Dict[str, Any]]]] = None
    if reuse_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if _tta_cache_matches(cached, ckpt_name, locked_alpha_scale, scales, hflip, pre_nms, img_ids):
                views_by_id = cached["views_by_id"]
                print(f"⚡ Cache TTA Val réutilisé : {cache_path} ({len(views_by_id)} images, 0s GPU)", flush=True)
        except Exception:
            views_by_id = None

    if views_by_id is None:
        print(
            f"🚀 TTA Val natif SymRoI-XAttn ({n_views}v) : ckpt={ckpt_name} | alpha_scale={locked_alpha_scale} "
            f"| scales={scales} | hflip={hflip} | pre_nms={pre_nms:.2f}",
            flush=True,
        )
        from src.multiview_4v.train_sym_roi_xattn import build_siamese_detector

        model, d2_cfg = build_siamese_detector(cfg_dict, use_grad_checkpoint_override=False)
        ck = torch.load(str(out_dir / ckpt_name), map_location="cpu", weights_only=False)
        _load_trainable_state_dict(model, ck["model"])
        model.bridge.eval_alpha_scale = locked_alpha_scale

        views_by_id = _collect_tta_views_for_pairs(
            model, val_pairs, search_dirs, cfg_dict,
            scales=scales, hflip=hflip, pre_nms=pre_nms, score_thr=score_thr,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            base_min_size=int(d2_cfg.INPUT.MIN_SIZE_TEST),
            base_max_size=int(d2_cfg.INPUT.MAX_SIZE_TEST),
            log_every_pairs=eval_log_every, desc=f"TTA Val {n_views}v",
        )
        _atomic_write_json(cache_path, {
            "meta": {
                "split": "val", "ckpt": ckpt_name, "alpha_scale": locked_alpha_scale,
                "tta_scales": scales, "tta_hflip": hflip,
                "tta_pre_nms": round(pre_nms, 4), "score_thresh": round(score_thr, 4),
                "n_views": n_views,
            },
            "views_by_id": views_by_id,
        })

    wbf_grid = (0.35, 0.40, 0.45, 0.50, 0.55)
    wbf_sweep: Dict[str, Any] = {}
    locked_wbf = 0.40
    best_sel = -1.0
    locked_preds_by_id: Dict[int, Dict[str, Any]] = {}
    locked_preds_list: List[Dict[str, Any]] = []
    locked_val_ev: Dict[str, Any] = {}

    print("\n| WBF IoU | FROC Mean |  AP50  | Select (65/35) | Can@1FP |  AP25  |")
    print("|:-------:|:---------:|:------:|:--------------:|:-------:|:------:|")
    for wthr in wbf_grid:
        fused = fuse_tta_views_wbf(views_by_id, img_ids, iou_thr=wthr, skip_box_thr=score_thr)
        ev_w = evaluate_predictions_clinical(
            tgts_val, fused, select_froc_weight=sel_w_f, select_ap50_weight=sel_w_a
        )
        cl_w = ev_w["clinical"]
        wbf_sweep[f"{wthr:.2f}"] = cl_w
        print(
            f"|  {wthr:.2f}   |  {100*cl_w['froc_mean']:6.2f} % | {100*cl_w['ap50']:5.2f}% | "
            f"   {100*cl_w['select_score']:6.2f} %    | {100*cl_w['cancer_sens_1.0fp']:6.2f}% | {100*cl_w['ap25']:5.2f}% |"
        )
        if float(cl_w["select_score"]) > best_sel:
            best_sel = float(cl_w["select_score"])
            locked_wbf = float(wthr)
            locked_preds_by_id = fused
            locked_preds_list = [fused[int(iid)] for iid in img_ids]
            locked_val_ev = ev_w

    iou_dist = compute_iou_recall_bands(locked_preds_list, tgts_val)
    density_cal = fit_density_calibration_val(
        tgts_val, locked_preds_by_id, iou_froc=0.20,
        select_froc_weight=sel_w_f, select_ap50_weight=sel_w_a,
    )

    locked_cfg = {
        "schema": "sym_roi_xattn_tta_val_locked_config_v1",
        "exp_tag": cfg_dict.get("exp_tag", out_dir.name),
        "locked_checkpoint": ckpt_name,
        "locked_alpha_scale": locked_alpha_scale,
        "tta_scales": scales,
        "tta_hflip": hflip,
        "n_views": n_views,
        "tta_pre_nms": round(pre_nms, 4),
        "locked_wbf_iou_thr": round(locked_wbf, 4),
        "wbf_sweep": wbf_sweep,
        "val_clinical_locked": dict(locked_val_ev.get("clinical", {})),
        "val_iou_ceiling": iou_dist,
        "operating_thresholds": locked_val_ev.get("operating_thresholds", {"operating_points": {}}),
        "density_calibration": density_cal,
    }
    _atomic_write_json(rep_dir / "sym_roi_xattn_tta_val_locked_config.json", locked_cfg)
    _atomic_write_json(rep_dir / "sym_roi_xattn_tta_val_operating_thresholds.json", locked_cfg["operating_thresholds"])
    _save_preds_json(
        locked_preds_by_id,
        rep_dir / "sym_roi_xattn_tta_val_predictions.json",
        {
            "split": "val", "ckpt": ckpt_name, "alpha_scale": locked_alpha_scale,
            "tta_scales": scales, "tta_hflip": hflip, "n_views": n_views, "wbf_iou": locked_wbf,
        },
    )

    dsc = density_cal.get("dense_logit_shift") or {}
    if dsc:
        print(
            f"🎛️ Alignement logit C/D TTA (Val) : δ_CD={dsc['locked_delta_cd']:.2f} | "
            f"Sel {100*dsc['val_select_before']:.2f}% → {100*dsc['val_select_after']:.2f}% | "
            f"FROC {100*dsc['val_froc_before']:.2f}% → {100*dsc['val_froc_after']:.2f}% | "
            f"Can@1FP {100*dsc['val_can1fp_before']:.2f}% → {100*dsc['val_can1fp_after']:.2f}%"
        )
    print(
        f"📐 Rappel plafond Stage 1 TTA Val ({iou_dist['n_gt']} masses GT) : "
        f"IoU>=0.20={100*iou_dist['iou_ge_020']:.1f}% | [0.20,0.50[={100*iou_dist['iou_band_020_050']:.1f}% | "
        f"IoU>=0.50={100*iou_dist['iou_ge_050']:.1f}% | IoU>=0.75={100*iou_dist['iou_ge_075']:.1f}%"
    )
    print(
        f"\n🔒 Verrou TTA Val sauvegardé : ckpt={ckpt_name} | {n_views}v {scales} | "
        f"alpha_scale={locked_alpha_scale} | WBF_IoU={locked_wbf:.2f} | Select={100*best_sel:.2f}%"
    )
    return locked_cfg


def run_tta_locked_test_vierge_eval(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Étape 6B (2/2) — Évaluation finale `6× TTA-WBF` sur `Test Vierge` (verrouillée Val, zéro écrasement Single-Pass)."""
    from src.multiview_4v.train_sym_roi_xattn import (
        _atomic_write_csv,
        _atomic_write_json,
        _collect_supervised_targets_from_pairs,
        _load_trainable_state_dict,
        _resolve_amp_dtype,
        _save_preds_json,
        evaluate_predictions_clinical,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    lcfg_p = _pick_report_file(rep_dir, "sym_roi_xattn_tta_val_locked_config.json", "ec_cross_se_tta_val_locked_config.json")
    assert lcfg_p.is_file(), (
        f"❌ Verrou TTA Val manquant : {lcfg_p}\n"
        "   → Exécutez d'abord `--mode eval_tta_val`."
    )
    lcfg = json.loads(lcfg_p.read_text(encoding="utf-8"))
    ckpt_name = str(lcfg["locked_checkpoint"])
    locked_alpha_scale = float(lcfg.get("locked_alpha_scale", 1.0))
    scales = [int(x) for x in lcfg["tta_scales"]]
    hflip = bool(lcfg["tta_hflip"])
    pre_nms = float(lcfg["tta_pre_nms"])
    locked_wbf = float(lcfg["locked_wbf_iou_thr"])
    n_views = len(scales) * (2 if hflip else 1)
    reuse_cache = bool(cfg_dict.get("tta_reuse_cache", True))
    score_thr = float(cfg_dict.get("score_thresh_test", 0.01))
    sel_w_f = float(cfg_dict.get("select_froc_weight", 0.65))
    sel_w_a = float(cfg_dict.get("select_ap50_weight", 0.35))
    eval_log_every = max(1, int(cfg_dict.get("eval_log_every_pairs", 25)))
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))

    search_dirs = [Path(d) for d in cfg_dict["image_search_dirs"]]
    test_pairs = collect_ipsilateral_pairs(cfg_dict["test_exams_json"])
    smoke_pairs = cfg_dict.get("smoke_test_pairs")
    if smoke_pairs:
        test_pairs = test_pairs[: max(4, int(smoke_pairs) // 2)]
    tgts_test = _collect_supervised_targets_from_pairs(test_pairs)
    img_ids = [int(t["image_id"]) for t in tgts_test]

    cache_path = rep_dir / "sym_roi_xattn_tta_test_views_cache.json"
    views_by_id: Optional[Dict[str, List[Dict[str, Any]]]] = None
    if reuse_cache and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if _tta_cache_matches(cached, ckpt_name, locked_alpha_scale, scales, hflip, pre_nms, img_ids):
                views_by_id = cached["views_by_id"]
                print(f"⚡ Cache TTA Test réutilisé : {cache_path} ({len(views_by_id)} images, 0s GPU)", flush=True)
        except Exception:
            views_by_id = None

    if views_by_id is None:
        print(
            f"🚀 TTA Test Vierge natif SymRoI-XAttn ({n_views}v) : ckpt={ckpt_name} | alpha_scale={locked_alpha_scale} "
            f"| scales={scales} | hflip={hflip} | pre_nms={pre_nms:.2f} | WBF_IoU={locked_wbf:.2f}",
            flush=True,
        )
        from src.multiview_4v.train_sym_roi_xattn import build_siamese_detector

        model, d2_cfg = build_siamese_detector(cfg_dict, use_grad_checkpoint_override=False)
        ck = torch.load(str(out_dir / ckpt_name), map_location="cpu", weights_only=False)
        _load_trainable_state_dict(model, ck["model"])
        model.bridge.eval_alpha_scale = locked_alpha_scale

        views_by_id = _collect_tta_views_for_pairs(
            model, test_pairs, search_dirs, cfg_dict,
            scales=scales, hflip=hflip, pre_nms=pre_nms, score_thr=score_thr,
            amp_enabled=amp_enabled, amp_dtype=amp_dtype,
            base_min_size=int(d2_cfg.INPUT.MIN_SIZE_TEST),
            base_max_size=int(d2_cfg.INPUT.MAX_SIZE_TEST),
            log_every_pairs=eval_log_every, desc=f"TTA Test {n_views}v",
        )
        _atomic_write_json(cache_path, {
            "meta": {
                "split": "test", "ckpt": ckpt_name, "alpha_scale": locked_alpha_scale,
                "tta_scales": scales, "tta_hflip": hflip,
                "tta_pre_nms": round(pre_nms, 4), "score_thresh": round(score_thr, 4),
                "n_views": n_views,
            },
            "views_by_id": views_by_id,
        })

    fused_te = fuse_tta_views_wbf(views_by_id, img_ids, iou_thr=locked_wbf, skip_box_thr=score_thr)
    preds_te_list = [fused_te[int(iid)] for iid in img_ids]
    te_ev = evaluate_predictions_clinical(
        tgts_test, fused_te,
        locked_val_thresholds=lcfg.get("operating_thresholds"),
        select_froc_weight=sel_w_f, select_ap50_weight=sel_w_a,
    )
    cl_te = dict(te_ev["clinical"])
    iou_dist = compute_iou_recall_bands(preds_te_list, tgts_test)

    den_cal = lcfg.get("density_calibration") or {}
    density_adaptive_rows = evaluate_density_adaptive_locked(tgts_test, fused_te, den_cal) if den_cal else []
    locked_delta_cd = float((den_cal.get("dense_logit_shift") or {}).get("locked_delta_cd", 0.0))
    dense_shift_cl = None
    if den_cal.get("dense_logit_shift") is not None:
        p_ds = apply_density_logit_shift(fused_te, tgts_test, locked_delta_cd)
        dense_shift_cl = evaluate_predictions_clinical(
            tgts_test, p_ds, select_froc_weight=sel_w_f, select_ap50_weight=sel_w_a
        )["clinical"]
    platt_cl = None
    if den_cal.get("platt"):
        p_pl = apply_platt_by_density(fused_te, tgts_test, den_cal["platt"])
        platt_cl = evaluate_predictions_clinical(
            tgts_test, p_pl, select_froc_weight=sel_w_f, select_ap50_weight=sel_w_a
        )["clinical"]

    _save_preds_json(
        fused_te,
        rep_dir / "sym_roi_xattn_tta_test_predictions.json",
        {
            "split": "test", "ckpt": ckpt_name, "alpha_scale": locked_alpha_scale,
            "tta_scales": scales, "tta_hflip": hflip, "n_views": n_views, "wbf_iou": locked_wbf,
        },
    )

    sp_sum_p = _pick_report_file(rep_dir, "sym_roi_xattn_test_summary.json", "ec_cross_se_test_summary.json")
    single_cmp = None
    if sp_sum_p.is_file():
        try:
            sp_cl = json.loads(sp_sum_p.read_text(encoding="utf-8")).get("test_clinical", {})
            single_cmp = {
                "single_pass": sp_cl,
                "delta_tta_minus_single": {
                    k: round(float(cl_te.get(k, 0.0)) - float(sp_cl.get(k, 0.0)), 4)
                    for k in ("select_score", "froc_mean", "sens_0.5fp", "sens_1.0fp", "sens_2.0fp", "cancer_froc_mean", "cancer_sens_1.0fp", "ap50", "ap25")
                    if k in sp_cl and k in cl_te
                },
            }
        except Exception:
            single_cmp = None

    summary = {
        "schema": "sym_roi_xattn_tta_test_summary_v1",
        "exp_tag": cfg_dict.get("exp_tag", out_dir.name),
        "eval_ckpt": ckpt_name,
        "locked_alpha_scale": locked_alpha_scale,
        "tta_scales": scales,
        "tta_hflip": hflip,
        "n_views": n_views,
        "tta_pre_nms": round(pre_nms, 4),
        "locked_wbf_iou_thr": round(locked_wbf, 4),
        "n_test_images": int(len(img_ids)),
        "val_clinical": dict(lcfg.get("val_clinical_locked", {})),
        "test_clinical": cl_te,
        "test_iou_ceiling": iou_dist,
        "locked_dense_logit_shift": round(locked_delta_cd, 4),
        "test_clinical_dense_shift": dense_shift_cl,
        "test_clinical_platt": platt_cl,
        "locked_test_eval": te_ev["locked_test_eval"],
        "density_adaptive_test_eval": density_adaptive_rows,
        "audits": te_ev["audits"],
        "single_pass_comparison": single_cmp,
    }
    _atomic_write_json(rep_dir / "sym_roi_xattn_tta_test_summary.json", summary)
    for k, rows in te_ev["audits"].items():
        if rows:
            _atomic_write_csv(pd.DataFrame(rows), rep_dir / f"sym_roi_xattn_tta_test_{k}_audit.csv")
    if te_ev["locked_test_eval"]:
        _atomic_write_csv(pd.DataFrame(te_ev["locked_test_eval"]), rep_dir / "sym_roi_xattn_tta_test_locked_eval.csv")
    if density_adaptive_rows:
        _atomic_write_csv(pd.DataFrame(density_adaptive_rows), rep_dir / "sym_roi_xattn_tta_test_density_adaptive_eval.csv")

    print(
        f"\n🏆 [SymRoI-XAttn + {n_views}x TTA-WBF TEST VIERGE] "
        f"Sel={100*cl_te['select_score']:.2f}% | FROC={100*cl_te['froc_mean']:.2f}% "
        f"(0.5/1/2FP={100*cl_te['sens_0.5fp']:.1f}/{100*cl_te['sens_1.0fp']:.1f}/{100*cl_te['sens_2.0fp']:.1f}%) | "
        f"CanFROC={100*cl_te['cancer_froc_mean']:.2f}% | Can@1FP={100*cl_te['cancer_sens_1.0fp']:.2f}% | "
        f"AP50={100*cl_te['ap50']:.2f}% | AP25={100*cl_te['ap25']:.2f}% | WBF_IoU={locked_wbf:.2f}"
    )
    print(
        f"📐 Rappel plafond Stage 1 TTA Test ({iou_dist['n_gt']} masses GT) : "
        f"IoU>=0.20={100*iou_dist['iou_ge_020']:.1f}% | [0.20,0.50[={100*iou_dist['iou_band_020_050']:.1f}% | "
        f"IoU>=0.50={100*iou_dist['iou_ge_050']:.1f}% | IoU>=0.75={100*iou_dist['iou_ge_075']:.1f}%"
    )
    if single_cmp and single_cmp.get("delta_tta_minus_single"):
        d = single_cmp["delta_tta_minus_single"]
        print(
            f"📊 Δ (TTA-WBF − Single-Pass verrouillé) : "
            f"FROC={100*d.get('froc_mean', 0):+.2f} pt | AP50={100*d.get('ap50', 0):+.2f} pt | "
            f"AP25={100*d.get('ap25', 0):+.2f} pt | Can@1FP={100*d.get('cancer_sens_1.0fp', 0):+.2f} pt"
        )
    return summary
