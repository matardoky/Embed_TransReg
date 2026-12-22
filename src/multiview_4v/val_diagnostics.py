"""Diagnostic Causal EC-CrossSE, Calibration Val-only & Évaluation Finale Verrouillée Test Vierge (CLAIM).

Protocole strict en 2 phases post-entraînement :
1. `run_val_causal_and_calibration(cfg_dict)` (Val uniquement — Test Vierge 100 % scellé) :
   - compare `model_best.pth` vs `model_final.pth` sur Val ;
   - exécute le test causal 3 conditions (`Bridge ON` vs `Bridge OFF` vs `Shuffled Companion`) ;
   - mesure `||ΔF|| / ||F_T||` (p4/p5) et l'AUROC spatial de `ΔS_epi` (boîtes GT vs parenchyme sain) ;
   - émet un verdict d'architecte actionnable avant de consommer le Test Vierge ;
   - balaie `alpha_scale ∈ {0.5, 0.75, 1.0, 1.25}` (garde != 1.0 uniquement si gain Val >= +0.3 pt)
     et `NMS_THRESH_TEST ∈ {0.25, 0.30, 0.35, 0.40, 0.45}` sur CPU ;
   - verrouille seuils globaux `tau_Val`, seuils adaptatifs densité (`A/B` vs `C/D`) et Platt scaling
     dans `rapports/ec_cross_se_val_locked_config.json`.
2. `run_locked_test_vierge_eval(cfg_dict)` (1 seule passe officielle Test Vierge) :
   - recharge `ec_cross_se_val_locked_config.json` ;
   - applique exactement checkpoint + `alpha_scale` + `nms_thresh` + seuils verrouillés ;
   - exporte `ec_cross_se_test_summary.json`, prédictions et tous les CSV d'audit CLAIM.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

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
from src.multiview_4v.ec_cross_se import SiameseECCrossSEDetector
from src.multiview_4v.vitdet_v3_backbone import build_08f_v3_base_detector


# ==============================================================================
# 1. UTILITAIRES PURS (NMS CPU, SHUFFLE CAUSAL, AUROC SPATIAL, PLATT & DENSITÉ)
# ==============================================================================
def set_detector_nms_thresh(
    model: SiameseECCrossSEDetector,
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
    orthogonale (`CC <-> MLO`) issue d'une **autre patiente** (`empi_anon` différent, `supervise=False`).

    Préserve strictement 100 % des `image_id` `supervise=True` (invariant 1:1 exact).
    """
    rng = random.Random(int(seed))
    pool_by_view: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {"CC": [], "MLO": []}
    for p in pairs:
        empi = str(p.get("empi_anon", ""))
        for k in ("view_a", "view_b"):
            v = p.get(k)
            if isinstance(v, dict):
                cvw = "MLO" if "MLO" in str(v.get("canonical_view", "")).upper() else "CC"
                pool_by_view[cvw].append((empi, v))

    def _pick_other(empi_cur: str, target_cview: str) -> Optional[Dict[str, Any]]:
        orth = "MLO" if target_cview == "CC" else "CC"
        cands = [v for e, v in pool_by_view[orth] if e != empi_cur]
        if not cands:
            cands = [v for _, v in pool_by_view[orth]]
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
        va, vb = p.get("view_a"), p.get("view_b")
        if vb is None:
            shuffled.append(dict(p))
            continue

        sup_a = bool(va and va.get("supervise", False))
        sup_b = bool(vb and vb.get("supervise", False))
        if sup_a:
            cv_a = "MLO" if "MLO" in str(va.get("canonical_view", "")).upper() else "CC"
            fake_b = _pick_other(empi, cv_a)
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
            fake_a = _pick_other(empi, cv_b)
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


def compute_spatial_delta_s_auroc(
    samples: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int]]],
) -> Dict[str, Any]:
    """Mesure le pouvoir discriminant spatial intrinsèque de `ΔS_epi` (tokens GT vs parenchyme sain)."""
    pos_list: List[np.ndarray] = []
    neg_list: List[np.ndarray] = []
    for ds_map, par_mask, gt_boxes, (oh, ow) in samples:
        if gt_boxes is None or len(gt_boxes) == 0:
            continue
        h, w = ds_map.shape[:2]
        pm = (cv2.resize(par_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5)
        gt_mask = np.zeros((h, w), dtype=bool)
        sx = float(w) / max(float(ow), 1.0)
        sy = float(h) / max(float(oh), 1.0)
        for bx in np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4):
            x1 = max(0, min(w - 1, int(math.floor(float(bx[0]) * sx))))
            y1 = max(0, min(h - 1, int(math.floor(float(bx[1]) * sy))))
            x2 = max(x1 + 1, min(w, int(math.ceil(float(bx[2]) * sx))))
            y2 = max(y1 + 1, min(h, int(math.ceil(float(bx[3]) * sy))))
            gt_mask[y1:y2, x1:x2] = True
        pos_m = gt_mask & pm
        neg_m = (~gt_mask) & pm
        if np.any(pos_m) and np.any(neg_m):
            pos_list.append(ds_map[pos_m].astype(np.float32))
            neg_list.append(ds_map[neg_m].astype(np.float32))

    if not pos_list or not neg_list:
        return {"auroc": None, "mean_gt": None, "mean_bg": None, "delta_mean": None, "n_gt_tokens": 0, "n_bg_tokens": 0}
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
        "n_gt_tokens": int(pos_all.size),
        "n_bg_tokens": int(neg_all.size),
    }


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
    res_p4 = causal.get("residual_ratio_p4_mean") or 0.0
    auroc_ds = (causal.get("delta_s_spatial_p4") or {}).get("auroc")
    wn4 = float(gates.get("w_norm_p4", 0.0))
    wn5 = float(gates.get("w_norm_p5", 0.0))

    d_froc_off = float(on["froc_mean"]) - float(off["froc_mean"])
    d_ap50_off = float(on["ap50"]) - float(off["ap50"])
    d_sel_off = float(on["select_score"]) - float(off["select_score"])
    d_sel_shuf = float(on["select_score"]) - float(shuf["select_score"])

    notes: List[str] = []
    status = "READY_FOR_TEST"

    if max(wn4, wn5) < 0.05 or res_p4 < 0.02:
        status = "ITERATE_ARCHITECTURE"
        notes.append(f"⚠️ Pont encore très timide (w_norm={max(wn4, wn5):.3f}, ||ΔF||/||F_T||={100*res_p4:.1f}%) -> envisagez LR_BRIDGE=6e-4 ou Phase 1 (LP) plus longue.")
    elif d_sel_shuf <= 0.001:
        status = "WARN_CHECK_BEFORE_TEST"
        notes.append(f"⚠️ Bridge ON ({100*on['select_score']:.2f}%) ≈ Shuffled ({100*shuf['select_score']:.2f}%) : vérifiez si la géométrie PNL (Étape 3.5) est exploitée ou resserrez σ_d/σ_r.")
    else:
        notes.append(f"✅ Signal causal multi-vues confirmé : ON ({100*on['select_score']:.2f}%) > Shuffled ({100*shuf['select_score']:.2f}%) [+{100*d_sel_shuf:.2f} pt].")

    if d_froc_off > 0.005 and d_ap50_off < -0.008:
        if status == "READY_FOR_TEST":
            status = "WARN_CHECK_BEFORE_TEST"
        notes.append(f"⚠️ FROC monte (+{100*d_froc_off:.2f} pt vs OFF) mais AP50 recule ({100*d_ap50_off:.2f} pt) -> testez alpha_scale < 1.0 ou EC-CrossSE sur la branche cls RoI en v2.")
    elif d_sel_off > 0.0:
        notes.append(f"✅ Gain net sur Val vs Bridge OFF : ΔFROC={100*d_froc_off:+.2f} pt | ΔAP50={100*d_ap50_off:+.2f} pt | ΔSelect={100*d_sel_off:+.2f} pt.")
    else:
        if status == "READY_FOR_TEST":
            status = "WARN_CHECK_BEFORE_TEST"
        notes.append(f"⚠️ Gain Select vs Bridge OFF faible ou négatif ({100*d_sel_off:+.2f} pt) — inspectez l'audit C/D et Healthy_Spec avant de lancer Test Vierge.")

    if auroc_ds is not None:
        notes.append(f"🔎 Pouvoir discriminant intrinsèque ΔS_epi (p4, GT vs parenchyme sain) : AUROC = {auroc_ds:.4f}.")
    return {"status": status, "notes": notes}


# ==============================================================================
# 2. ORCHESTRATEURS VAL (ÉTAPE 5.5) & TEST VIERGE VERROUILLÉ (ÉTAPE 6)
# ==============================================================================
def _build_eval_model_and_loaders(cfg_dict: Dict[str, Any]):
    from src.multiview_4v.train_ec_cross_se import IpsilateralPairDataset16Bit, pair_collate_fn

    search_dirs = [Path(d) for d in cfg_dict["image_search_dirs"]]
    val_pairs = collect_ipsilateral_pairs(cfg_dict["val_exams_json"])
    test_pairs = collect_ipsilateral_pairs(cfg_dict["test_exams_json"])
    smoke_pairs = cfg_dict.get("smoke_test_pairs")
    if smoke_pairs:
        n_s = max(4, int(smoke_pairs) // 2)
        val_pairs, test_pairs = val_pairs[:n_s], test_pairs[:n_s]

    base_det, _ = build_08f_v3_base_detector(cfg_dict)
    model = SiameseECCrossSEDetector(
        base_detector=base_det,
        fpn_channels=256,
        num_heads=int(cfg_dict.get("num_heads", 4)),
        head_dim=int(cfg_dict.get("head_dim", 64)),
        gamma_init=float(cfg_dict.get("gamma_init", 0.70)),
        alpha_init=float(cfg_dict.get("alpha_init", 1.0)),
        use_out_of_band_contrast=bool(cfg_dict.get("use_out_of_band_contrast", True)),
        use_grad_checkpoint=False,
        max_kv_tokens=int(cfg_dict.get("max_kv_tokens", 2048)),
    ).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    min_t = (int(cfg_dict.get("min_size_test", 800)),)
    max_t = int(cfg_dict.get("max_size_test", 1333))
    erode = float(cfg_dict.get("skin_erosion_frac", 0.03))
    nw = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))

    val_ds = IpsilateralPairDataset16Bit(val_pairs, search_dirs, is_train=False, min_sizes=min_t, max_size=max_t, skin_erosion_frac=erode)
    test_ds = IpsilateralPairDataset16Bit(test_pairs, search_dirs, is_train=False, min_sizes=min_t, max_size=max_t, skin_erosion_frac=erode)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    return model, val_pairs, test_pairs, val_loader, test_loader, search_dirs


@torch.inference_mode()
def _eval_with_internal_metrics(
    model: SiameseECCrossSEDetector,
    pairs: Sequence[Dict[str, Any]],
    loader: DataLoader,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    collect_internal: bool = False,
    log_every_pairs: int = 50,
    desc: str = "Val Diag EC-CrossSE",
):
    from src.multiview_4v.train_ec_cross_se import (
        _collect_supervised_targets_from_pairs,
        _format_eta,
        evaluate_predictions_clinical,
    )

    model.eval()
    device = model.device
    preds_by_id: Dict[int, Dict[str, Any]] = {}
    tgts_all = _collect_supervised_targets_from_pairs(pairs)
    gt_by_id = {int(t["image_id"]): t for t in tgts_all}

    r4_list, r5_list = [], []
    ds_samples = []
    t0 = time.perf_counter()
    total_pairs = len(loader)
    step_log = max(1, int(log_every_pairs))

    for idx, batch in enumerate(loader, start=1):
        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
            outs = model.forward_pair(batch["view_a"], batch["view_b"], return_attention=collect_internal)
        for item in outs:
            iid = int(item["image_id"])
            inst = item["instances"].to("cpu")
            boxes = inst.pred_boxes.tensor.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0, 4), dtype=np.float32)
            scores = inst.scores.float().numpy().astype(np.float32) if len(inst) > 0 else np.zeros((0,), dtype=np.float32)
            preds_by_id[iid] = {"boxes": boxes, "scores": scores}

            if collect_internal and item.get("attention") is not None:
                att = item["attention"]
                if "delta_ratio_p4" in att:
                    r4_list.append(float(att["delta_ratio_p4"]))
                if "delta_ratio_p5" in att:
                    r5_list.append(float(att["delta_ratio_p5"]))
                p4a = att.get("p4")
                if p4a and not p4a.get("empty", True):
                    # Retrouve la vue correspondante pour le masque & orig_hw
                    v_match = batch["view_a"] if int(batch["view_a"]["image_id"]) == iid else batch["view_b"]
                    tg = gt_by_id.get(iid)
                    if v_match is not None and tg is not None and len(tg["boxes"]) > 0:
                        ds_samples.append((
                            p4a["delta_s_map"].numpy(),
                            v_match["anatomy"]["parenchyma_mask"],
                            tg["boxes"],
                            (int(v_match["height"]), int(v_match["width"])),
                        ))

        if idx % step_log == 0 or idx == total_pairs:
            elapsed = time.perf_counter() - t0
            sec_per_pair = elapsed / idx
            if idx == total_pairs:
                print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | Total: {_format_eta(elapsed)}", flush=True)
            else:
                eta_s = sec_per_pair * (total_pairs - idx)
                print(f"[{desc}] {idx}/{total_pairs} | {sec_per_pair:.2f}s/pair | ETA: {_format_eta(eta_s)}", flush=True)

    eval_res = evaluate_predictions_clinical(tgts_all, preds_by_id)
    internal = {
        "residual_ratio_p4_mean": round(float(np.mean(r4_list)), 4) if r4_list else None,
        "residual_ratio_p5_mean": round(float(np.mean(r5_list)), 4) if r5_list else None,
        "delta_s_spatial_p4": compute_spatial_delta_s_auroc(ds_samples) if collect_internal else None,
    }
    return eval_res, preds_by_id, tgts_all, internal


def run_val_causal_and_calibration(cfg_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Étape 5.5 — Diagnostic causal EC-CrossSE + Calibration hyperparamètres sur `Val` uniquement (zéro fuite Test)."""
    from src.multiview_4v.train_ec_cross_se import (
        IpsilateralPairDataset16Bit,
        _atomic_write_json,
        _load_trainable_state_dict,
        _save_preds_json,
        evaluate_predictions_clinical,
        pair_collate_fn,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    from src.multiview_4v.train_ec_cross_se import _resolve_amp_dtype

    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))

    model, val_pairs, _, val_loader, _, search_dirs = _build_eval_model_and_loaders(cfg_dict)
    eval_log_every = max(1, int(cfg_dict.get("eval_log_every_pairs", 50)))

    # 1. Comparaison model_best.pth vs model_final.pth sur Val
    ckpt_candidates = [name for name in ("model_best.pth", "model_final.pth") if (out_dir / name).is_file()]
    assert ckpt_candidates, f"❌ Aucun checkpoint (model_best.pth / model_final.pth) trouvé dans {out_dir}"

    ckpt_scores: Dict[str, Any] = {}
    best_ckpt_name = ckpt_candidates[0]
    best_ckpt_sel = -1.0
    for cname in ckpt_candidates:
        ck = torch.load(str(out_dir / cname), map_location="cpu", weights_only=False)
        _load_trainable_state_dict(model, ck["model"])
        model.ec_bridge.eval_alpha_scale = 1.0
        ev_c, _, _, _ = _eval_with_internal_metrics(
            model, val_pairs, val_loader, amp_enabled, amp_dtype,
            collect_internal=False, log_every_pairs=eval_log_every, desc=f"Val Ckpt {cname}",
        )
        ckpt_scores[cname] = ev_c["clinical"]
        if float(ev_c["clinical"]["select_score"]) > best_ckpt_sel:
            best_ckpt_sel = float(ev_c["clinical"]["select_score"])
            best_ckpt_name = cname

    # Recharge le checkpoint gagnant
    ck_win = torch.load(str(out_dir / best_ckpt_name), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck_win["model"])
    gates = model.ec_bridge.gate_summary()
    print(f"🏆 Checkpoint Val retenu : {best_ckpt_name} (Select={100*best_ckpt_sel:.2f}%)")

    # 2. Diagnostic causal 3 passes sur Val : Bridge ON (réel + métriques internes), Bridge OFF (0.0), Shuffled
    model.ec_bridge.eval_alpha_scale = 1.0
    ev_on, _, tgts_val, internal_on = _eval_with_internal_metrics(
        model, val_pairs, val_loader, amp_enabled, amp_dtype,
        collect_internal=True, log_every_pairs=eval_log_every, desc="Val Diag ON",
    )

    model.ec_bridge.eval_alpha_scale = 0.0
    ev_off, _, _, _ = _eval_with_internal_metrics(
        model, val_pairs, val_loader, amp_enabled, amp_dtype,
        collect_internal=False, log_every_pairs=eval_log_every, desc="Val Diag OFF",
    )

    model.ec_bridge.eval_alpha_scale = 1.0
    shuf_pairs = make_shuffled_companion_pairs(val_pairs, seed=int(cfg_dict.get("seed", 42)))
    shuf_ds = IpsilateralPairDataset16Bit(
        shuf_pairs, search_dirs, is_train=False,
        min_sizes=(int(cfg_dict.get("min_size_test", 800)),),
        max_size=int(cfg_dict.get("max_size_test", 1333)),
        skin_erosion_frac=float(cfg_dict.get("skin_erosion_frac", 0.03)),
    )
    nw = int(cfg_dict.get("num_workers", min(4, os.cpu_count() or 2)))
    shuf_loader = DataLoader(shuf_ds, batch_size=1, shuffle=False, num_workers=nw, collate_fn=pair_collate_fn)
    ev_shuf, _, _, _ = _eval_with_internal_metrics(
        model, shuf_pairs, shuf_loader, amp_enabled, amp_dtype,
        collect_internal=False, log_every_pairs=eval_log_every, desc="Val Diag Shuffled",
    )

    causal_doc = {
        "checkpoint": best_ckpt_name,
        "ckpt_comparison": ckpt_scores,
        "bridge_on": ev_on["clinical"],
        "bridge_off": ev_off["clinical"],
        "shuffled_companion": ev_shuf["clinical"],
        "residual_ratio_p4_mean": internal_on["residual_ratio_p4_mean"],
        "residual_ratio_p5_mean": internal_on["residual_ratio_p5_mean"],
        "delta_s_spatial_p4": internal_on["delta_s_spatial_p4"],
        "gates": gates,
    }
    causal_doc["architect_verdict"] = build_architect_verdict(causal_doc, gates)

    # 3. Balayage alpha_scale sur Val (verrouillé != 1.0 uniquement si gain Val >= +0.3 pt de select_score)
    alpha_grid = [float(v) for v in cfg_dict.get("val_alpha_scale_grid", (0.5, 0.75, 1.0, 1.25))]
    alpha_sweep: Dict[str, Any] = {"1.0": ev_on["clinical"]}
    for asc in alpha_grid:
        if abs(asc - 1.0) < 1e-6:
            continue
        model.ec_bridge.eval_alpha_scale = asc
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
    model.ec_bridge.eval_alpha_scale = locked_alpha_scale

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
        "schema": "ec_cross_se_val_locked_config_v1",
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

    _atomic_write_json(rep_dir / "ec_cross_se_val_causal_diagnostic.json", causal_doc)
    _atomic_write_json(rep_dir / "ec_cross_se_val_locked_config.json", locked_cfg)
    _atomic_write_json(rep_dir / "ec_cross_se_val_operating_thresholds.json", locked_val_eval["operating_thresholds"])
    _save_preds_json(locked_val_preds, rep_dir / "ec_cross_se_val_predictions.json", {"split": "val", "ckpt": best_ckpt_name, "alpha_scale": locked_alpha_scale, "nms": locked_nms})

    print("\n=== DIAGNOSTIC CAUSAL VAL (TEST VIERGE SCELLÉ) ===")
    print(f"  • Bridge ON  (réel)     : FROC={100*ev_on['clinical']['froc_mean']:.2f}% | AP50={100*ev_on['clinical']['ap50']:.2f}% | Select={100*ev_on['clinical']['select_score']:.2f}%")
    print(f"  • Bridge OFF (mono)     : FROC={100*ev_off['clinical']['froc_mean']:.2f}% | AP50={100*ev_off['clinical']['ap50']:.2f}% | Select={100*ev_off['clinical']['select_score']:.2f}%")
    print(f"  • Compagne permutée     : FROC={100*ev_shuf['clinical']['froc_mean']:.2f}% | AP50={100*ev_shuf['clinical']['ap50']:.2f}% | Select={100*ev_shuf['clinical']['select_score']:.2f}%")
    print(f"  • Ratio résiduel ||ΔF||/||F_T|| : p4={internal_on['residual_ratio_p4_mean']} | p5={internal_on['residual_ratio_p5_mean']}")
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
    from src.multiview_4v.train_ec_cross_se import (
        _atomic_write_csv,
        _atomic_write_json,
        _load_trainable_state_dict,
        _save_preds_json,
        _write_run_state,
        evaluate_model_on_pairs,
        evaluate_predictions_clinical,
    )

    out_dir = Path(cfg_dict["out_dir"])
    rep_dir = out_dir / "rapports"
    rep_dir.mkdir(parents=True, exist_ok=True)
    amp_enabled = bool(cfg_dict.get("amp_enabled", True)) and torch.cuda.is_available()
    from src.multiview_4v.train_ec_cross_se import _resolve_amp_dtype

    amp_dtype = _resolve_amp_dtype(str(cfg_dict.get("amp_dtype", "bf16")))

    locked_p = rep_dir / "ec_cross_se_val_locked_config.json"
    if not locked_p.is_file():
        print("ℹ️ ec_cross_se_val_locked_config.json absent -> exécution préalable de la calibration Val (Étape 5.5)...")
        run_val_causal_and_calibration(cfg_dict)
    locked_cfg = json.loads(locked_p.read_text(encoding="utf-8"))

    model, _, test_pairs, _, test_loader, _ = _build_eval_model_and_loaders(cfg_dict)
    eval_ckpt = out_dir / str(locked_cfg["locked_checkpoint"])
    assert eval_ckpt.is_file(), f"❌ Checkpoint verrouillé introuvable : {eval_ckpt}"
    ck_eval = torch.load(str(eval_ckpt), map_location="cpu", weights_only=False)
    _load_trainable_state_dict(model, ck_eval["model"])

    model.ec_bridge.eval_alpha_scale = float(locked_cfg.get("locked_alpha_scale", 1.0))
    locked_nms = float(locked_cfg.get("locked_nms_thresh", cfg_dict.get("nms_thresh_test", 0.35)))
    prev_nms = set_detector_nms_thresh(model, locked_nms)
    eval_log_every = max(1, int(cfg_dict.get("eval_log_every_pairs", 50)))
    test_res, test_preds = evaluate_model_on_pairs(
        model, test_pairs, test_loader, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        locked_val_thresholds=locked_cfg["operating_thresholds"],
        log_every_pairs=eval_log_every, desc="Test Vierge Locked",
    )
    restore_detector_nms_thresh(prev_nms)

    from src.multiview_4v.train_ec_cross_se import _collect_supervised_targets_from_pairs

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

    _save_preds_json(test_preds, rep_dir / "ec_cross_se_test_predictions.json", {
        "split": "test", "ckpt": eval_ckpt.name,
        "alpha_scale": float(locked_cfg.get("locked_alpha_scale", 1.0)), "nms": locked_nms,
    })

    summary = {
        "schema": "ec_cross_se_test_summary_v2",
        "exp_tag": cfg_dict.get("exp_tag", out_dir.name),
        "dataset_variant": cfg_dict.get("dataset_variant", "1class_focal"),
        "stage_epochs": cfg_dict.get("stage_epochs", [2.0, 12.0]),
        "use_out_of_band_contrast": bool(cfg_dict.get("use_out_of_band_contrast", True)),
        "eval_ckpt": eval_ckpt.name,
        "locked_alpha_scale": float(locked_cfg.get("locked_alpha_scale", 1.0)),
        "locked_nms_thresh": locked_nms,
        "locked_dense_logit_shift": round(locked_delta_cd, 4),
        "gates": model.ec_bridge.gate_summary(),
        "val_clinical": locked_cfg.get("val_clinical_locked"),
        "test_clinical": test_res["clinical"],
        "test_clinical_dense_shift": dense_shift_test_clinical,
        "test_clinical_platt": platt_test_clinical,
        "locked_test_eval": test_res["locked_test_eval"],
        "density_adaptive_test_eval": density_adaptive_rows,
        "audits": test_res["audits"],
    }
    _atomic_write_json(rep_dir / "ec_cross_se_test_summary.json", summary)
    for k, rows in test_res["audits"].items():
        if rows:
            _atomic_write_csv(pd.DataFrame(rows), rep_dir / f"ec_cross_se_test_{k}_audit.csv")
    if test_res["locked_test_eval"]:
        _atomic_write_csv(pd.DataFrame(test_res["locked_test_eval"]), rep_dir / "ec_cross_se_test_locked_eval.csv")
    if density_adaptive_rows:
        _atomic_write_csv(pd.DataFrame(density_adaptive_rows), rep_dir / "ec_cross_se_test_density_adaptive_eval.csv")

    rs_path = out_dir / "run_state.json"
    rs_old = json.loads(rs_path.read_text(encoding="utf-8")) if rs_path.is_file() else {}
    _write_run_state(
        out_dir, "eval_completed",
        int(rs_old.get("epoch", 0)), 0, float(rs_old.get("total_epochs", 0.0)),
        int(rs_old.get("global_opt_step", 0)), 2, eval_ckpt.name, rs_old.get("best_state", {}),
    )
    print("\n✅ TEST VIERGE EC-CrossSE (VERROUILLÉ VAL) :", json.dumps(test_res["clinical"], indent=2))
    if dense_shift_test_clinical:
        print(
            f"🎛️ Alignement logit C/D (δ_CD={locked_delta_cd:.2f}) Test Vierge : "
            f"FROC {100*test_res['clinical']['froc_mean']:.2f}% → {100*dense_shift_test_clinical['froc_mean']:.2f}% | "
            f"AP50 {100*dense_shift_test_clinical['ap50']:.2f}% | Can@1FP {100*dense_shift_test_clinical['cancer_sens_1.0fp']:.2f}%"
        )
    if platt_test_clinical:
        print(f"🌡️ Platt Densité Test Vierge : FROC {100*test_res['clinical']['froc_mean']:.2f}% → {100*platt_test_clinical['froc_mean']:.2f}% | AP50 {100*platt_test_clinical['ap50']:.2f}%")
    return summary
