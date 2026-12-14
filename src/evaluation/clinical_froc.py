"""Clinical FROC, AP@50/25, locked Val->Test thresholds, and stratified audits (08d parity)."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def compute_ap_and_froc(
    preds_all: Sequence[Dict[str, Any]],
    tgts_all: Sequence[Dict[str, Any]],
    iou_ap: float = 0.50,
    iou_froc: float = 0.20,
    fp_rates: Sequence[float] = (0.25, 0.5, 1.0, 2.0, 4.0),
    cancer_only: bool = False,
) -> Dict[str, Any]:
    """Compute COCO-style 101-pt AP and FROC sensitivity at fixed FP/image rates (exact 08d parity)."""
    n_imgs = max(len(tgts_all), 1)
    gt_by_img: Dict[int, np.ndarray] = {}
    n_gt_total = 0
    for i, t in enumerate(tgts_all):
        boxes = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
        if cancer_only:
            mask = np.asarray(t.get("is_cancers", [False] * len(boxes)), dtype=bool)
            boxes = boxes[mask] if len(boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
        gt_by_img[i] = boxes
        n_gt_total += len(boxes)

    dets: List[Tuple[float, int, np.ndarray]] = []
    for i, p in enumerate(preds_all):
        p_boxes = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
        p_scores = np.asarray(p["scores"], dtype=np.float32).reshape(-1)
        for b, s in zip(p_boxes, p_scores):
            dets.append((float(s), i, b))
    dets.sort(key=lambda x: -x[0])

    def _match(iou_thr: float) -> Tuple[np.ndarray, np.ndarray]:
        matched = {i: np.zeros(len(gt_by_img[i]), dtype=bool) for i in range(len(tgts_all))}
        tp = np.zeros(len(dets), dtype=np.float32)
        fp = np.zeros(len(dets), dtype=np.float32)
        for di, (_, im_i, box) in enumerate(dets):
            gts = gt_by_img[im_i]
            if len(gts) == 0:
                fp[di] = 1.0
                continue
            ix1 = np.maximum(box[0], gts[:, 0])
            iy1 = np.maximum(box[1], gts[:, 1])
            ix2 = np.minimum(box[2], gts[:, 2])
            iy2 = np.minimum(box[3], gts[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_p = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
            area_g = np.maximum(0.0, (gts[:, 2] - gts[:, 0]) * (gts[:, 3] - gts[:, 1]))
            ious = inter / np.maximum(area_p + area_g - inter, 1e-6)
            bg = int(np.argmax(ious))
            if ious[bg] >= iou_thr and not matched[im_i][bg]:
                tp[di] = 1.0
                matched[im_i][bg] = True
            else:
                fp[di] = 1.0
        return np.cumsum(tp), np.cumsum(fp)

    if n_gt_total == 0:
        res: Dict[str, Any] = {
            "ap": float("nan"),
            "froc_mean": float("nan"),
            "n_gt": 0,
            "thresholds": {},
            "froc_curve": ([0.0], [0.0]),
        }
        for r in fp_rates:
            res[f"sens@{r}"] = float("nan")
        return res

    tp_ap, fp_ap = _match(iou_ap)
    rec = tp_ap / n_gt_total
    prec = tp_ap / np.maximum(tp_ap + fp_ap, 1e-6)
    ap = float(np.mean([prec[rec >= t].max() if np.any(rec >= t) else 0.0 for t in np.linspace(0.0, 1.0, 101)]))

    tp_f, fp_f = _match(iou_froc)
    fppi = np.concatenate([[0.0], fp_f / n_imgs])
    sens = np.concatenate([[0.0], tp_f / n_gt_total])
    scores_sorted = np.array([d[0] for d in dets], dtype=np.float32) if dets else np.zeros((0,), dtype=np.float32)

    sens_at: Dict[str, float] = {}
    thresh_at: Dict[str, float] = {}
    for r in fp_rates:
        idx_r = max(0, int(np.searchsorted(fppi, r, side="right")) - 1)
        sens_at[f"sens@{r}"] = float(sens[idx_r])
        thresh_at[f"tau@{r}"] = (
            float(scores_sorted[idx_r - 1]) if (idx_r > 0 and idx_r - 1 < len(scores_sorted)) else 1.0
        )

    froc_mean = float(np.mean([sens_at["sens@0.5"], sens_at["sens@1.0"], sens_at["sens@2.0"]]))
    return {
        "ap": ap,
        "froc_mean": froc_mean,
        "n_gt": n_gt_total,
        **sens_at,
        "thresholds": thresh_at,
        "froc_curve": (fppi.tolist(), sens.tolist()),
    }


def evaluate_at_fixed_threshold(
    preds_all: Sequence[Dict[str, Any]],
    tgts_all: Sequence[Dict[str, Any]],
    score_thresh: float,
    iou_froc: float = 0.20,
    cancer_only: bool = False,
) -> Dict[str, Any]:
    """Evaluate a locked score threshold (calibrated on Val) on blind Test."""
    n_imgs = max(len(tgts_all), 1)
    n_gt, n_tp, n_fp, n_healthy, n_healthy_fp_free = 0, 0, 0, 0, 0
    thr = float(score_thresh)
    for p, t in zip(preds_all, tgts_all):
        boxes_gt = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
        is_healthy_img = len(boxes_gt) == 0
        if cancer_only:
            mask_c = np.asarray(t.get("is_cancers", [False] * len(boxes_gt)), dtype=bool)
            boxes_gt = boxes_gt[mask_c] if len(boxes_gt) > 0 else np.zeros((0, 4), dtype=np.float32)
        n_gt += len(boxes_gt)
        p_boxes = np.asarray(p["boxes"], dtype=np.float32).reshape(-1, 4)
        p_scores = np.asarray(p["scores"], dtype=np.float32).reshape(-1)
        keep = p_scores >= thr
        p_boxes, p_scores = p_boxes[keep], p_scores[keep]
        if len(p_scores) > 1:
            p_boxes = p_boxes[np.argsort(-p_scores)]
        matched = np.zeros(len(boxes_gt), dtype=bool)
        img_fp = 0
        for box in p_boxes:
            if len(boxes_gt) == 0:
                img_fp += 1
                continue
            ix1 = np.maximum(box[0], boxes_gt[:, 0])
            iy1 = np.maximum(box[1], boxes_gt[:, 1])
            ix2 = np.minimum(box[2], boxes_gt[:, 2])
            iy2 = np.minimum(box[3], boxes_gt[:, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            area_p = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
            area_g = np.maximum(0.0, (boxes_gt[:, 2] - boxes_gt[:, 0]) * (boxes_gt[:, 3] - boxes_gt[:, 1]))
            ious = inter / np.maximum(area_p + area_g - inter, 1e-6)
            bg = int(np.argmax(ious))
            if ious[bg] >= iou_froc and not matched[bg]:
                n_tp += 1
                matched[bg] = True
            else:
                img_fp += 1
        n_fp += img_fp
        if is_healthy_img:
            n_healthy += 1
            if img_fp == 0:
                n_healthy_fp_free += 1

    return {
        "score_threshold": round(thr, 4),
        "realized_fppi": round(n_fp / n_imgs, 4),
        "sensitivity": round(n_tp / n_gt, 4) if n_gt > 0 else float("nan"),
        "healthy_specificity": round(n_healthy_fp_free / n_healthy, 4) if n_healthy > 0 else float("nan"),
        "n_tp": int(n_tp),
        "n_fp": int(n_fp),
        "n_gt": int(n_gt),
    }


def collect_supervised_targets(pairs_list: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract ordered target records strictly for supervise==True views (zero companion contamination)."""
    targets: List[Dict[str, Any]] = []
    seen_ids: set[int] = set()
    for pair in pairs_list:
        has_both = bool(pair.get("has_both_views", False))
        for slot in ("cc", "mlo"):
            v = pair.get(slot)
            if v is None or not bool(v.get("supervise", True)):
                continue
            im_id = int(v["image_id"])
            if im_id in seen_ids:
                raise RuntimeError(f"Duplicate supervised image_id={im_id} found across pair records")
            seen_ids.add(im_id)

            gt_b, subs, cans = [], [], []
            for a in v.get("annotations", []):
                if a.get("iscrowd", 0) != 0:
                    continue
                x, y, w, h = a["bbox"]
                gt_b.append([float(x), float(y), float(x + w), float(y + h)])
                subs.append(str(a.get("subtype_orig") or a.get("lesion_subtype") or "Mass"))
                cans.append(bool(a.get("is_cancer", False)))

            td = v.get("tissueden_clean")
            targets.append(
                {
                    "image_id": im_id,
                    "file_name": str(v.get("file_name", "")),
                    "boxes": gt_b,
                    "subtypes": subs,
                    "is_cancers": cans,
                    "tissueden": int(td) if td is not None else 2,
                    "manufacturer": str(v.get("manufacturer") or "Unknown"),
                    "canonical_view": str(v.get("canonical_view") or slot.upper()),
                    "has_both_views": has_both,
                    "is_positive": bool(v.get("is_positive", len(gt_b) > 0)),
                }
            )
    return targets


def _subset_metrics_row(label: str, sub_preds: List[Dict[str, Any]], sub_tgts: List[Dict[str, Any]]) -> Dict[str, Any]:
    m50 = compute_ap_and_froc(sub_preds, sub_tgts, iou_ap=0.50, iou_froc=0.20, cancer_only=False)
    mcan = compute_ap_and_froc(sub_preds, sub_tgts, iou_ap=0.50, iou_froc=0.20, cancer_only=True)
    n_can = sum(sum(1 for c in t.get("is_cancers", []) if c) for t in sub_tgts)
    return {
        "Strate": label,
        "N_Images": len(sub_tgts),
        "N_Lesions": int(m50["n_gt"]),
        "N_Cancers": int(n_can),
        "FROC_Mean": None if math.isnan(m50["froc_mean"]) else round(float(m50["froc_mean"]), 4),
        "Sens_1FP": None if math.isnan(m50["sens@1.0"]) else round(float(m50["sens@1.0"]), 4),
        "Cancer_Sens_1FP": None if math.isnan(mcan["sens@1.0"]) else round(float(mcan["sens@1.0"]), 4),
        "AP50": None if math.isnan(m50["ap"]) else round(float(m50["ap"]), 4),
    }


def run_stratified_audits(
    preds_all: Sequence[Dict[str, Any]],
    tgts_all: Sequence[Dict[str, Any]],
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute stratified audits: Density (A/B vs C/D & C), View (CC vs MLO), Pairing, Manufacturer, Subtypes."""
    def _filter_rows(mask: List[bool], label: str) -> Optional[Dict[str, Any]]:
        idxs = [i for i, keep in enumerate(mask) if keep]
        if not idxs:
            return None
        sp = [preds_all[i] for i in idxs]
        st = [tgts_all[i] for i in idxs]
        return _subset_metrics_row(label, sp, st)

    densite_rows = []
    for lbl, mask in (
        ("Non-Dense (A/B)", [t.get("tissueden") in (1, 2) for t in tgts_all]),
        ("Dense (C/D)", [t.get("tissueden") in (3, 4) for t in tgts_all]),
        ("Densite A (1)", [t.get("tissueden") == 1 for t in tgts_all]),
        ("Densite B (2)", [t.get("tissueden") == 2 for t in tgts_all]),
        ("Densite C (3)", [t.get("tissueden") == 3 for t in tgts_all]),
        ("Densite D (4)", [t.get("tissueden") == 4 for t in tgts_all]),
    ):
        r = _filter_rows(mask, lbl)
        if r is not None:
            densite_rows.append(r)

    view_rows = []
    for vw in ("CC", "MLO"):
        r = _filter_rows([t.get("canonical_view") == vw for t in tgts_all], vw)
        if r is not None:
            view_rows.append(r)

    pairing_rows = []
    for lbl, flag in (("Paired (CC+MLO)", True), ("Mono-view", False)):
        r = _filter_rows([bool(t.get("has_both_views")) == flag for t in tgts_all], lbl)
        if r is not None:
            pairing_rows.append(r)

    mfrs = sorted({str(t.get("manufacturer", "Unknown")) for t in tgts_all})
    mfr_rows = []
    for m in mfrs:
        r = _filter_rows([str(t.get("manufacturer", "Unknown")) == m for t in tgts_all], m)
        if r is not None and r["N_Images"] >= 5:
            mfr_rows.append(r)

    # Lesion subtype FROC breakdown
    subtype_rows = []
    all_subs = sorted({s for t in tgts_all for s in t.get("subtypes", [])})
    for sub_name in all_subs:
        sub_tgts = []
        for t in tgts_all:
            boxes = np.asarray(t["boxes"], dtype=np.float32).reshape(-1, 4)
            mask_s = np.asarray([s == sub_name for s in t.get("subtypes", [])], dtype=bool)
            boxes_s = boxes[mask_s] if len(boxes) > 0 else np.zeros((0, 4), dtype=np.float32)
            cans_s = [c for c, k in zip(t.get("is_cancers", []), mask_s) if k]
            sub_tgts.append({**t, "boxes": boxes_s, "is_cancers": cans_s})
        subtype_rows.append(_subset_metrics_row(sub_name, list(preds_all), sub_tgts))

    return {
        "densite": densite_rows,
        "view": view_rows,
        "pairing": pairing_rows,
        "manufacturer": mfr_rows,
        "subtypes": subtype_rows,
    }


def evaluate_multiview_predictions(
    pairs_gt: Sequence[Dict[str, Any]],
    preds_by_image_id: Dict[int, Dict[str, Any]],
    iou_froc: float = 0.20,
    iou_ap50: float = 0.50,
    iou_ap25: float = 0.25,
    locked_thresholds_json: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Evaluate predictions strictly over supervise==True images across pairs_gt."""
    tgts_all = collect_supervised_targets(pairs_gt)
    empty_pred = {
        "boxes": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "classes": np.zeros((0,), dtype=np.int64),
    }
    preds_all = [preds_by_image_id.get(t["image_id"], empty_pred) for t in tgts_all]

    m50 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=iou_ap50, iou_froc=iou_froc, cancer_only=False)
    m25 = compute_ap_and_froc(preds_all, tgts_all, iou_ap=iou_ap25, iou_froc=iou_froc, cancer_only=False)
    mcan = compute_ap_and_froc(preds_all, tgts_all, iou_ap=iou_ap50, iou_froc=iou_froc, cancer_only=True)

    ap50 = 0.0 if math.isnan(m50["ap"]) else float(m50["ap"])
    ap25 = 0.0 if math.isnan(m25["ap"]) else float(m25["ap"])
    froc = 0.0 if math.isnan(m50["froc_mean"]) else float(m50["froc_mean"])
    comp = 0.5 * froc + 0.5 * ap50

    clinical = OrderedDict(
        froc_mean=round(froc, 4),
        sens_0_25fp=round(0.0 if math.isnan(m50["sens@0.25"]) else m50["sens@0.25"], 4),
        sens_0_5fp=round(0.0 if math.isnan(m50["sens@0.5"]) else m50["sens@0.5"], 4),
        sens_1_0fp=round(0.0 if math.isnan(m50["sens@1.0"]) else m50["sens@1.0"], 4),
        sens_2_0fp=round(0.0 if math.isnan(m50["sens@2.0"]) else m50["sens@2.0"], 4),
        cancer_froc_mean=round(0.0 if math.isnan(mcan["froc_mean"]) else mcan["froc_mean"], 4),
        cancer_sens_0_5fp=round(0.0 if math.isnan(mcan["sens@0.5"]) else mcan["sens@0.5"], 4),
        cancer_sens_1_0fp=round(0.0 if math.isnan(mcan["sens@1.0"]) else mcan["sens@1.0"], 4),
        cancer_sens_2_0fp=round(0.0 if math.isnan(mcan["sens@2.0"]) else mcan["sens@2.0"], 4),
        ap50=round(ap50, 4),
        ap25=round(ap25, 4),
        composite=round(comp, 4),
    )

    # Normalize key spelling to exact 08d JSON summary keys as well
    clinical_08d = {
        "froc_mean": clinical["froc_mean"],
        "sens_0.25fp": clinical["sens_0_25fp"],
        "sens_0.5fp": clinical["sens_0_5fp"],
        "sens_1.0fp": clinical["sens_1_0fp"],
        "sens_2.0fp": clinical["sens_2_0fp"],
        "cancer_froc_mean": clinical["cancer_froc_mean"],
        "cancer_sens_0.5fp": clinical["cancer_sens_0_5fp"],
        "cancer_sens_1.0fp": clinical["cancer_sens_1_0fp"],
        "cancer_sens_2.0fp": clinical["cancer_sens_2_0fp"],
        "ap50": clinical["ap50"],
        "ap25": clinical["ap25"],
        "composite": clinical["composite"],
    }

    th = m50.get("thresholds", {})
    op_points = {
        "high_precision_0.25fp": {
            "target_fppi": 0.25,
            "score_threshold": round(float(th.get("tau@0.25", 0.30)), 4),
            "lesion_sens": round(float(m50.get("sens@0.25", 0.0)), 4),
        },
        "screening_0.5fp": {
            "target_fppi": 0.50,
            "score_threshold": round(float(th.get("tau@0.5", 0.22)), 4),
            "lesion_sens": round(float(m50.get("sens@0.5", 0.0)), 4),
        },
        "balanced_1.0fp": {
            "target_fppi": 1.00,
            "score_threshold": round(float(th.get("tau@1.0", 0.16)), 4),
            "lesion_sens": round(float(m50.get("sens@1.0", 0.0)), 4),
        },
        "high_recall_2.0fp": {
            "target_fppi": 2.00,
            "score_threshold": round(float(th.get("tau@2.0", 0.11)), 4),
            "lesion_sens": round(float(m50.get("sens@2.0", 0.0)), 4),
        },
    }

    locked_rows: List[Dict[str, Any]] = []
    if locked_thresholds_json and Path(locked_thresholds_json).is_file():
        ref_op = json.loads(Path(locked_thresholds_json).read_text(encoding="utf-8"))
        for mode_name, op_info in ref_op.get("operating_points", {}).items():
            tau = float(op_info.get("score_threshold", 0.30))
            ev_all = evaluate_at_fixed_threshold(preds_all, tgts_all, tau, iou_froc=iou_froc, cancer_only=False)
            ev_can = evaluate_at_fixed_threshold(preds_all, tgts_all, tau, iou_froc=iou_froc, cancer_only=True)
            locked_rows.append(
                {
                    "Mode": mode_name,
                    "Val_Target_FPPI": float(op_info.get("target_fppi", 0.0)),
                    "Locked_Tau_Val": round(tau, 4),
                    "Realized_Test_FPPI": ev_all["realized_fppi"],
                    "Test_Lesion_Sens": ev_all["sensitivity"],
                    "Test_Cancer_Sens": ev_can["sensitivity"],
                    "Healthy_Spec_0FP": ev_all["healthy_specificity"],
                }
            )

    audits = run_stratified_audits(preds_all, tgts_all)
    return {
        "n_supervised_images": len(tgts_all),
        "n_gt_lesions": int(m50["n_gt"]),
        "n_gt_cancers": int(mcan["n_gt"]),
        "clinical": clinical_08d,
        "operating_thresholds": {"operating_points": op_points},
        "locked_test_eval": locked_rows,
        "froc_all_curve": m50["froc_curve"],
        "froc_can_curve": mcan["froc_curve"],
        "audits": audits,
    }
