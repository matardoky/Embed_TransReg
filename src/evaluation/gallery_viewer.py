"""Galerie visuelle continue style `08h` pour `SymRoI-XAttn` (`6 images / bloc`, sans pagination, RAM `O(1)`).

Pure CPU (OpenCV + NumPy) : zéro `matplotlib`, zéro `detectron2`, zéro `GPU` requis.
Charge un cliché 16-bit à la fois, superpose ou juxtapose les boîtes **Vérité Terrain (`GT`)**
et les prédictions **`SymRoI-XAttn`** (`6× TTA-WBF`, `Single-Pass` ou `gt_only`, compatible avec
les anciens runs `EC-CrossSE`) avec matching glouton 1:1 **`TP / FP / FN`** au seuil opératoire verrouillé sur `Val`.
"""

from __future__ import annotations

import gc
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from src.data.build_4view_manifest import collect_ipsilateral_pairs

# Palette BGR cohérente avec les notebooks 08h et 08e
_GT_CANCER_COLOR = (0, 215, 255)   # Or / Jaune vif
_GT_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Mass": (255, 229, 0),         # Cyan vif
    "Asymmetry": (120, 235, 160),  # Vert clair
    "ArchDistortion": (0, 180, 255),  # Ambre / Orange
}
_PRED_TP_COLOR = (0, 230, 64)      # Vert vif
_PRED_FP_COLOR = (50, 50, 255)     # Rouge vif

_VALID_FILTERS = (
    "all", "positives", "cancers", "negatives",
    "Mass", "Asymmetry", "ArchDistortion", "dense_cd", "non_dense_ab",
    "tp", "fp", "fn", "missed_cancers", "errors",
)
_VALID_SORTS = ("order", "cancers_first", "positives_first", "fn_first", "fp_first", "random")
_VALID_DISPLAY_MODES = ("overlay", "side_by_side")
_VALID_PRED_SOURCES = ("auto", "tta", "single", "gt_only")


def _resolve_img_path(file_name: str, search_dirs: Sequence[Union[str, Path]]) -> Optional[Path]:
    fn = str(file_name)
    for d in search_dirs:
        p = Path(d) / fn
        if p.is_file():
            return p
    return None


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


def match_preds_to_gt_froc(
    pred_boxes: Any,
    pred_scores: Any,
    gt_boxes: Any,
    gt_cancers: Sequence[bool],
    score_thresh: float,
    iou_thr: float = 0.20,
    max_dets: int = 10,
) -> Dict[str, Any]:
    """Matching glouton 1:1 `TP / FP / FN` (critère IoU FROC) après filtrage au seuil `score_thresh`."""
    pb = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4) if pred_boxes is not None else np.zeros((0, 4), dtype=np.float32)
    ps = np.asarray(pred_scores, dtype=np.float32).reshape(-1) if pred_scores is not None else np.zeros((0,), dtype=np.float32)
    gb = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4) if gt_boxes is not None else np.zeros((0, 4), dtype=np.float32)
    n_gt = len(gb)
    can_flags = [bool(gt_cancers[i]) if i < len(gt_cancers) else False for i in range(n_gt)]

    keep = ps >= float(score_thresh)
    pb, ps = pb[keep], ps[keep]
    if len(ps) > 0:
        order = np.argsort(-ps, kind="mergesort")
        if int(max_dets) > 0:
            order = order[: int(max_dets)]
        pb, ps = pb[order], ps[order]

    n_pred = len(ps)
    matched_gt = np.zeros((n_gt,), dtype=bool)
    pred_is_tp = np.zeros((n_pred,), dtype=bool)
    pred_best_iou = np.zeros((n_pred,), dtype=np.float32)
    tp_indices: List[int] = []
    fp_indices: List[int] = []

    if n_pred > 0 and n_gt > 0:
        iou_mat = _box_iou_matrix(pb, gb)
        for i in range(n_pred):
            ious_i = iou_mat[i]
            pred_best_iou[i] = float(np.max(ious_i))
            # Priorise la GT non encore appariée ayant la plus forte IoU
            best_j = -1
            best_val = -1.0
            for j in range(n_gt):
                if (not matched_gt[j]) and float(ious_i[j]) > best_val:
                    best_val = float(ious_i[j])
                    best_j = j
            if best_j >= 0 and best_val >= float(iou_thr):
                matched_gt[best_j] = True
                pred_is_tp[i] = True
                tp_indices.append(i)
            else:
                fp_indices.append(i)
    elif n_pred > 0:
        fp_indices = list(range(n_pred))

    n_tp = len(tp_indices)
    n_fp = len(fp_indices)
    n_fn = int((~matched_gt).sum())
    n_cancers = sum(1 for c in can_flags if c)
    n_cancers_tp = sum(1 for c, m in zip(can_flags, matched_gt) if c and m)
    n_cancers_fn = n_cancers - n_cancers_tp

    return {
        "tp_indices": tp_indices,
        "fp_indices": fp_indices,
        "matched_gt_mask": matched_gt,
        "pred_boxes_kept": pb,
        "pred_scores_kept": ps,
        "pred_is_tp": pred_is_tp,
        "pred_best_iou": pred_best_iou,
        "n_tp": n_tp,
        "n_fp": n_fp,
        "n_fn": n_fn,
        "n_cancers": n_cancers,
        "n_cancers_tp": n_cancers_tp,
        "n_cancers_fn": n_cancers_fn,
    }


def _load_preds_json(pred_path: Path) -> Dict[int, Dict[str, Any]]:
    doc = json.loads(pred_path.read_text(encoding="utf-8"))
    raw = doc.get("preds_by_id", doc) if isinstance(doc, dict) else {}
    out: Dict[int, Dict[str, Any]] = {}
    for k, v in raw.items():
        if not isinstance(v, dict):
            continue
        try:
            iid = int(k)
        except (TypeError, ValueError):
            continue
        out[iid] = {
            "boxes": np.asarray(v.get("boxes", []), dtype=np.float32).reshape(-1, 4),
            "scores": np.asarray(v.get("scores", []), dtype=np.float32).reshape(-1),
        }
    return out


def resolve_gallery_predictions_and_thresholds(
    out_dir: Union[str, Path],
    split: str = "test",
    pred_source: str = "auto",
    operating_mode: str = "balanced_1.0fp",
    score_thresh_override: Optional[float] = None,
    use_density_adaptive: bool = False,
    adaptive_mode: str = "adaptive_balanced_1.0fp",
    tau_ab_manual: float = 0.25,
    tau_cd_manual: float = 0.18,
) -> Dict[str, Any]:
    """Résout automatiquement le fichier de prédictions (`tta` / `single` / `gt_only`) et ses seuils Val verrouillés."""
    assert pred_source in _VALID_PRED_SOURCES, f"pred_source invalide : {pred_source}"
    rep_dir = Path(out_dir) / "rapports"

    def _pick_first(*names: str) -> Path:
        for nm in names:
            cand = rep_dir / nm
            if cand.is_file():
                return cand
        return rep_dir / names[0]

    tta_p = _pick_first(f"sym_roi_xattn_tta_{split}_predictions.json", f"ec_cross_se_tta_{split}_predictions.json")
    single_p = _pick_first(f"sym_roi_xattn_{split}_predictions.json", f"ec_cross_se_{split}_predictions.json")

    pred_path: Optional[Path] = None
    if pred_source == "auto":
        if tta_p.is_file():
            pred_source_used, pred_path = "tta", tta_p
        elif single_p.is_file():
            pred_source_used, pred_path = "single", single_p
        else:
            pred_source_used = "gt_only"
    elif pred_source == "tta":
        assert tta_p.is_file(), f"❌ Prédictions TTA introuvables : {tta_p}"
        pred_source_used, pred_path = "tta", tta_p
    elif pred_source == "single":
        assert single_p.is_file(), f"❌ Prédictions Single-Pass introuvables : {single_p}"
        pred_source_used, pred_path = "single", single_p
    else:
        pred_source_used = "gt_only"

    preds_by_id = _load_preds_json(pred_path) if pred_path is not None else {}

    # Chargement des seuils verrouillés sur Val (spécifique à la source TTA ou Single, fallback legacy EC-CrossSE)
    if pred_source_used == "tta":
        lcfg_p = _pick_first("sym_roi_xattn_tta_val_locked_config.json", "ec_cross_se_tta_val_locked_config.json")
        op_p = _pick_first("sym_roi_xattn_tta_val_operating_thresholds.json", "ec_cross_se_tta_val_operating_thresholds.json")
    else:
        lcfg_p = _pick_first("sym_roi_xattn_val_locked_config.json", "ec_cross_se_val_locked_config.json")
        op_p = _pick_first("sym_roi_xattn_val_operating_thresholds.json", "ec_cross_se_val_operating_thresholds.json")
    lcfg = json.loads(lcfg_p.read_text(encoding="utf-8")) if lcfg_p.is_file() else {}
    op_doc = lcfg.get("operating_thresholds") or (json.loads(op_p.read_text(encoding="utf-8")) if op_p.is_file() else {})
    op_pts = op_doc.get("operating_points", {})

    tau_global = 0.20
    tau_src = "défaut (0.20)"
    if score_thresh_override is not None:
        tau_global = float(score_thresh_override)
        tau_src = f"manuel={tau_global:.4f}"
    elif operating_mode in op_pts:
        tau_global = float(op_pts[operating_mode]["score_threshold"])
        tau_src = f"tau_Val({operating_mode})={tau_global:.4f}"

    eff_adaptive = bool(use_density_adaptive) and (score_thresh_override is None) and (pred_source_used != "gt_only")
    if pred_source_used == "gt_only":
        tau_ab = tau_cd = 1.01
        threshold_desc = "GT uniquement"
    elif eff_adaptive:
        amodes = ((lcfg.get("density_calibration") or {}).get("adaptive_modes")) or {}
        if adaptive_mode in amodes:
            tau_ab = float(amodes[adaptive_mode]["tau_ab"])
            tau_cd = float(amodes[adaptive_mode]["tau_cd"])
            threshold_desc = f"adaptatif({adaptive_mode}): A/B>={tau_ab:.3f}, C/D>={tau_cd:.3f}"
        else:
            tau_ab = float(tau_ab_manual)
            tau_cd = float(tau_cd_manual)
            threshold_desc = f"adaptatif(manuel): A/B>={tau_ab:.3f}, C/D>={tau_cd:.3f}"
    else:
        tau_ab = tau_cd = float(tau_global)
        threshold_desc = tau_src

    return {
        "preds_by_id": preds_by_id,
        "pred_source_used": pred_source_used,
        "pred_path": str(pred_path) if pred_path is not None else "",
        "tau_ab": round(float(tau_ab), 4),
        "tau_cd": round(float(tau_cd), 4),
        "tau_global": round(float(tau_global), 4),
        "use_density_adaptive": eff_adaptive,
        "threshold_desc": threshold_desc,
    }


def collect_gallery_records(
    exams_json_path: Union[str, Path],
    preds_by_id: Dict[int, Dict[str, Any]],
    tau_ab: float,
    tau_cd: float,
    iou_thr: float = 0.20,
    max_dets: int = 10,
) -> List[Dict[str, Any]]:
    """Collecte tous les clichés `supervise=True` (invariant 1:1 exact) avec matching `TP/FP/FN`."""
    pairs = collect_ipsilateral_pairs(exams_json_path)
    records: List[Dict[str, Any]] = []
    seen = set()
    for p in pairs:
        for key in ("view_a", "view_b"):
            v = p.get(key)
            if v is None or not bool(v.get("supervise", False)):
                continue
            iid = int(v["image_id"])
            assert iid not in seen, f"Doublon supervise=True sur image_id={iid}"
            seen.add(iid)
            tissueden = int(v.get("tissueden", 2))
            tau_used = float(tau_cd) if tissueden in (3, 4) else float(tau_ab)
            pr = preds_by_id.get(iid) or {}
            gt_boxes = list(v.get("gt_boxes", []))
            gt_cancers = list(v.get("gt_cancers", []))
            gt_subtypes = list(v.get("gt_subtypes", []))
            gt_massshapes = list(v.get("gt_massshapes", []))

            match_info = match_preds_to_gt_froc(
                pr.get("boxes"), pr.get("scores"),
                gt_boxes, gt_cancers,
                score_thresh=tau_used, iou_thr=iou_thr, max_dets=max_dets,
            )
            records.append({
                "image_id": iid,
                "file_name": str(v["file_name"]),
                "canonical_view": str(v.get("canonical_view", "CC")),
                "side": str(v.get("side", "L")),
                "tissueden": tissueden,
                "pair_mode": str(p.get("pair_mode", "unknown")),
                "gt_boxes": gt_boxes,
                "gt_cancers": gt_cancers,
                "gt_subtypes": gt_subtypes,
                "gt_massshapes": gt_massshapes,
                "tau_used": tau_used,
                "match_info": match_info,
                "n_gt": len(gt_boxes),
                "n_tp": match_info["n_tp"],
                "n_fp": match_info["n_fp"],
                "n_fn": match_info["n_fn"],
                "has_cancer": match_info["n_cancers"] > 0,
                "has_missed_cancer": match_info["n_cancers_fn"] > 0,
            })
    return records


def filter_and_sort_gallery_records(
    records: Sequence[Dict[str, Any]],
    filter_mode: str = "all",
    massshape_filter: Optional[Union[str, Sequence[str]]] = None,
    sort_mode: str = "order",
    random_seed: int = 42,
    start_index: int = 0,
    max_images: int = 0,
) -> List[Dict[str, Any]]:
    """Filtre et trie les enregistrements galerie (parité complète avec `08h` + filtres `TP/FP/FN`)."""
    assert filter_mode in _VALID_FILTERS, f"filter_mode invalide : {filter_mode}"
    assert sort_mode in _VALID_SORTS, f"sort_mode invalide : {sort_mode}"

    if massshape_filter is None:
        shape_set = None
    elif isinstance(massshape_filter, str):
        shape_set = {massshape_filter.strip().upper()}
    else:
        shape_set = {str(s).strip().upper() for s in massshape_filter}

    def _keep(rec: Dict[str, Any]) -> bool:
        subs = {str(s).strip() for s in rec.get("gt_subtypes", [])}
        shapes = {str(s).strip().upper() for s in rec.get("gt_massshapes", [])}
        if shape_set is not None and not (shapes & shape_set):
            return False
        if filter_mode == "all":
            return True
        if filter_mode == "positives":
            return rec["n_gt"] > 0
        if filter_mode == "negatives":
            return rec["n_gt"] == 0
        if filter_mode == "cancers":
            return bool(rec["has_cancer"])
        if filter_mode in ("Mass", "Asymmetry", "ArchDistortion"):
            return filter_mode in subs
        if filter_mode == "dense_cd":
            return int(rec["tissueden"]) >= 3
        if filter_mode == "non_dense_ab":
            return int(rec["tissueden"]) <= 2
        if filter_mode == "tp":
            return rec["n_tp"] > 0
        if filter_mode == "fp":
            return rec["n_fp"] > 0
        if filter_mode == "fn":
            return rec["n_fn"] > 0
        if filter_mode == "missed_cancers":
            return bool(rec["has_missed_cancer"])
        if filter_mode == "errors":
            return (rec["n_fp"] > 0) or (rec["n_fn"] > 0)
        return True

    selected = [r for r in records if _keep(r)]
    if sort_mode == "cancers_first":
        selected.sort(key=lambda r: (-int(r["has_cancer"]), -r["n_gt"], int(r["image_id"])))
    elif sort_mode == "positives_first":
        selected.sort(key=lambda r: (-r["n_gt"], int(r["image_id"])))
    elif sort_mode == "fn_first":
        selected.sort(key=lambda r: (-int(r["has_missed_cancer"]), -r["n_fn"], -int(r["has_cancer"]), -r["n_fp"], int(r["image_id"])))
    elif sort_mode == "fp_first":
        selected.sort(key=lambda r: (-r["n_fp"], -r["n_fn"], int(r["image_id"])))
    elif sort_mode == "random":
        rng = random.Random(int(random_seed))
        rng.shuffle(selected)

    if int(start_index) > 0:
        selected = selected[int(start_index) :]
    if int(max_images) > 0:
        selected = selected[: int(max_images)]
    return selected


def _draw_bbox_xyxy(
    tile: np.ndarray,
    box_xyxy: Sequence[float],
    scale: float,
    ox: int,
    oy: int,
    color: Tuple[int, int, int],
    label: str,
    thickness: int = 2,
    label_below: bool = False,
) -> None:
    th, tw = tile.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    px1 = max(0, min(tw - 1, ox + int(round(x1 * scale))))
    py1 = max(0, min(th - 1, oy + int(round(y1 * scale))))
    px2 = max(px1 + 1, min(tw - 1, ox + int(round(x2 * scale))))
    py2 = max(py1 + 1, min(th - 1, oy + int(round(y2 * scale))))
    cv2.rectangle(tile, (px1, py1), (px2, py2), color, int(thickness))
    if label:
        ty = min(th - 6, py2 + 13) if (label_below or py1 < 54) else (py1 - 5)
        cv2.putText(tile, label, (px1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(tile, label, (px1 + 1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1, cv2.LINE_AA)


def _load_normalized_panel(
    file_name: str,
    search_dirs: Sequence[Union[str, Path]],
    panel_w: int,
    panel_h: int,
    hdr_h: int = 38,
) -> Tuple[np.ndarray, Optional[Tuple[float, int, int]]]:
    """Charge un seul PNG 16-bit, normalise (p1..p99 sur >0), redimensionne et libère aussitôt la RAM."""
    avail_h = int(panel_h) - int(hdr_h)
    canvas = np.full((int(panel_h), int(panel_w), 3), 18, dtype=np.uint8)
    fp = _resolve_img_path(file_name, search_dirs)
    raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED) if fp is not None else None
    if raw is None:
        cv2.putText(canvas, "IMAGE INTROUVABLE", (24, hdr_h + avail_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (60, 60, 255), 2, cv2.LINE_AA)
        return canvas, None

    f = raw.astype(np.float32)
    if f.ndim == 3:
        f = f[:, :, 0]
    nz = f[f > 0]
    lo, hi = np.percentile(nz, (1.0, 99.0)) if nz.size else (0.0, 1.0)
    g8 = (np.clip((f - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
    del raw, f, nz

    ih, iw = g8.shape[:2]
    scale = min(int(panel_w) / max(iw, 1), avail_h / max(ih, 1))
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    small = cv2.resize(g8, (nw, nh), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    del g8, small

    ox = (int(panel_w) - nw) // 2
    oy = hdr_h + (avail_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = bgr
    del bgr
    return canvas, (scale, ox, oy)


def _draw_gt_boxes_on_canvas(canvas: np.ndarray, rec: Dict[str, Any], geom: Tuple[float, int, int], show_missed_tag: bool) -> None:
    scale, ox, oy = geom
    mi = rec["match_info"]
    matched_gt = mi["matched_gt_mask"]
    if rec["n_gt"] == 0:
        cv2.putText(canvas, "SAIN (0 GT)", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 230, 118), 2, cv2.LINE_AA)
        return
    for j, bx in enumerate(rec["gt_boxes"]):
        sub = str(rec["gt_subtypes"][j]).strip() if j < len(rec["gt_subtypes"]) else "Mass"
        shp = str(rec["gt_massshapes"][j]).strip().upper() if j < len(rec["gt_massshapes"]) else ""
        is_c = bool(rec["gt_cancers"][j]) if j < len(rec["gt_cancers"]) else False
        col = _GT_CANCER_COLOR if is_c else _GT_COLORS.get(sub, (255, 229, 0))
        short_sub = {"Mass": "Mass", "Asymmetry": "Asym", "ArchDistortion": "Arch"}.get(sub, sub[:5])
        lbl = f"{short_sub}({shp})" if shp else short_sub
        if is_c:
            lbl += "*C"
        if show_missed_tag and not bool(matched_gt[j]):
            lbl += " [RATE]"
        _draw_bbox_xyxy(canvas, bx, scale, ox, oy, col, lbl, thickness=2, label_below=False)


def _draw_pred_boxes_on_canvas(canvas: np.ndarray, rec: Dict[str, Any], geom: Tuple[float, int, int]) -> None:
    scale, ox, oy = geom
    mi = rec["match_info"]
    pb = mi["pred_boxes_kept"]
    ps = mi["pred_scores_kept"]
    is_tp = mi["pred_is_tp"]
    if len(ps) == 0 and rec["n_gt"] == 0:
        cv2.putText(canvas, "TN (0 FP)", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 230, 118), 1, cv2.LINE_AA)
        return
    for i in range(len(ps)):
        col = _PRED_TP_COLOR if bool(is_tp[i]) else _PRED_FP_COLOR
        tag = "TP" if bool(is_tp[i]) else "FP"
        lbl = f"{tag} {float(ps[i]):.2f}"
        _draw_bbox_xyxy(canvas, pb[i], scale, ox, oy, col, lbl, thickness=2, label_below=True)


def _draw_tile_header(canvas: np.ndarray, rec: Dict[str, Any], rank: int, show_preds: bool, panel_tag: str = "") -> None:
    tw, th = canvas.shape[1], canvas.shape[0]
    hdr_h = 38
    dens_idx = max(0, min(3, int(rec["tissueden"]) - 1))
    dens_lbl = "ABCD"[dens_idx]
    stat = "CANCER" if rec["has_cancer"] else ("POS" if rec["n_gt"] > 0 else "SAIN")
    if rec["has_missed_cancer"] and show_preds:
        hdr_col = (28, 28, 86)  # Rouge foncé alerte cancer raté
    elif rec["has_cancer"]:
        hdr_col = (28, 48, 64)
    elif rec["n_gt"] > 0:
        hdr_col = (36, 40, 44)
    else:
        hdr_col = (28, 48, 34)
    cv2.rectangle(canvas, (0, 0), (tw, hdr_h), hdr_col, -1)
    if show_preds:
        stats_txt = f"TP={rec['n_tp']} FN={rec['n_fn']} FP={rec['n_fp']}"
    else:
        stats_txt = f"GT={rec['n_gt']}"
    prefix = f"{panel_tag} " if panel_tag else ""
    line1 = f"{prefix}#{rank:04d} | {rec['canonical_view']} {rec['side']} | BD {dens_lbl} | {stat} | {stats_txt}"
    tau_txt = f"tau={rec['tau_used']:.2f} | " if show_preds else ""
    line2 = f"id={rec['image_id']} | {tau_txt}{str(rec['file_name'])[-30:]}"
    cv2.putText(canvas, line1, (7, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (7, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (195, 200, 205), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (tw - 1, th - 1), (75, 75, 75), 1)


def render_gallery_tile(
    rec: Dict[str, Any],
    search_dirs: Sequence[Union[str, Path]],
    rank: int,
    tile_w: int = 420,
    tile_h: int = 540,
    display_mode: str = "overlay",
    show_preds: bool = True,
) -> np.ndarray:
    """Rend une vignette `overlay` (`tile_h × tile_w`) ou `side_by_side` (`tile_h × 2·tile_w`)."""
    assert display_mode in _VALID_DISPLAY_MODES, f"display_mode invalide : {display_mode}"
    base_canvas, geom = _load_normalized_panel(rec["file_name"], search_dirs, tile_w, tile_h, hdr_h=38)

    if display_mode == "overlay" or not show_preds:
        if geom is not None:
            _draw_gt_boxes_on_canvas(base_canvas, rec, geom, show_missed_tag=show_preds)
            if show_preds:
                _draw_pred_boxes_on_canvas(base_canvas, rec, geom)
        _draw_tile_header(base_canvas, rec, rank, show_preds=show_preds)
        return base_canvas

    # Mode side_by_side : clone unique du fond normalisé (zéro double lecture disque)
    c_gt = base_canvas
    c_pr = base_canvas.copy()
    if geom is not None:
        _draw_gt_boxes_on_canvas(c_gt, rec, geom, show_missed_tag=True)
        _draw_pred_boxes_on_canvas(c_pr, rec, geom)
    _draw_tile_header(c_gt, rec, rank, show_preds=False, panel_tag="[GT]")
    _draw_tile_header(c_pr, rec, rank, show_preds=True, panel_tag="[PRED]")
    return np.hstack([c_gt, c_pr])


def build_gallery_block_grid(
    block_records: Sequence[Dict[str, Any]],
    start_rank: int,
    block_idx: int,
    total_blocks: int,
    total_selected: int,
    search_dirs: Sequence[Union[str, Path]],
    split: str,
    pred_source_used: str,
    filter_mode: str,
    threshold_desc: str,
    images_per_block: int = 6,
    grid_cols: int = 3,
    tile_w: int = 420,
    tile_h: int = 540,
    display_mode: str = "overlay",
    show_preds: bool = True,
) -> np.ndarray:
    """Assemble un bloc continu style `08h` (bannière + grille `rows × cols`)."""
    eff_tile_w = int(tile_w) * (2 if (display_mode == "side_by_side" and show_preds) else 1)
    cols = max(1, int(grid_cols))
    rows = math.ceil(max(1, int(images_per_block)) / cols)
    banner_h = 26
    grid = np.full((banner_h + rows * int(tile_h), cols * eff_tile_w, 3), 14, dtype=np.uint8)
    end_rank = start_rank + len(block_records) - 1
    banner_txt = (
        f"Bloc {block_idx:03d}/{total_blocks:03d} | Images {start_rank}..{end_rank} / {total_selected:,} "
        f"| SymRoI-XAttn ({pred_source_used}) | {split.upper()} | filtre={filter_mode} | {threshold_desc}"
    )
    cv2.rectangle(grid, (0, 0), (grid.shape[1], banner_h), (26, 30, 38), -1)
    cv2.putText(grid, banner_txt, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 245), 1, cv2.LINE_AA)

    for idx, rec in enumerate(block_records):
        r = idx // cols
        c = idx % cols
        y0 = banner_h + r * int(tile_h)
        x0 = c * eff_tile_w
        tile = render_gallery_tile(
            rec, search_dirs, start_rank + idx,
            tile_w=tile_w, tile_h=tile_h,
            display_mode=display_mode, show_preds=show_preds,
        )
        grid[y0 : y0 + int(tile_h), x0 : x0 + eff_tile_w] = tile
        del tile
    return grid


def stream_multiview_gallery(
    out_dir: Union[str, Path],
    exams_json_path: Union[str, Path],
    search_dirs: Sequence[Union[str, Path]],
    split: str = "test",
    pred_source: str = "auto",
    display_mode: str = "overlay",
    operating_mode: str = "balanced_1.0fp",
    score_thresh_override: Optional[float] = None,
    use_density_adaptive: bool = False,
    adaptive_mode: str = "adaptive_balanced_1.0fp",
    tau_ab_manual: float = 0.25,
    tau_cd_manual: float = 0.18,
    iou_match_thr: float = 0.20,
    max_dets_per_img: int = 10,
    filter_mode: str = "all",
    massshape_filter: Optional[Union[str, Sequence[str]]] = None,
    sort_mode: str = "order",
    random_seed: int = 42,
    images_per_block: int = 6,
    grid_cols: int = 3,
    tile_w: int = 420,
    tile_h: int = 540,
    jpeg_quality: int = 80,
    start_index: int = 0,
    max_images: int = 0,
    save_dir: Optional[Union[str, Path]] = None,
    display_inline: bool = True,
) -> Dict[str, Any]:
    """Point d'entrée principal : résumé clinique + streaming continu par blocs JPEG (RAM `O(1)`)."""
    resolved = resolve_gallery_predictions_and_thresholds(
        out_dir=out_dir,
        split=split,
        pred_source=pred_source,
        operating_mode=operating_mode,
        score_thresh_override=score_thresh_override,
        use_density_adaptive=use_density_adaptive,
        adaptive_mode=adaptive_mode,
        tau_ab_manual=tau_ab_manual,
        tau_cd_manual=tau_cd_manual,
    )
    show_preds = resolved["pred_source_used"] != "gt_only"
    all_records = collect_gallery_records(
        exams_json_path=exams_json_path,
        preds_by_id=resolved["preds_by_id"],
        tau_ab=resolved["tau_ab"],
        tau_cd=resolved["tau_cd"],
        iou_thr=iou_match_thr,
        max_dets=max_dets_per_img,
    )
    selected = filter_and_sort_gallery_records(
        all_records,
        filter_mode=filter_mode,
        massshape_filter=massshape_filter,
        sort_mode=sort_mode,
        random_seed=random_seed,
        start_index=start_index,
        max_images=max_images,
    )

    n_sel = len(selected)
    n_healthy = sum(1 for r in selected if r["n_gt"] == 0)
    n_pos = n_sel - n_healthy
    n_img_can = sum(1 for r in selected if r["has_cancer"])
    n_gt_tot = sum(r["n_gt"] for r in selected)
    n_tp_tot = sum(r["n_tp"] for r in selected)
    n_fn_tot = sum(r["n_fn"] for r in selected)
    n_fp_tot = sum(r["n_fp"] for r in selected)
    n_can_tot = sum(r["match_info"]["n_cancers"] for r in selected)
    n_can_tp = sum(r["match_info"]["n_cancers_tp"] for r in selected)
    n_ab = sum(1 for r in selected if int(r["tissueden"]) <= 2)
    n_cd = n_sel - n_ab

    print(f"🖼️ Galerie SymRoI-XAttn ({resolved['pred_source_used']}) | Split={split.upper()} | Mode={display_mode} | Seuil={resolved['threshold_desc']}")
    print(f"   • Sélection : {n_sel:,} / {len(all_records):,} clichés (Sains={n_healthy:,} | Pos={n_pos:,} | Cancers={n_img_can:,} | A/B={n_ab:,} | C/D={n_cd:,})")
    if show_preds:
        can_rec = (100.0 * n_can_tp / n_can_tot) if n_can_tot > 0 else 0.0
        print(f"   • Bilan FROC (IoU>={iou_match_thr:.2f}) : GT={n_gt_tot:,} | TP={n_tp_tot:,} | FN={n_fn_tot:,} | FP={n_fp_tot:,} | Rappel cancers={n_can_tp}/{n_can_tot} ({can_rec:.1f}%)")
    sub_shape = Counter()
    for r in selected:
        for j in range(r["n_gt"]):
            sub = str(r["gt_subtypes"][j]).strip() if j < len(r["gt_subtypes"]) else "Mass"
            shp = str(r["gt_massshapes"][j]).strip().upper() if j < len(r["gt_massshapes"]) else "?"
            sub_shape[(sub, shp)] += 1
    if sub_shape:
        top_ss = ", ".join(f"{s}({sh})={c}" for (s, sh), c in sorted(sub_shape.items(), key=lambda x: (-x[1], x[0]))[:8])
        print(f"   • Sous-types GT : {top_ss}")

    has_ipy = False
    IPyImage = None
    ipy_display = None
    if display_inline:
        try:
            from IPython.display import Image as _IPyImage, display as _ipy_display
            IPyImage, ipy_display = _IPyImage, _ipy_display
            has_ipy = True
        except ImportError:
            has_ipy = False

    save_path_dir: Optional[Path] = None
    if save_dir is not None:
        save_path_dir = Path(save_dir)
        save_path_dir.mkdir(parents=True, exist_ok=True)

    saved_files: List[str] = []
    n_blocks = 0
    total_jpg_bytes = 0
    t0 = time.perf_counter()

    if not selected:
        print("ℹ️ Aucune image ne correspond aux filtres sélectionnés.")
    else:
        total_blocks = math.ceil(n_sel / max(1, int(images_per_block)))
        for b_idx, start in enumerate(range(0, n_sel, max(1, int(images_per_block))), start=1):
            block_recs = selected[start : start + max(1, int(images_per_block))]
            grid = build_gallery_block_grid(
                block_records=block_recs,
                start_rank=start + 1,
                block_idx=b_idx,
                total_blocks=total_blocks,
                total_selected=n_sel,
                search_dirs=search_dirs,
                split=split,
                pred_source_used=resolved["pred_source_used"],
                filter_mode=filter_mode,
                threshold_desc=resolved["threshold_desc"],
                images_per_block=images_per_block,
                grid_cols=grid_cols,
                tile_w=tile_w,
                tile_h=tile_h,
                display_mode=display_mode,
                show_preds=show_preds,
            )
            ok_enc, buf = cv2.imencode(".jpg", grid, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
            assert ok_enc, f"❌ Échec encodage JPEG sur le bloc {b_idx}"
            del grid
            jpg_bytes = buf.tobytes()
            del buf
            total_jpg_bytes += len(jpg_bytes)

            if save_path_dir is not None:
                out_fp = save_path_dir / f"ec_gallery_{split}_{resolved['pred_source_used']}_{filter_mode}_b{b_idx:03d}.jpg"
                out_fp.write_bytes(jpg_bytes)
                saved_files.append(str(out_fp))
            if has_ipy and ipy_display is not None and IPyImage is not None:
                ipy_display(IPyImage(data=jpg_bytes, format="jpeg"))
            del jpg_bytes
            n_blocks += 1
            if b_idx % 5 == 0:
                gc.collect()
        gc.collect()
        print(
            f"✅ Terminé en {time.perf_counter() - t0:.1f}s : {n_sel:,} image(s) en {n_blocks:,} bloc(s) "
            f"({total_jpg_bytes / (1024**2):.1f} Mo JPEG)."
        )

    return {
        "pred_source_used": resolved["pred_source_used"],
        "threshold_desc": resolved["threshold_desc"],
        "n_total": len(all_records),
        "n_selected": n_sel,
        "n_blocks": n_blocks,
        "n_gt": n_gt_tot,
        "n_tp": n_tp_tot,
        "n_fn": n_fn_tot,
        "n_fp": n_fp_tot,
        "n_cancers": n_can_tot,
        "n_cancers_tp": n_can_tp,
        "total_jpg_bytes": total_jpg_bytes,
        "saved_files": saved_files,
    }
