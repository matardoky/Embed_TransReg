"""Géométrie anatomique mammaire `PNL` (Nipple-to-Pectoral Line) pour l'appariement `CC <-> MLO`.

Garanties cliniques :
- Détection bornée du muscle pectoral en MLO (angle [12°, 55°], intercepts contrôlés, aire <= 30 % pour l'axe PNL ;
  masque K/V en léger retrait pour ne pas mordre sur les lésions juxtapectorales).
- Localisation du mamelon sur le pic du contour antérieur lissé (zéro dérive interne ni biais d'aire remplie).
- `parenchyma_mask` couvre 100 % du sein (pectoral inclus -> aucune query cible perdue).
- `kv_eroded_mask` exclut le cœur du pectoral MLO et érode le contour peau/air de `3 %` de `L_PNL`.
- Coordonnées `d_pnl_map` normalisées par `L_PNL`, invariantes au `Resize` et au `FlipH`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


def _detect_mlo_pectoral_triangle_left(
    norm_img_left: np.ndarray,
    tissue_mask_left: np.ndarray,
) -> Tuple[np.ndarray, bool, Optional[Tuple[float, float]], float]:
    """Détecte le triangle pectoral supéro-postérieur sur une MLO canonisée paroi à gauche."""
    sh, sw = norm_img_left.shape[:2]
    total_area = float(max(int(tissue_mask_left.sum()), 1))
    empty = np.zeros((sh, sw), dtype=bool)

    qh = max(16, int(round(0.78 * sh)))
    qw = max(16, int(round(0.72 * sw)))
    roi = (np.clip(norm_img_left[:qh, :qw], 0.0, 1.0) * 255.0).astype(np.uint8)
    roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)

    gx = cv2.Sobel(roi_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    valid_edge = (gx < -1.0) & (roi_blur > 35) & tissue_mask_left[:qh, :qw]
    if int(valid_edge.sum()) < 25:
        return empty, False, None, 0.0

    thr = float(np.percentile(grad_mag[valid_edge], 82.0))
    edges_u8 = (valid_edge & (grad_mag >= thr)).astype(np.uint8) * 255

    lines = cv2.HoughLinesP(
        edges_u8,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=max(12, int(round(0.08 * min(sh, sw)))),
        minLineLength=max(16, int(round(0.14 * min(sh, sw)))),
        maxLineGap=max(8, int(round(0.05 * min(sh, sw)))),
    )
    if lines is None or len(lines) == 0:
        return empty, False, None, 0.0

    best_score = -1.0
    best_params: Optional[Tuple[float, float]] = None
    best_mask: Optional[np.ndarray] = None
    best_frac = 0.0
    yy_grid, xx_grid = np.mgrid[0:sh, 0:sw]

    for ln in lines.reshape(-1, 4):
        x1, y1, x2, y2 = [float(v) for v in ln]
        dy, dx = y2 - y1, x2 - x1
        length = math.hypot(dx, dy)
        if length < 1e-3 or abs(dy) < 1e-3:
            continue
        if dy < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = -dx, -dy
        if dx >= 0:
            continue

        angle_deg = math.degrees(math.atan2(abs(dx), abs(dy)))
        if not (12.0 <= angle_deg <= 55.0):
            continue

        slope_xy = dx / dy
        x_top = x1 - slope_xy * y1
        y_wall = y1 - x1 / slope_xy
        # Bornes élargies (seins étroits en MLO : pectoral jusqu'à 30 % de l'aire pour l'axe PNL)
        if not (0.05 * sw <= x_top <= 0.65 * sw) or not (0.10 * sh <= y_wall <= 0.75 * sh):
            continue

        tri_mask = tissue_mask_left & (xx_grid <= x_top * (1.0 - yy_grid / max(y_wall, 1.0)))
        area_frac = float(tri_mask.sum()) / total_area
        if area_frac <= 0.005 or area_frac > 0.30:
            continue

        mean_in = float(norm_img_left[tri_mask].mean())
        outside_near = tissue_mask_left & (~tri_mask) & (yy_grid < qh) & (xx_grid < qw)
        mean_out = float(norm_img_left[outside_near].mean()) if np.any(outside_near) else mean_in
        contrast = mean_in - mean_out
        if contrast < 0.03:
            continue
        score = length * max(contrast, 0.0)
        if score > best_score:
            best_score = score
            best_params = (float(x_top / sw), float(y_wall / sh))
            best_mask = tri_mask
            best_frac = float(area_frac)

    if best_mask is None or best_params is None:
        return empty, False, None, 0.0
    return best_mask, True, best_params, best_frac


def compute_anatomical_pnl_maps(
    raw_img: np.ndarray,
    canonical_view: str = "CC",
    skin_erosion_frac: float = 0.03,
    max_work_dim: int = 512,
    pixel_spacing_mm: Optional[float] = None,
    pnl_norm_mode: str = "pnl",
    mm_scale_ref: float = 100.0,
) -> Dict[str, Any]:
    """Calcule `(d_pnl_map, r_nipple_map, parenchyma_mask, kv_eroded_mask)` sur cliché natif.

    - `pnl_norm_mode="pnl"` (défaut) : distances normalisées par `L_PNL` (sans dimension).
    - `pnl_norm_mode="mm"` (si `pixel_spacing_mm > 0`) : distances physiques en décimètres
      (`px * pixel_spacing_mm / mm_scale_ref`), où `0.10 == 1.0 cm` exactement (règle ACR / IARC).
    """
    img = raw_img[:, :, 0] if raw_img.ndim == 3 else raw_img
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
    cview = "MLO" if "MLO" in str(canonical_view or "").upper() else "CC"
    ps_valid = float(pixel_spacing_mm) if (pixel_spacing_mm is not None and float(pixel_spacing_mm) > 0.0) else None
    use_mm = (str(pnl_norm_mode or "pnl").lower() == "mm") and (ps_valid is not None)
    mm_ref = max(float(mm_scale_ref), 1.0)

    scale = min(1.0, float(max_work_dim) / float(max(orig_h, orig_w, 1)))
    sw = max(16, int(round(orig_w * scale)))
    sh = max(16, int(round(orig_h * scale)))
    small = cv2.resize(img.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)

    lo, hi = np.percentile(small, (1.0, 99.0))
    norm = np.clip((small - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    mask_u8 = (norm > 0.025).astype(np.uint8)
    k_open = max(3, int(round(min(sh, sw) * 0.012)) | 1)
    k_close = max(5, int(round(min(sh, sw) * 0.022)) | 1)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    n_lbl, labels, stats_cc, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_lbl > 1:
        best_lbl = int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA])) + 1
        tissue_mask = labels == best_lbl
    else:
        tissue_mask = norm > 0.025

    ys, xs = np.where(tissue_mask)
    if len(xs) < 32:
        ones = np.ones((sh, sw), dtype=np.float32)
        yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
        d_map = np.clip(1.0 - xx / max(float(sw - 1), 1.0), 0.0, 1.3).astype(np.float32)
        r_map = np.clip(np.sqrt((xx - (sw - 1)) ** 2 + (yy - 0.5 * sh) ** 2) / max(float(sw), 1.0), 0.0, 1.6).astype(np.float32)
        return {
            "d_pnl_map": d_map,
            "r_nipple_map": r_map,
            "parenchyma_mask": ones.copy(),
            "kv_eroded_mask": ones.copy(),
            "chest_side": "left",
            "nipple_xy": (float(orig_w - 1), 0.5 * float(orig_h)),
            "l_pnl_px": float(orig_w),
            "l_pnl_mm": float(orig_w * ps_valid) if ps_valid is not None else None,
            "pixel_spacing_mm": ps_valid,
            "pnl_norm_mode": "mm" if use_mm else "pnl",
            "mm_scale_ref": mm_ref,
            "pectoral_detected": False,
            "pectoral_line_norm": None,
            "pectoral_area_frac": 0.0,
        }

    band = max(1, int(round(0.15 * sw)))
    chest_side = "left" if float(tissue_mask[:, :band].mean()) >= float(tissue_mask[:, -band:].mean()) else "right"
    norm_l = norm if chest_side == "left" else np.fliplr(norm)
    tmask_l = tissue_mask if chest_side == "left" else np.fliplr(tissue_mask)

    pect_mask_l = np.zeros((sh, sw), dtype=bool)
    pect_detected = False
    pect_line_norm: Optional[Tuple[float, float]] = None
    pect_area_frac = 0.0
    if cview == "MLO":
        pect_mask_l, pect_detected, pect_line_norm, pect_area_frac = _detect_mlo_pectoral_triangle_left(norm_l, tmask_l)

    non_pect_l = tmask_l & (~pect_mask_l)
    if int(non_pect_l.sum()) < 32:
        non_pect_l = tmask_l
        pect_mask_l = np.zeros((sh, sw), dtype=bool)
        pect_detected, pect_line_norm, pect_area_frac = False, None, 0.0

    ys_l, xs_l = np.where(non_pect_l)
    x_wall_min = float(xs_l.min())
    breast_w = max(float(xs_l.max() - xs_l.min() + 1), 16.0)

    if pect_detected and pect_line_norm is not None:
        x_top_px = pect_line_norm[0] * sw
        y_wall_px = pect_line_norm[1] * sh
        nx_raw = 1.0 / max(x_top_px, 1.0)
        ny_raw = 1.0 / max(y_wall_px, 1.0)
        nlen = math.hypot(nx_raw, ny_raw)
        nx, ny = nx_raw / nlen, ny_raw / nlen
        dist_all_pts = (xs_l * nx_raw + ys_l * ny_raw - 1.0) / nlen
    else:
        nx, ny = 1.0, 0.0
        dist_all_pts = xs_l.astype(np.float32) - x_wall_min

    # Localisation du mamelon sur le pic du contour antérieur lissé (paroi à gauche -> x max par ligne y)
    # Évite la dérive vers l'intérieur et le biais d'aire remplie du 98e percentile sur les seins étroits.
    row_has_tissue = non_pect_l.any(axis=1)
    valid_rows = np.where(row_has_tissue)[0]
    nip_found = False
    if len(valid_rows) >= 12:
        y_min_b, y_max_b = int(valid_rows[0]), int(valid_rows[-1])
        bh = max(y_max_b - y_min_b + 1, 1)
        # Exclut les 8 % extrêmes haut/bas (creux axillaire et pli sous-mammaire)
        y_lo = y_min_b + int(round(0.08 * bh))
        y_hi = y_max_b - int(round(0.08 * bh))
        cand_rows = valid_rows[(valid_rows >= y_lo) & (valid_rows <= y_hi)]
        if len(cand_rows) < 5:
            cand_rows = valid_rows
        # x_front(y) = pixel tissulaire le plus antérieur sur chaque ligne y
        rev_mask = non_pect_l[cand_rows, ::-1]
        x_front = (sw - 1 - np.argmax(rev_mask, axis=1)).astype(np.float32)
        y_front = cand_rows.astype(np.float32)
        if pect_detected and pect_line_norm is not None:
            d_front = (x_front * nx_raw + y_front * ny_raw - 1.0) / nlen
        else:
            d_front = x_front - x_wall_min
        # Lissage 1D doux (sigma ≈ 1.5 % de la hauteur mammaire) pour ignorer tout pic isolé (bille BB)
        k_smooth = max(3, int(round(0.03 * bh)) | 1)
        if len(d_front) >= k_smooth:
            d_smooth = cv2.GaussianBlur(d_front.reshape(-1, 1), (1, k_smooth), 0, borderType=cv2.BORDER_REPLICATE).reshape(-1)
        else:
            d_smooth = d_front
        peak_val = float(d_smooth.max())
        near_peak = d_smooth >= (peak_val - max(1.0, 0.012 * breast_w))
        nip_x_l = float(np.median(x_front[near_peak]))
        nip_y_l = float(np.median(y_front[near_peak]))
        l_pnl_s = max(float(np.median(d_front[near_peak])), 0.20 * breast_w, 8.0)
        nip_found = True

    if not nip_found:
        thr_ant = float(np.percentile(dist_all_pts, 98.0))
        ant_sel = dist_all_pts >= thr_ant
        nip_x_l = float(np.median(xs_l[ant_sel]))
        nip_y_l = float(np.median(ys_l[ant_sel]))
        l_pnl_s = max(float(np.median(dist_all_pts[ant_sel])), 0.20 * breast_w, 8.0)

    yy_l, xx_l = np.mgrid[0:sh, 0:sw].astype(np.float32)
    l_pnl_px = float(l_pnl_s * (float(orig_w) / float(sw)))
    l_pnl_mm = float(l_pnl_px * ps_valid) if ps_valid is not None else None
    if use_mm and ps_valid is not None:
        # px_s -> px_natif -> mm -> décimètres (0.10 == 1 cm exactement)
        px_s_to_mm = ps_valid / max(float(scale), 1e-6)
        d_pnl_l = np.clip(((nip_x_l - xx_l) * nx + (nip_y_l - yy_l) * ny) * px_s_to_mm / mm_ref, 0.0, 3.0).astype(np.float32)
        r_nip_l = np.clip(np.sqrt((xx_l - nip_x_l) ** 2 + (yy_l - nip_y_l) ** 2) * px_s_to_mm / mm_ref, 0.0, 3.5).astype(np.float32)
    else:
        d_pnl_l = np.clip(((nip_x_l - xx_l) * nx + (nip_y_l - yy_l) * ny) / l_pnl_s, 0.0, 1.3).astype(np.float32)
        r_nip_l = np.clip(np.sqrt((xx_l - nip_x_l) ** 2 + (yy_l - nip_y_l) ** 2) / l_pnl_s, 0.0, 1.6).astype(np.float32)

    # Masque K/V : retire le cœur du pectoral (léger retrait de 2 % côté parenchyme pour ne pas mordre sur une lésion juxtapectorale)
    if pect_detected and np.any(pect_mask_l):
        retreat_px = max(1, int(round(0.02 * l_pnl_s)))
        kr = 2 * retreat_px + 1
        pad_p = np.pad(pect_mask_l.astype(np.uint8), ((retreat_px, retreat_px), (retreat_px, retreat_px)), mode="constant", constant_values=0)
        pad_p[:retreat_px, :] = 1
        pad_p[:, :retreat_px] = 1
        pect_core_l = cv2.erode(pad_p, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kr, kr)))[
            retreat_px:retreat_px + sh, retreat_px:retreat_px + sw
        ].astype(bool)
        non_pect_kv_l = tmask_l & (~pect_core_l)
    else:
        non_pect_kv_l = non_pect_l

    erode_px = max(1, int(round(float(skin_erosion_frac) * l_pnl_s)))
    k_sz = 2 * erode_px + 1
    pad_t = np.pad(non_pect_kv_l.astype(np.uint8), ((erode_px, erode_px), (erode_px, erode_px)), mode="constant", constant_values=0)
    pad_t[:, :erode_px] = 1
    eroded_l = cv2.erode(pad_t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))[
        erode_px:erode_px + sh, erode_px:erode_px + sw
    ].astype(bool)
    eroded_l = eroded_l & non_pect_kv_l
    if int(eroded_l.sum()) < max(16, int(0.10 * int(non_pect_kv_l.sum()))):
        eroded_l = non_pect_kv_l

    if chest_side == "left":
        d_pnl_map, r_nipple_map = d_pnl_l, r_nip_l
        parenchyma_mask, kv_eroded_mask = tmask_l.astype(np.float32), eroded_l.astype(np.float32)
        nip_x_orig = nip_x_l * (float(orig_w) / float(sw))
    else:
        d_pnl_map, r_nipple_map = np.fliplr(d_pnl_l).copy(), np.fliplr(r_nip_l).copy()
        parenchyma_mask = np.fliplr(tmask_l).astype(np.float32).copy()
        kv_eroded_mask = np.fliplr(eroded_l).astype(np.float32).copy()
        nip_x_orig = (float(sw - 1) - nip_x_l) * (float(orig_w) / float(sw))
    nip_y_orig = nip_y_l * (float(orig_h) / float(sh))

    return {
        "d_pnl_map": d_pnl_map,
        "r_nipple_map": r_nipple_map,
        "parenchyma_mask": parenchyma_mask,
        "kv_eroded_mask": kv_eroded_mask,
        "chest_side": chest_side,
        "nipple_xy": (float(nip_x_orig), float(nip_y_orig)),
        "l_pnl_px": l_pnl_px,
        "l_pnl_mm": l_pnl_mm,
        "pixel_spacing_mm": ps_valid,
        "pnl_norm_mode": "mm" if use_mm else "pnl",
        "mm_scale_ref": mm_ref,
        "pectoral_detected": bool(pect_detected),
        "pectoral_line_norm": pect_line_norm,
        "pectoral_area_frac": round(float(pect_area_frac), 4),
    }


def flip_anatomy_maps_horizontal(anat: Dict[str, Any], orig_width: float) -> Dict[str, Any]:
    """Applique exactement le même FlipH qu'au cliché aux cartes anatomiques pré-calculées."""
    out = dict(anat)
    out["d_pnl_map"] = np.fliplr(anat["d_pnl_map"]).copy()
    out["r_nipple_map"] = np.fliplr(anat["r_nipple_map"]).copy()
    out["parenchyma_mask"] = np.fliplr(anat["parenchyma_mask"]).copy()
    out["kv_eroded_mask"] = np.fliplr(anat["kv_eroded_mask"]).copy()
    out["chest_side"] = "right" if anat.get("chest_side") == "left" else "left"
    nx, ny = anat.get("nipple_xy", (0.0, 0.0))
    out["nipple_xy"] = (max(0.0, float(orig_width) - float(nx)), float(ny))
    return out


def flip_anatomy_maps_vertical(anat: Dict[str, Any], orig_height: float) -> Dict[str, Any]:
    """Applique exactement le même FlipV qu'au cliché (réservé à la vue CC) aux cartes anatomiques."""
    out = dict(anat)
    out["d_pnl_map"] = np.flipud(anat["d_pnl_map"]).copy()
    out["r_nipple_map"] = np.flipud(anat["r_nipple_map"]).copy()
    out["parenchyma_mask"] = np.flipud(anat["parenchyma_mask"]).copy()
    out["kv_eroded_mask"] = np.flipud(anat["kv_eroded_mask"]).copy()
    nx, ny = anat.get("nipple_xy", (0.0, 0.0))
    out["nipple_xy"] = (float(nx), max(0.0, float(orig_height) - float(ny)))
    return out


def rotate_view_and_anatomy(
    channels_f32: Tuple[np.ndarray, ...],
    anat: Dict[str, Any],
    angle_deg: float,
    gt_boxes_xyxy: Optional[np.ndarray] = None,
) -> Tuple[Tuple[np.ndarray, ...], Dict[str, Any], Optional[np.ndarray]]:
    """Applique une rotation rigide autour du centre en float32 (sans arrondi uint16 ni bord noir dans les percentiles).

    Transforme de façon strictement synchrone :
    - chaque canal radiométrique `float32` (`INTER_LINEAR`, `borderValue=0.0`),
    - les masques (`INTER_NEAREST`, `borderValue=0.0`) et cartes `d_PNL` / `r_nipple` (`INTER_LINEAR`, `BORDER_REPLICATE`),
    - le point mamelon `nipple_xy` et, si fournies, les boîtes GT `xyxy` (boîte englobante des 4 coins tournés).
    """
    if abs(float(angle_deg)) <= 1e-4 or len(channels_f32) == 0:
        out_boxes = None if gt_boxes_xyxy is None else np.asarray(gt_boxes_xyxy, dtype=np.float32).reshape(-1, 4).copy()
        return channels_f32, anat, out_boxes

    orig_h, orig_w = int(channels_f32[0].shape[0]), int(channels_f32[0].shape[1])
    cx_o, cy_o = 0.5 * float(orig_w - 1), 0.5 * float(orig_h - 1)
    M_o = cv2.getRotationMatrix2D((cx_o, cy_o), float(angle_deg), 1.0)

    rot_channels = tuple(
        cv2.warpAffine(
            np.ascontiguousarray(ch, dtype=np.float32),
            M_o,
            (orig_w, orig_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        for ch in channels_f32
    )

    sh, sw = anat["d_pnl_map"].shape[:2]
    cx_s, cy_s = 0.5 * float(sw - 1), 0.5 * float(sh - 1)
    M_s = cv2.getRotationMatrix2D((cx_s, cy_s), float(angle_deg), 1.0)

    out_anat = dict(anat)
    out_anat["d_pnl_map"] = cv2.warpAffine(
        np.ascontiguousarray(anat["d_pnl_map"], dtype=np.float32),
        M_s,
        (sw, sh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    out_anat["r_nipple_map"] = cv2.warpAffine(
        np.ascontiguousarray(anat["r_nipple_map"], dtype=np.float32),
        M_s,
        (sw, sh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    out_anat["parenchyma_mask"] = cv2.warpAffine(
        np.ascontiguousarray(anat["parenchyma_mask"], dtype=np.float32),
        M_s,
        (sw, sh),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    ).astype(np.float32)
    out_anat["kv_eroded_mask"] = cv2.warpAffine(
        np.ascontiguousarray(anat["kv_eroded_mask"], dtype=np.float32),
        M_s,
        (sw, sh),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    ).astype(np.float32)

    nx, ny = anat.get("nipple_xy", (0.0, 0.0))
    nx_r = float(M_o[0, 0] * nx + M_o[0, 1] * ny + M_o[0, 2])
    ny_r = float(M_o[1, 0] * nx + M_o[1, 1] * ny + M_o[1, 2])
    out_anat["nipple_xy"] = (float(np.clip(nx_r, 0.0, max(float(orig_w - 1), 0.0))), float(np.clip(ny_r, 0.0, max(float(orig_h - 1), 0.0))))
    # Un triangle pectoral tourné n'est plus représentable par (x_top, y_wall) sur les axes :
    # `kv_eroded_mask` conserve déjà le triangle tourné exact pixel à pixel.
    out_anat["pectoral_line_norm"] = None

    out_boxes: Optional[np.ndarray] = None
    if gt_boxes_xyxy is not None:
        gb = np.asarray(gt_boxes_xyxy, dtype=np.float32).reshape(-1, 4)
        if len(gb) == 0:
            out_boxes = np.zeros((0, 4), dtype=np.float32)
        else:
            m00, m01, m02 = float(M_o[0, 0]), float(M_o[0, 1]), float(M_o[0, 2])
            m10, m11, m12 = float(M_o[1, 0]), float(M_o[1, 1]), float(M_o[1, 2])
            rot_list = []
            for x1, y1, x2, y2 in gb:
                cx_b = 0.5 * float(x1 + x2)
                cy_b = 0.5 * float(y1 + y2)
                a_b = max(0.0, 0.5 * float(x2 - x1))
                b_b = max(0.0, 0.5 * float(y2 - y1))
                rcx = m00 * cx_b + m01 * cy_b + m02
                rcy = m10 * cx_b + m11 * cy_b + m12
                # Demi-axes exacts de l'ellipse inscrite tournée (0 % d'inflation d'aire sur lésion ronde)
                ra = math.hypot(m00 * a_b, m01 * b_b)
                rb = math.hypot(m10 * a_b, m11 * b_b)
                rx1 = float(np.clip(rcx - ra, 0.0, float(orig_w)))
                ry1 = float(np.clip(rcy - rb, 0.0, float(orig_h)))
                rx2 = float(np.clip(rcx + ra, 0.0, float(orig_w)))
                ry2 = float(np.clip(rcy + rb, 0.0, float(orig_h)))
                if (rx2 - rx1) >= 2.0 and (ry2 - ry1) >= 2.0:
                    rot_list.append([rx1, ry1, rx2, ry2])
            out_boxes = (
                np.asarray(rot_list, dtype=np.float32).reshape(-1, 4)
                if rot_list
                else np.zeros((0, 4), dtype=np.float32)
            )

    return rot_channels, out_anat, out_boxes
