"""Brique 4A — Étape 1 : Extraction unique (bf16) des features 4-vues depuis 08f (DINOv2-ViTDet Cascade).

Pour chaque examen 4-vues (L_CC, R_CC, L_MLO, R_MLO) issu de `exams_4view_{train,val,test}.json` :
1. Exécute une seule passe d'inférence mono-vue `08f` par cliché disponible (parité 1:1 exacte avec 08f) ;
2. Extrait les `top-K` candidats (`score >= 0.01`, `NMS = 0.25`) : boîtes originales, logits Cascade,
   embeddings RoI `1024-d` (dernier étage `box_head` du Cascade) ;
3. Calcule la géométrie mammaire normalisée (`8` descripteurs : `logit_mono`, `r_nipple`, `d_chest`,
   `y_rel`, `area_rel`, `log_ar`, `is_mlo`, `dens_proxy`) par canonisation automatique de la paroi thoracique ;
4. Pour chaque vue supervisée possédant une vue contralatérale (`L <-> R` sur même incidence),
   projette chaque boîte candidate sur le sein opposé aligné via une grille de tolérance `3x3` (±8 %)
   en retournant horizontalement les cartes FPN si les parois thoraciques sont opposées (zéro 2e passe backbone),
   et extrait les `9` embeddings RoI `1024-d` + le score détecteur max dans la zone symétrique opposée.

Sortie : un cache `.pt` léger par split (`features_4view_{split}.pt`, embeddings stockés en `float16`)
prêt à être consommé par `train_rescorer_4a.py` en ~3 minutes d'entraînement.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

SLOTS_4V: Tuple[str, ...] = ("L_CC", "R_CC", "L_MLO", "R_MLO")

CONTRA_SLOT: Dict[str, str] = {
    "L_CC": "R_CC",
    "R_CC": "L_CC",
    "L_MLO": "R_MLO",
    "R_MLO": "L_MLO",
}

IPSI_SLOT: Dict[str, str] = {
    "L_CC": "L_MLO",
    "L_MLO": "L_CC",
    "R_CC": "R_MLO",
    "R_MLO": "R_CC",
}

# Grille 3x3 de tolérance aux déformations de compression (±8 % de la taille du sein)
GRID_3X3_SHIFTS: Tuple[Tuple[float, float], ...] = (
    (0.0, 0.0),
    (-0.08, 0.0),
    (0.08, 0.0),
    (0.0, -0.08),
    (0.0, 0.08),
    (-0.08, -0.08),
    (-0.08, 0.08),
    (0.08, -0.08),
    (0.08, 0.08),
)


def safe_logit(p: np.ndarray | torch.Tensor, eps: float = 1e-5):
    """Convertit des probabilités [0, 1] en logits stables numériquement."""
    if isinstance(p, torch.Tensor):
        pc = p.float().clamp(eps, 1.0 - eps)
        return torch.log(pc / (1.0 - pc))
    pc = np.clip(np.asarray(p, dtype=np.float32), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc)).astype(np.float32)


def compute_breast_anatomy(raw_img: np.ndarray) -> Dict[str, Any]:
    """Détecte automatiquement le masque tissulaire, le côté paroi thoracique, le mamelon et un proxy de densité.

    Fonctionne sur PNG 16-bit (`uint16`) ou 8-bit (`uint8`).
    """
    img = raw_img[:, :, 0] if raw_img.ndim == 3 else raw_img
    h, w = int(img.shape[0]), int(img.shape[1])

    # Sous-échantillonnage rapide (~512 px max) pour calcul O(ms)
    scale = min(1.0, 512.0 / max(h, w, 1))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(img.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)

    lo, hi = np.percentile(small, (1.0, 99.0))
    norm = np.clip((small - lo) / max(float(hi - lo), 1e-6), 0.0, 1.0)
    # Seuil cohérent avec 6.375 / 255 = 0.025
    mask_u8 = (norm > 0.025).astype(np.uint8)
    mask_u8 = cv2.morphologyEx(
        mask_u8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    mask_u8 = cv2.morphologyEx(
        mask_u8, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    )

    n_lbl, labels, stats_cc, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_lbl > 1:
        best = int(np.argmax(stats_cc[1:, cv2.CC_STAT_AREA])) + 1
        tissue_mask = labels == best
    else:
        tissue_mask = norm > 0.025

    ys, xs = np.where(tissue_mask)
    if len(xs) < 32:
        return {
            "width": w,
            "height": h,
            "chest_side": "left",
            "tissue_bbox": (0.0, 0.0, float(w), float(h)),
            "nipple_xy": (float(w), 0.5 * float(h)),
            "tissue_area_px": float(w * h),
            "dens_proxy": 0.25,
        }

    # 1. Côté de la paroi thoracique : compare les bandes 15 % gauche vs droite
    band = max(1, int(round(0.15 * sw)))
    left_mass = float(tissue_mask[:, :band].mean())
    right_mass = float(tissue_mask[:, -band:].mean())
    chest_side = "left" if left_mass >= right_mass else "right"

    # 2. Boîte englobante tissulaire en pixels originaux
    sx = float(w) / float(sw)
    sy = float(h) / float(sh)
    tx1 = float(xs.min()) * sx
    tx2 = float(xs.max() + 1) * sx
    ty1 = float(ys.min()) * sy
    ty2 = float(ys.max() + 1) * sy
    tx2 = max(tx2, tx1 + 16.0)
    ty2 = max(ty2, ty1 + 16.0)

    # 3. Estimation robuste du mamelon : point tissulaire le plus antérieur (98e percentile)
    if chest_side == "left":
        x_ant_thr = float(np.percentile(xs, 98.0))
        ant_sel = xs >= x_ant_thr
        nip_x = float(np.median(xs[ant_sel])) * sx
    else:
        x_ant_thr = float(np.percentile(xs, 2.0))
        ant_sel = xs <= x_ant_thr
        nip_x = float(np.median(xs[ant_sel])) * sx
    nip_y = float(np.median(ys[ant_sel])) * sy if np.any(ant_sel) else 0.5 * (ty1 + ty2)

    # 4. Proxy continu de densité fibroglandulaire (fraction de tissu au-dessus de 0.60 normalisé)
    fg_vals = norm[tissue_mask]
    dens_proxy = float((fg_vals > 0.60).mean()) if len(fg_vals) > 0 else 0.25
    tissue_area_px = float(tissue_mask.sum()) * sx * sy

    return {
        "width": w,
        "height": h,
        "chest_side": chest_side,
        "tissue_bbox": (tx1, ty1, tx2, ty2),
        "nipple_xy": (nip_x, nip_y),
        "tissue_area_px": max(tissue_area_px, 1.0),
        "dens_proxy": dens_proxy,
    }


def compute_candidate_geo_features(
    boxes_xyxy: np.ndarray,
    logits: np.ndarray,
    anatomy: Dict[str, Any],
    canonical_view: str,
) -> np.ndarray:
    """Calcule les 8 descripteurs anatomiques normalisés par candidat.

    Colonnes : [logit_mono, r_nipple, d_chest, y_rel, area_rel, log_ar, is_mlo, dens_proxy].
    """
    k = len(boxes_xyxy)
    if k == 0:
        return np.zeros((0, 8), dtype=np.float32)

    tx1, ty1, tx2, ty2 = anatomy["tissue_bbox"]
    bw = max(tx2 - tx1, 16.0)
    bh = max(ty2 - ty1, 16.0)
    nip_x, nip_y = anatomy["nipple_xy"]
    chest_side = anatomy["chest_side"]
    tissue_area = max(float(anatomy["tissue_area_px"]), 1.0)
    is_mlo = 1.0 if str(canonical_view).upper() == "MLO" else 0.0
    dens = float(anatomy["dens_proxy"])

    cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
    cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
    w_b = np.maximum(boxes_xyxy[:, 2] - boxes_xyxy[:, 0], 1.0)
    h_b = np.maximum(boxes_xyxy[:, 3] - boxes_xyxy[:, 1], 1.0)

    # Profondeur normalisée paroi thoracique (0) -> bord antérieur/mamelon (1)
    if chest_side == "left":
        d_chest = np.clip((cx - tx1) / bw, 0.0, 1.2)
    else:
        d_chest = np.clip((tx2 - cx) / bw, 0.0, 1.2)

    # Distance radiale euclidienne au mamelon, normalisée par la profondeur mammaire bw
    r_nipple = np.sqrt((cx - nip_x) ** 2 + (cy - nip_y) ** 2) / bw
    r_nipple = np.clip(r_nipple, 0.0, 2.0)

    # Position verticale normalisée dans l'enveloppe tissulaire
    y_rel = np.clip((cy - ty1) / bh, 0.0, 1.0)

    # Surface relative au tissu mammaire & log ratio d'aspect
    area_rel = np.clip((w_b * h_b) / tissue_area, 1e-5, 1.0)
    log_ar = np.clip(np.log(w_b / h_b), -2.5, 2.5)

    geo = np.stack(
        [
            logits.astype(np.float32),
            r_nipple.astype(np.float32),
            d_chest.astype(np.float32),
            y_rel.astype(np.float32),
            area_rel.astype(np.float32),
            log_ar.astype(np.float32),
            np.full((k,), is_mlo, dtype=np.float32),
            np.full((k,), dens, dtype=np.float32),
        ],
        axis=-1,
    )
    return geo


def project_boxes_to_contralateral_grid(
    boxes_t_xyxy: np.ndarray,
    anat_t: Dict[str, Any],
    anat_c: Dict[str, Any],
    shifts: Sequence[Tuple[float, float]] = GRID_3X3_SHIFTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Projette chaque boîte de la vue cible sur la vue contralatérale via les coordonnées mammaires normalisées.

    Retourne :
    - `boxes_c_native`: `(K, 9, 4)` en pixels natifs de la vue contralatérale `v_c`
    - `boxes_c_aligned`: `(K, 9, 4)` en pixels de `v_c` retournée horizontalement si `chest_side_c != chest_side_t`
      (cohérent avec des cartes FPN retournées horizontalement pour aligner le RoIAlign 7x7).
    """
    k = len(boxes_t_xyxy)
    n_s = len(shifts)
    if k == 0:
        empty = np.zeros((0, n_s, 4), dtype=np.float32)
        return empty, empty

    tx1, ty1, tx2, ty2 = anat_t["tissue_bbox"]
    bw_t, bh_t = max(tx2 - tx1, 16.0), max(ty2 - ty1, 16.0)
    cx1, cy1, cx2, cy2 = anat_c["tissue_bbox"]
    bw_c, bh_c = max(cx2 - cx1, 16.0), max(cy2 - cy1, 16.0)
    wc, hc = float(anat_c["width"]), float(anat_c["height"])

    # Coordonnées relatives [0, 1] dans le repère paroi-thoracique de v_t
    if anat_t["chest_side"] == "left":
        u1 = (boxes_t_xyxy[:, 0] - tx1) / bw_t
        u2 = (boxes_t_xyxy[:, 2] - tx1) / bw_t
    else:
        u1 = (tx2 - boxes_t_xyxy[:, 2]) / bw_t
        u2 = (tx2 - boxes_t_xyxy[:, 0]) / bw_t
    v1 = (boxes_t_xyxy[:, 1] - ty1) / bh_t
    v2 = (boxes_t_xyxy[:, 3] - ty1) / bh_t

    u_c = 0.5 * (u1 + u2)
    v_c = 0.5 * (v1 + v2)
    du = np.maximum(u2 - u1, 0.03)
    dv = np.maximum(v2 - v1, 0.03)

    boxes_native = np.zeros((k, n_s, 4), dtype=np.float32)
    for si, (su, sv) in enumerate(shifts):
        uu1 = np.clip(u_c + su - 0.5 * du, 0.0, 0.98)
        uu2 = np.clip(u_c + su + 0.5 * du, 0.02, 1.0)
        vv1 = np.clip(v_c + sv - 0.5 * dv, 0.0, 0.98)
        vv2 = np.clip(v_c + sv + 0.5 * dv, 0.02, 1.0)
        uu2 = np.maximum(uu2, uu1 + 0.02)
        vv2 = np.maximum(vv2, vv1 + 0.02)

        if anat_c["chest_side"] == "left":
            x1 = np.clip(cx1 + uu1 * bw_c, 0.0, wc - 2.0)
            x2 = np.clip(cx1 + uu2 * bw_c, 1.0, wc)
        else:
            x1 = np.clip(cx2 - uu2 * bw_c, 0.0, wc - 2.0)
            x2 = np.clip(cx2 - uu1 * bw_c, 1.0, wc)
        y1 = np.clip(cy1 + vv1 * bh_c, 0.0, hc - 2.0)
        y2 = np.clip(cy1 + vv2 * bh_c, 1.0, hc)
        x2 = np.maximum(x2, x1 + 2.0)
        y2 = np.maximum(y2, y1 + 2.0)

        boxes_native[:, si, 0] = x1
        boxes_native[:, si, 1] = y1
        boxes_native[:, si, 2] = x2
        boxes_native[:, si, 3] = y2

    need_flip = anat_c["chest_side"] != anat_t["chest_side"]
    if need_flip:
        boxes_aligned = boxes_native.copy()
        boxes_aligned[:, :, 0] = np.clip(wc - boxes_native[:, :, 2], 0.0, wc - 2.0)
        boxes_aligned[:, :, 2] = np.clip(wc - boxes_native[:, :, 0], 1.0, wc)
        boxes_aligned[:, :, 2] = np.maximum(boxes_aligned[:, :, 2], boxes_aligned[:, :, 0] + 2.0)
    else:
        boxes_aligned = boxes_native.copy()

    return boxes_native, boxes_aligned


def compute_contra_zone_max_logit(
    boxes_c_center_native: np.ndarray,
    det_boxes_c: np.ndarray,
    det_logits_c: np.ndarray,
    anat_c: Dict[str, Any],
    iou_thr: float = 0.08,
    dist_thr: float = 0.16,
    default_logit: float = -4.5,
) -> np.ndarray:
    """Pour chaque boîte projetée sur le sein opposé, trouve le meilleur score détecteur dans la zone symétrique."""
    k = len(boxes_c_center_native)
    out = np.full((k,), float(default_logit), dtype=np.float32)
    if k == 0 or len(det_boxes_c) == 0:
        return out

    cx1, cy1, cx2, cy2 = anat_c["tissue_bbox"]
    bw_c = max(cx2 - cx1, 16.0)
    bh_c = max(cy2 - cy1, 16.0)

    dc_x = 0.5 * (det_boxes_c[:, 0] + det_boxes_c[:, 2])
    dc_y = 0.5 * (det_boxes_c[:, 1] + det_boxes_c[:, 3])
    area_d = np.maximum(0.0, (det_boxes_c[:, 2] - det_boxes_c[:, 0]) * (det_boxes_c[:, 3] - det_boxes_c[:, 1]))

    for i in range(k):
        b = boxes_c_center_native[i]
        ix1 = np.maximum(b[0], det_boxes_c[:, 0])
        iy1 = np.maximum(b[1], det_boxes_c[:, 1])
        ix2 = np.minimum(b[2], det_boxes_c[:, 2])
        iy2 = np.minimum(b[3], det_boxes_c[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_b = max(0.0, float((b[2] - b[0]) * (b[3] - b[1])))
        ious = inter / np.maximum(area_b + area_d - inter, 1e-6)

        bc_x, bc_y = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        norm_dist = np.sqrt(((bc_x - dc_x) / bw_c) ** 2 + ((bc_y - dc_y) / bh_c) ** 2)

        hit = (ious >= iou_thr) | (norm_dist <= dist_thr)
        if np.any(hit):
            out[i] = float(det_logits_c[hit].max())
    return out


def pool_roi_embeddings_from_fpn(
    roi_heads: nn.Module,
    fpn_features: Dict[str, torch.Tensor],
    boxes_resized_xyxy: torch.Tensor,
    box_in_features: Sequence[str] = ("p2", "p3", "p4", "p5"),
    flip_fpn_horz: bool = False,
) -> torch.Tensor:
    """Extrait les embeddings RoI (1024-d) depuis un dict FPN et des boîtes en coordonnées redimensionnées.

    Compatible Detectron2 `CascadeROIHeads` (`box_head` est une `ModuleList`) et `StandardROIHeads`.
    """
    if boxes_resized_xyxy.numel() == 0:
        # Déduit la dimension de sortie de la box_head
        head = roi_heads.box_head[-1] if isinstance(roi_heads.box_head, nn.ModuleList) else roi_heads.box_head
        out_dim = int(getattr(getattr(head, "output_shape", None), "channels", 1024))
        return torch.zeros((0, out_dim), dtype=torch.float32, device=boxes_resized_xyxy.device)

    from detectron2.structures import Boxes

    feat_list = [
        torch.flip(fpn_features[k], dims=[-1]) if flip_fpn_horz else fpn_features[k]
        for k in box_in_features
    ]
    pooled = roi_heads.box_pooler(feat_list, [Boxes(boxes_resized_xyxy)])
    head = roi_heads.box_head[-1] if isinstance(roi_heads.box_head, nn.ModuleList) else roi_heads.box_head
    emb = head(pooled)
    return emb.float()


def resolve_image_path(file_name: str, search_dirs: Sequence[Path]) -> Optional[Path]:
    for d in search_dirs:
        cand = d / file_name
        if cand.is_file():
            return cand
    return None


def build_dual_16bit_tensor_from_raw(
    raw_img: np.ndarray,
    min_size_test: int = 1024,
    max_size_test: int = 1536,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """Construit le tenseur 6 canaux float32 (`dual_16bit`) et redimensionne exactement comme `08f` Test.

    Canaux 0..2 : linéaire 16-bit global [p1, p99] x3 (pour DINOv2)
    Canaux 3..5 : multi-fenêtrage [CLAHE-16, Dense-FG, Global] (pour SpatialPriorModule)
    """
    img = raw_img[:, :, 0] if raw_img.ndim == 3 else raw_img
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])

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

    # Redimensionnement identique à ResizeShortestEdge(min_size_test, max_size_test) de Detectron2
    scale = float(min_size_test) / float(min(orig_h, orig_w))
    if max(orig_h, orig_w) * scale > max_size_test:
        scale = float(max_size_test) / float(max(orig_h, orig_w))
    new_h = int(round(orig_h * scale))
    new_w = int(round(orig_w * scale))

    ch_r_rs = cv2.resize(ch_r, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    ch_g_rs = cv2.resize(ch_g, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    ch_b_rs = cv2.resize(ch_b, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # Stack 6 canaux CHW : [Linear x3, CLAHE16, Dense-FG, Global]
    arr6 = np.stack([ch_r_rs, ch_r_rs, ch_r_rs, ch_b_rs, ch_g_rs, ch_r_rs], axis=0)
    tensor6 = torch.from_numpy(arr6)
    return tensor6, (orig_h, orig_w), (new_h, new_w)



def build_native_08f_test_mapper(cfg: Any, params: Dict[str, Any]):
    """Instancie `ViTDetDatasetMapper16Bit` (parité bit-à-bit exacte avec 08f) si disponible."""
    try:
        from detectron2.data import detection_utils as utils
        from mapper_16bit import ViTDetDatasetMapper16Bit

        return ViTDetDatasetMapper16Bit(
            augmentation=utils.build_augmentation(cfg, is_train=False),
            is_train=False,
            input_mode=str(params.get("input_mode", "dual_16bit")),
            fallback_img_dir=str(params.get("fallback_img_dir", "")),
        )
    except Exception:
        return None


def prepare_dual_16bit_input(
    raw_img: np.ndarray,
    img_path: Optional[Path] = None,
    native_mapper: Any = None,
    min_size_test: int = 1024,
    max_size_test: int = 1536,
) -> Tuple[torch.Tensor, Tuple[int, int], Tuple[int, int]]:
    """Prépare le tenseur 6 canaux en privilégiant `ViTDetDatasetMapper16Bit` (parité 100 % 08f)."""
    orig_h, orig_w = int(raw_img.shape[0]), int(raw_img.shape[1])
    if native_mapper is not None and img_path is not None and Path(img_path).is_file():
        try:
            mapped = native_mapper(
                {"file_name": str(img_path), "height": orig_h, "width": orig_w, "image_id": 0}
            )
            t = mapped["image"]
            if isinstance(t, torch.Tensor) and t.ndim == 3:
                return t.float(), (orig_h, orig_w), (int(t.shape[1]), int(t.shape[2]))
        except Exception:
            pass
    return build_dual_16bit_tensor_from_raw(
        raw_img, min_size_test=min_size_test, max_size_test=max_size_test
    )


def load_08f_detector(
    run_dir: Path,
    work_mod_dir: Path,
    ckpt_name: str = "model_best.pth",
    nms_thresh_override: Optional[float] = None,
    score_thresh_override: Optional[float] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Charge le détecteur 08f (v1 ou v2) depuis son `vitdet16_run_params.json` et `model_best.pth`."""
    if str(work_mod_dir) not in sys.path:
        sys.path.insert(0, str(work_mod_dir))

    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.modeling import build_model
    import dinov2_vitdet_backbone  # noqa: F401
    import run_vitdet16_embed

    params_path = run_dir / "vitdet16_run_params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    if nms_thresh_override is not None:
        params["nms_thresh_test"] = float(nms_thresh_override)
    if score_thresh_override is not None:
        params["score_thresh_test"] = float(score_thresh_override)

    cfg = run_vitdet16_embed.build_vitdet_cfg(params)
    model = build_model(cfg)
    ckpt_path = run_dir / ckpt_name
    DetectionCheckpointer(model).load(str(ckpt_path))
    if hasattr(model.backbone, "set_lp_frozen"):
        model.backbone.set_lp_frozen(False)
    model.eval()
    model._native_08f_mapper = build_native_08f_test_mapper(cfg, params)
    return model, params


@torch.inference_mode()
def run_single_view_08f(
    model: nn.Module,
    raw_img: np.ndarray,
    min_size_test: int = 1024,
    max_size_test: int = 1536,
    top_k: int = 20,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    img_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Passe unique 08f sur un cliché : renvoie détections top-K, embeddings RoI 1024-d, et cartes FPN."""
    from detectron2.modeling.postprocessing import detector_postprocess

    tensor6, (orig_h, orig_w), (new_h, new_w) = prepare_dual_16bit_input(
        raw_img,
        img_path=img_path,
        native_mapper=getattr(model, "_native_08f_mapper", None),
        min_size_test=min_size_test,
        max_size_test=max_size_test,
    )
    device = model.device
    batched_input = [{"image": tensor6.to(device=device), "height": orig_h, "width": orig_w}]

    with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
        images = model.preprocess_image(batched_input)
        features = model.backbone(images.tensor)
        proposals, _ = model.proposal_generator(images, features, None)
        results_resized, _ = model.roi_heads(images, features, proposals, None)

    inst_rs = results_resized[0]
    if len(inst_rs) > top_k:
        inst_rs = inst_rs[:top_k]

    # Extraction des embeddings RoI 1024-d directement sur les boîtes redimensionnées finales
    box_in_feats = tuple(getattr(model.roi_heads, "box_in_features", ("p2", "p3", "p4", "p5")))
    if len(inst_rs) > 0:
        boxes_rs = inst_rs.pred_boxes.tensor.float()
        with torch.amp.autocast("cuda", enabled=amp_enabled and device.type == "cuda", dtype=amp_dtype):
            emb = pool_roi_embeddings_from_fpn(
                model.roi_heads, features, boxes_rs, box_in_features=box_in_feats, flip_fpn_horz=False
            )
        inst_orig = detector_postprocess(inst_rs, orig_h, orig_w)
        boxes_orig = inst_orig.pred_boxes.tensor.detach().cpu().numpy().astype(np.float32)
        scores = inst_orig.scores.detach().cpu().numpy().astype(np.float32)
        emb_np = emb.detach().cpu().numpy().astype(np.float16)
    else:
        boxes_orig = np.zeros((0, 4), dtype=np.float32)
        scores = np.zeros((0,), dtype=np.float32)
        emb_np = np.zeros((0, 1024), dtype=np.float16)

    logits = safe_logit(scores)
    return {
        "boxes": boxes_orig,
        "scores": scores,
        "logits": logits,
        "emb": emb_np,
        "fpn_features": {k: features[k].detach() for k in box_in_feats},
        "orig_hw": (orig_h, orig_w),
        "resized_hw": (new_h, new_w),
        "padded_hw": (int(images.tensor.shape[-2]), int(images.tensor.shape[-1])),
        "box_in_features": box_in_feats,
    }


def extract_split_features(
    model: nn.Module,
    exams_json_path: Path,
    search_dirs: Sequence[Path],
    output_pt_path: Path,
    split_name: str,
    min_size_test: int = 1024,
    max_size_test: int = 1536,
    top_k: int = 20,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.bfloat16,
    max_exams: Optional[int] = None,
) -> Dict[str, Any]:
    """Extrait et sauvegarde en cache `.pt` toutes les features 4-vues pour un split (`train`/`val`/`test`)."""
    data = json.loads(exams_json_path.read_text(encoding="utf-8"))
    exams = data.get("exams", [])
    if max_exams is not None:
        exams = exams[: int(max_exams)]

    cached_exams: List[Dict[str, Any]] = []
    n_sup_views = 0
    n_with_contra = 0
    n_with_ipsi = 0
    n_missing_files = 0

    for ex in tqdm(exams, desc=f"Extract 4V [{split_name}]"):
        views_meta = ex.get("views", {})
        per_slot_runtime: Dict[str, Dict[str, Any]] = {}

        # 1. Passe unique 08f sur chaque vue présente dans cet examen (max 4 vues)
        for slot in SLOTS_4V:
            vm = views_meta.get(slot)
            if vm is None:
                continue
            fp = resolve_image_path(vm["file_name"], search_dirs)
            if fp is None:
                n_missing_files += 1
                continue
            raw_img = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            if raw_img is None:
                n_missing_files += 1
                continue

            anat = compute_breast_anatomy(raw_img)
            det = run_single_view_08f(
                model=model,
                raw_img=raw_img,
                min_size_test=min_size_test,
                max_size_test=max_size_test,
                top_k=top_k,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                img_path=fp,
            )
            geo = compute_candidate_geo_features(
                boxes_xyxy=det["boxes"],
                logits=det["logits"],
                anatomy=anat,
                canonical_view=vm.get("canonical_view", "CC" if "CC" in slot else "MLO"),
            )
            per_slot_runtime[slot] = {
                "meta": vm,
                "anat": anat,
                "det": det,
                "geo": geo,
            }

        # 2. Extraction contralatérale 3x3 (uniquement pour les vues supervisées) & sérialisation légère
        saved_views: Dict[str, Optional[Dict[str, Any]]] = {}
        for slot in SLOTS_4V:
            rt = per_slot_runtime.get(slot)
            if rt is None:
                saved_views[slot] = None
                continue

            vm = rt["meta"]
            det = rt["det"]
            anat = rt["anat"]
            k = len(det["boxes"])
            supervise = bool(vm.get("supervise", False))

            contra_embs_grid = None
            contra_max_logit = None
            has_contra = False

            if supervise:
                n_sup_views += 1
                c_slot = CONTRA_SLOT[slot]
                i_slot = IPSI_SLOT[slot]
                if i_slot in per_slot_runtime:
                    n_with_ipsi += 1

                c_rt = per_slot_runtime.get(c_slot)
                if c_rt is not None and k > 0:
                    has_contra = True
                    n_with_contra += 1
                    c_det = c_rt["det"]
                    c_anat = c_rt["anat"]

                    # Projection géométrique des K boîtes sur la grille 3x3 du sein opposé
                    boxes_c_native, boxes_c_aligned = project_boxes_to_contralateral_grid(
                        det["boxes"], anat, c_anat, shifts=GRID_3X3_SHIFTS
                    )
                    contra_max_logit = compute_contra_zone_max_logit(
                        boxes_c_center_native=boxes_c_native[:, 0, :],
                        det_boxes_c=c_det["boxes"],
                        det_logits_c=c_det["logits"],
                        anat_c=c_anat,
                    )

                    # Conversion pixels originaux de v_c -> coordonnées FPN redimensionnées de v_c
                    oh_c, ow_c = c_det["orig_hw"]
                    nh_c, nw_c = c_det["resized_hw"]
                    pad_h_c, pad_w_c = c_det["padded_hw"]
                    sx_c = float(nw_c) / max(float(ow_c), 1.0)
                    sy_c = float(nh_c) / max(float(oh_c), 1.0)
                    need_flip = c_anat["chest_side"] != anat["chest_side"]

                    # Si on retourne horizontalement le tenseur FPN (de largeur pad_w_c),
                    # l'abscisse x dans [0, nw_c] devient [pad_w_c - x2, pad_w_c - x1].
                    b_rs = boxes_c_native.reshape(-1, 4).copy()
                    b_rs[:, [0, 2]] *= sx_c
                    b_rs[:, [1, 3]] *= sy_c
                    if need_flip:
                        x1_f = np.clip(float(pad_w_c) - b_rs[:, 2], 0.0, float(pad_w_c - 2))
                        x2_f = np.clip(float(pad_w_c) - b_rs[:, 0], 1.0, float(pad_w_c))
                        b_rs[:, 0] = x1_f
                        b_rs[:, 2] = np.maximum(x2_f, x1_f + 2.0)

                    b_rs_t = torch.from_numpy(b_rs).to(device=model.device, dtype=torch.float32)
                    with torch.amp.autocast(
                        "cuda", enabled=amp_enabled and model.device.type == "cuda", dtype=amp_dtype
                    ):
                        c_emb_flat = pool_roi_embeddings_from_fpn(
                            model.roi_heads,
                            c_det["fpn_features"],
                            b_rs_t,
                            box_in_features=c_det["box_in_features"],
                            flip_fpn_horz=need_flip,
                        )
                    contra_embs_grid = (
                        c_emb_flat.detach().cpu().numpy().astype(np.float16).reshape(k, len(GRID_3X3_SHIFTS), -1)
                    )
                else:
                    # Pas de vue contralatérale (ou 0 détection) -> zéros propres + flag has_contra=False
                    emb_dim = det["emb"].shape[-1] if det["emb"].ndim == 2 else 1024
                    contra_embs_grid = np.zeros((k, len(GRID_3X3_SHIFTS), emb_dim), dtype=np.float16)
                    contra_max_logit = np.full((k,), -4.5, dtype=np.float32)

            # GT en xyxy uniquement pour supervise=True
            gt_boxes, gt_cancers, gt_subtypes, gt_massshapes = [], [], [], []
            if supervise:
                for a in vm.get("annotations", []):
                    if a.get("iscrowd", 0) != 0:
                        continue
                    x, y, bw_a, bh_a = a["bbox"]
                    gt_boxes.append([float(x), float(y), float(x + bw_a), float(y + bh_a)])
                    gt_cancers.append(bool(a.get("is_cancer", False)))
                    gt_subtypes.append(str(a.get("subtype_orig") or a.get("lesion_subtype") or "Mass"))
                    gt_massshapes.append(str(a.get("massshape") or ""))

            entry: Dict[str, Any] = {
                "image_id": int(vm.get("image_id", -1)),
                "file_name": str(vm.get("file_name", "")),
                "supervise": supervise,
                "canonical_view": str(vm.get("canonical_view", "CC" if "CC" in slot else "MLO")),
                "side": str(vm.get("side", slot[0])),
                "tissueden": int(vm["tissueden_clean"]) if vm.get("tissueden_clean") is not None else 2,
                "manufacturer": str(vm.get("manufacturer") or "Unknown"),
                "chest_side": anat["chest_side"],
                "boxes": torch.from_numpy(det["boxes"]),          # (K, 4) float32
                "scores": torch.from_numpy(det["scores"]),        # (K,) float32
                "logits": torch.from_numpy(det["logits"]),        # (K,) float32
                "geo": torch.from_numpy(rt["geo"]),               # (K, 8) float32
                "emb": torch.from_numpy(det["emb"]),              # (K, 1024) float16
            }
            if supervise:
                entry.update(
                    {
                        "has_contra": bool(has_contra),
                        "contra_embs_grid": torch.from_numpy(contra_embs_grid),   # (K, 9, 1024) float16
                        "contra_max_logit": torch.from_numpy(contra_max_logit),   # (K,) float32
                        "gt_boxes": torch.tensor(gt_boxes, dtype=torch.float32).reshape(-1, 4),
                        "gt_cancers": gt_cancers,
                        "gt_subtypes": gt_subtypes,
                        "gt_massshapes": gt_massshapes,
                    }
                )
            saved_views[slot] = entry

        # Libère explicitement les cartes FPN GPU après chaque examen
        per_slot_runtime.clear()

        cached_exams.append(
            {
                "exam_id": ex.get("exam_id", ""),
                "empi_anon": ex.get("empi_anon", ""),
                "acc_anon": ex.get("acc_anon", ""),
                "record_type": ex.get("record_type", "primary_4view"),
                "has_all_4_views": bool(ex.get("has_all_4_views", False)),
                "has_bilateral": bool(ex.get("has_bilateral", False)),
                "has_ipsilateral": bool(ex.get("has_ipsilateral", False)),
                "views": saved_views,
            }
        )

    payload = {
        "schema": "embed_4view_features_4a_v1",
        "split": split_name,
        "top_k": int(top_k),
        "n_exams": len(cached_exams),
        "n_supervised_views": int(n_sup_views),
        "n_with_contra": int(n_with_contra),
        "n_with_ipsi": int(n_with_ipsi),
        "n_missing_files": int(n_missing_files),
        "exams": cached_exams,
    }
    output_pt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_pt_path.with_suffix(".pt.tmp")
    torch.save(payload, str(tmp_path))
    os.replace(str(tmp_path), str(output_pt_path))
    return {k: v for k, v in payload.items() if k != "exams"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extrait les features 4-vues 08f pour la Brique 4A.")
    p.add_argument("--run-dir", type=Path, required=True, help="Dossier du run 08f (contenant model_best.pth et vitdet16_run_params.json).")
    p.add_argument("--work-mod-dir", type=Path, default=Path("/content/vitdet16_embed"), help="Dossier des modules python 08f.")
    p.add_argument("--manifest-4v", type=Path, required=True, help="Chemin vers manifest_4view.json.")
    p.add_argument("--out-dir", type=Path, required=True, help="Dossier de sortie pour features_4view_{split}.pt.")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    p.add_argument("--extra-img-dirs", nargs="*", default=[], help="Dossiers images locaux SSD prioritaires (ex: /content/det_dataset/images).")
    p.add_argument("--ckpt-name", type=str, default="model_best.pth")
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--nms-thresh", type=float, default=None, help="Surcharge optionnelle de nms_thresh_test (ex: 0.25).")
    p.add_argument("--max-exams", type=int, default=None, help="Limite optionnelle pour smoke-test rapide.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest_4v.read_text(encoding="utf-8"))
    search_dirs = [Path(d) for d in args.extra_img_dirs] + [
        Path(d) for d in manifest.get("image_search_dirs", [])
    ]

    model, params = load_08f_detector(
        run_dir=args.run_dir,
        work_mod_dir=args.work_mod_dir,
        ckpt_name=args.ckpt_name,
        nms_thresh_override=args.nms_thresh,
    )
    amp_dtype = (
        torch.bfloat16
        if (params.get("amp_dtype") == "bf16" and torch.cuda.is_bf16_supported())
        else torch.float16
    )

    for sp in args.splits:
        sp_json = Path(manifest["splits"][sp]["json_path"])
        out_pt = args.out_dir / f"features_4view_{sp}.pt"
        summary = extract_split_features(
            model=model,
            exams_json_path=sp_json,
            search_dirs=search_dirs,
            output_pt_path=out_pt,
            split_name=sp,
            min_size_test=int(params.get("min_size_test", 1024)),
            max_size_test=int(params.get("max_size_test", 1536)),
            top_k=args.top_k,
            amp_enabled=bool(params.get("amp_enabled", True)),
            amp_dtype=amp_dtype,
            max_exams=args.max_exams,
        )
        print(f"✅ [{sp}] sauvegardé -> {out_pt} | {json.dumps(summary)}")


if __name__ == "__main__":
    main()
