"""EC-CrossSE (Epipolar Contrastive Cross-SE) — Pont ipsilatéral CC <-> MLO entre FPN et Détecteur Cascade.

Implémente exactement les choix validés :
1. Géométrie anatomique robuste (`compute_anatomical_pnl_maps`) :
   - exclusion sécurisée du muscle pectoral en MLO (bornes strictes : angle [12°, 55°], intercept haut
     [0.05 W, 0.55 W], intercept paroi [0.10 H, 0.65 H], aire <= 18 % du sein, repli paroi verticale sinon) ;
   - garde-fou clinique : le triangle pectoral est exclu UNIQUEMENT de `kv_eroded_mask` (clés/valeurs et S_out)
     et du calcul de L_PNL, JAMAIS de `parenchyma_mask` (queries de la vue cible) ;
   - érosion cutanée de 3 % de L_PNL sur `kv_eroded_mask` pour éviter le faux appariement peau/air.
2. Attention annulaire anisotrope multi-têtes (`H=4`, `d_h=64`, `(sigma_d, sigma_r)` appris) sous
   `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` en Train + soupape `max_kv_tokens=2048`.
3. Contraste In-Band vs Out-of-Band (`v_contrast = v_in - gamma * v_out`, `ΔS_epi = S_in - S_out`)
   + Hadamard Cross-SE stable (sans LayerNorm sur quasi-zéro) + transfert valeur compagnon (`g * v_contrast`).
4. `ZeroConv` finale (`W=0, b=0`) avec **`alpha_init = 1.0`** (standard ControlNet, zéro double amortissement) :
   identité stricte à l'itération 0 ET gradient plein dès `step 0`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_ckpt


def _detect_mlo_pectoral_triangle_left(
    norm_img_left: np.ndarray,
    tissue_mask_left: np.ndarray,
) -> Tuple[np.ndarray, bool, Optional[Tuple[float, float]], float]:
    """Détecte le triangle pectoral supéro-postérieur sur une MLO canonisée paroi à gauche.

    Applique 4 bornes géométriques strictes :
    - angle par rapport à la verticale dans [12°, 55°],
    - intercept supérieur `x_top` dans [0.05 W, 0.55 W],
    - intercept paroi `y_wall` dans [0.10 H, 0.65 H],
    - aire exclue <= 18 % de l'aire mammaire totale.
    Sinon, repli propre : masque pectoral vide (`False`).
    """
    sh, sw = norm_img_left.shape[:2]
    total_area = float(max(int(tissue_mask_left.sum()), 1))
    empty = np.zeros((sh, sw), dtype=bool)

    qh = max(16, int(round(0.70 * sh)))
    qw = max(16, int(round(0.65 * sw)))
    roi = (np.clip(norm_img_left[:qh, :qw], 0.0, 1.0) * 255.0).astype(np.uint8)
    roi_blur = cv2.GaussianBlur(roi, (5, 5), 0)

    gx = cv2.Sobel(roi_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(roi_blur, cv2.CV_32F, 0, 1, ksize=3)
    # Le bord pectoral (tissu dense à gauche -> graisse plus sombre à droite/bas) a gx < 0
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
        dy = y2 - y1
        dx = x2 - x1
        length = math.hypot(dx, dy)
        if length < 1e-3 or abs(dy) < 1e-3:
            continue
        # Oriente vers le bas (y croissant) : pour un pectoral gauche, x décroît (dx < 0)
        if dy < 0:
            x1, y1, x2, y2 = x2, y2, x1, y1
            dx, dy = -dx, -dy
        if dx >= 0:
            continue

        angle_deg = math.degrees(math.atan2(abs(dx), abs(dy)))
        if not (12.0 <= angle_deg <= 55.0):
            continue

        # Droite x(y) = x_top * (1 - y / y_wall)
        slope_xy = dx / dy  # < 0
        x_top = x1 - slope_xy * y1
        y_wall = y1 - x1 / slope_xy
        if not (0.05 * sw <= x_top <= 0.55 * sw):
            continue
        if not (0.10 * sh <= y_wall <= 0.65 * sh):
            continue

        tri_mask = tissue_mask_left & (xx_grid <= x_top * (1.0 - yy_grid / max(y_wall, 1.0)))
        area_frac = float(tri_mask.sum()) / total_area
        if area_frac <= 0.005 or area_frac > 0.18:
            continue

        # Score : intensité moyenne dans le triangle + contraste + longueur du segment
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
) -> Dict[str, Any]:
    """Calcule les cartes anatomiques continues `(d_pnl_map, r_nipple_map, parenchyma_mask, kv_eroded_mask)`.

    Garanties :
    - `parenchyma_mask` couvre 100 % du sein (pectoral inclus -> aucune query cible perdue).
    - `kv_eroded_mask` exclut le pectoral MLO (si bornes respectées) ET érode le contour peau/air de `3 %`.
    - Coordonnées normalisées par `L_PNL` invariantes au `Resize` et au `FlipH`.
    """
    img = raw_img[:, :, 0] if raw_img.ndim == 3 else raw_img
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
    cview = "MLO" if "MLO" in str(canonical_view or "").upper() else "CC"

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
            "pectoral_detected": False,
            "pectoral_line_norm": None,
            "pectoral_area_frac": 0.0,
        }

    # Détection du côté paroi thoracique (left vs right)
    band = max(1, int(round(0.15 * sw)))
    left_mass = float(tissue_mask[:, :band].mean())
    right_mass = float(tissue_mask[:, -band:].mean())
    chest_side = "left" if left_mass >= right_mass else "right"

    # Canonisation temporaire "paroi à gauche" pour simplifier la détection pectorale & PNL
    norm_l = norm if chest_side == "left" else np.fliplr(norm)
    tmask_l = tissue_mask if chest_side == "left" else np.fliplr(tissue_mask)

    pect_mask_l = np.zeros((sh, sw), dtype=bool)
    pect_detected = False
    pect_line_norm: Optional[Tuple[float, float]] = None
    pect_area_frac = 0.0
    if cview == "MLO":
        pect_mask_l, pect_detected, pect_line_norm, pect_area_frac = _detect_mlo_pectoral_triangle_left(
            norm_l, tmask_l
        )

    non_pect_l = tmask_l & (~pect_mask_l)
    if int(non_pect_l.sum()) < 32:
        non_pect_l = tmask_l
        pect_mask_l = np.zeros((sh, sw), dtype=bool)
        pect_detected = False
        pect_line_norm = None
        pect_area_frac = 0.0

    ys_l, xs_l = np.where(non_pect_l)
    x_wall_min = float(xs_l.min())
    breast_w = max(float(xs_l.max() - xs_l.min() + 1), 16.0)

    # Vecteur unitaire PNL pointant de la paroi/pectoral vers le mamelon (en coordonnées canonisées left)
    if pect_detected and pect_line_norm is not None:
        x_top_px = pect_line_norm[0] * sw
        y_wall_px = pect_line_norm[1] * sh
        # Ligne : x / x_top + y / y_wall = 1 -> normale pointant vers l'intérieur (x+, y+)
        nx_raw = 1.0 / max(x_top_px, 1.0)
        ny_raw = 1.0 / max(y_wall_px, 1.0)
        nlen = math.hypot(nx_raw, ny_raw)
        nx, ny = nx_raw / nlen, ny_raw / nlen
        # Distance signée orthogonale à la droite pectorale
        dist_all_pts = (xs_l * nx_raw + ys_l * ny_raw - 1.0) / nlen
    else:
        nx, ny = 1.0, 0.0
        dist_all_pts = xs_l.astype(np.float32) - x_wall_min

    # Mamelon = médiane des 2 % de pixels tissulaires les plus antérieurs sur l'axe PNL
    thr_ant = float(np.percentile(dist_all_pts, 98.0))
    ant_sel = dist_all_pts >= thr_ant
    nip_x_l = float(np.median(xs_l[ant_sel]))
    nip_y_l = float(np.median(ys_l[ant_sel]))
    l_pnl_s = max(float(np.median(dist_all_pts[ant_sel])), 0.20 * breast_w, 8.0)

    # Cartes continues sur la grille complète canonisée left
    yy_l, xx_l = np.mgrid[0:sh, 0:sw].astype(np.float32)
    # d_pnl = 0 au mamelon -> 1 à la droite pectorale / paroi thoracique
    d_pnl_l = np.clip(((nip_x_l - xx_l) * nx + (nip_y_l - yy_l) * ny) / l_pnl_s, 0.0, 1.3).astype(np.float32)
    r_nip_l = np.clip(np.sqrt((xx_l - nip_x_l) ** 2 + (yy_l - nip_y_l) ** 2) / l_pnl_s, 0.0, 1.6).astype(np.float32)

    # Érosion du contour air/peau (~3 % de L_PNL) en protégeant la bordure postérieure contre le bord image
    erode_px = max(1, int(round(float(skin_erosion_frac) * l_pnl_s)))
    k_sz = 2 * erode_px + 1
    pad_t = np.pad(non_pect_l.astype(np.uint8), ((erode_px, erode_px), (erode_px, erode_px)), mode="constant", constant_values=0)
    # Considère la bordure gauche (paroi thoracique) comme pleine pour ne pas éroder le bord postérieur
    pad_t[:, :erode_px] = 1
    eroded_l = cv2.erode(pad_t, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz)))[
        erode_px:erode_px + sh, erode_px:erode_px + sw
    ].astype(bool)
    eroded_l = eroded_l & non_pect_l
    if int(eroded_l.sum()) < max(16, int(0.10 * int(non_pect_l.sum()))):
        eroded_l = non_pect_l

    # Retour à l'orientation native de l'image (pas de modification de l'image !)
    if chest_side == "left":
        d_pnl_map = d_pnl_l
        r_nipple_map = r_nip_l
        parenchyma_mask = tmask_l.astype(np.float32)
        kv_eroded_mask = eroded_l.astype(np.float32)
        nip_x_orig = nip_x_l * (float(orig_w) / float(sw))
    else:
        d_pnl_map = np.fliplr(d_pnl_l).copy()
        r_nipple_map = np.fliplr(r_nip_l).copy()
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
        "l_pnl_px": float(l_pnl_s * (float(orig_w) / float(sw))),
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


def _resize_map_to_tensor(arr: np.ndarray, hw: Tuple[int, int], device: torch.device, is_mask: bool = False) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=device)[None, None]
    mode = "nearest" if is_mask else "bilinear"
    if t.shape[-2:] != hw:
        if mode == "nearest":
            # `area` / `bilinear` + align_corners=False est strictement symétrique au FlipH
            t = F.interpolate(t, size=hw, mode="bilinear", align_corners=False)
            t = (t >= 0.5).to(dtype=torch.float32)
        else:
            t = F.interpolate(t, size=hw, mode="bilinear", align_corners=False)
    return t[0, 0]  # (H, W) float32


class EpipolarContrastiveCrossSE(nn.Module):
    """Attention annulaire multi-têtes + contraste In-Band vs Out-of-Band + Hadamard Cross-SE + ZeroConv."""

    def __init__(
        self,
        channels: int = 256,
        num_heads: int = 4,
        head_dim: int = 64,
        se_reduction: int = 4,
        gamma_init: float = 0.70,
        alpha_init: float = 1.0,
        use_out_of_band_contrast: bool = True,
        use_grad_checkpoint: bool = True,
        max_kv_tokens: int = 2048,
        bridge_dropout: float = 0.10,
    ):
        super().__init__()
        assert channels == num_heads * head_dim, f"Expected channels={num_heads * head_dim}, got {channels}"
        self.channels = int(channels)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.use_out_of_band_contrast = bool(use_out_of_band_contrast)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        self.max_kv_tokens = int(max_kv_tokens)

        self.q_proj = nn.Linear(channels, channels, bias=False)
        self.k_proj = nn.Linear(channels, channels, bias=False)
        self.v_proj = nn.Linear(channels, channels, bias=False)

        init_sd = [0.08, 0.11, 0.15, 0.20][:num_heads]
        init_sr = [0.12, 0.16, 0.22, 0.28][:num_heads]
        while len(init_sd) < num_heads:
            init_sd.append(0.15)
            init_sr.append(0.22)

        self.log_sigma_d = nn.Parameter(torch.log(torch.tensor(init_sd, dtype=torch.float32)))
        self.log_sigma_r = nn.Parameter(torch.log(torch.tensor(init_sr, dtype=torch.float32)))
        self.log_tau = nn.Parameter(torch.full((num_heads,), math.log(10.0), dtype=torch.float32))
        self.log_tau_out = nn.Parameter(torch.full((num_heads,), math.log(4.0), dtype=torch.float32))

        # gamma_l dans (0, 1) via sigmoid, initialisé à 0.70 (forcé à 0 en ablation PMVNet-style)
        gamma_init_c = max(0.01, min(0.99, float(gamma_init)))
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(gamma_init_c / (1.0 - gamma_init_c)), dtype=torch.float32))

        # Hadamard Cross-SE stable : PAS de LayerNorm sur c_diff (évite l'amplification de bruit sur quasi-zéro)
        se_hidden = max(32, channels // int(se_reduction))
        self.se_fc1 = nn.Linear(channels + num_heads, se_hidden)
        self.se_act = nn.GELU()
        self.se_fc2 = nn.Linear(se_hidden, channels)
        nn.init.normal_(self.se_fc2.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.se_fc2.bias)

        # Fusion spatiale 100 % cross-view (zéro raccourci mono-vue f_t) :
        # LayerNorm appliquée UNIQUEMENT sur les tokens parenchyme AVANT scatter (zéro pollution par l'air).
        in_fuse_ch = channels + 3 * num_heads
        self.tok_norm = nn.LayerNorm(in_fuse_ch)
        self.fuse_conv1 = nn.Conv2d(in_fuse_ch, channels, kernel_size=1, bias=False)
        self.fuse_drop = nn.Dropout(float(bridge_dropout))
        self.fuse_conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)

        # Standard ControlNet : ZeroConv (W=0, b=0) + alpha buffer fixe à 1.0 (zéro redondance avec W)
        self.zero_conv = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.zero_conv.weight)
        nn.init.zeros_(self.zero_conv.bias)
        self.register_buffer("alpha", torch.tensor(float(alpha_init), dtype=torch.float32))

    def effective_gamma(self) -> torch.Tensor:
        if not self.use_out_of_band_contrast:
            return torch.zeros((), device=self.raw_gamma.device, dtype=torch.float32)
        return torch.sigmoid(self.raw_gamma.float())

    def _core_token_cross_se(
        self,
        q_tok: torch.Tensor,   # (N, C)
        k_tok: torch.Tensor,   # (M, C)
        v_tok: torch.Tensor,   # (M, C)
        d_q: torch.Tensor,     # (N,)
        r_q: torch.Tensor,     # (N,)
        d_k: torch.Tensor,     # (M,)
        r_k: torch.Tensor,     # (M,)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Noyau token-à-token en fp32 stable (compatible gradient checkpointing)."""
        n_q = q_tok.shape[0]
        n_k = k_tok.shape[0]
        h = self.num_heads
        dh = self.head_dim

        proj_dt = self.q_proj.weight.dtype
        q_h = self.q_proj(q_tok.to(proj_dt)).float().view(n_q, h, dh).permute(1, 0, 2)  # (H, N, Dh)
        k_h = self.k_proj(k_tok.to(proj_dt)).float().view(n_k, h, dh).permute(1, 0, 2)  # (H, M, Dh)
        v_h = self.v_proj(v_tok.to(proj_dt)).float().view(n_k, h, dh).permute(1, 0, 2)  # (H, M, Dh)

        q_hat = q_h / (torch.norm(q_h, dim=-1, keepdim=True) + 1e-4)
        k_hat = k_h / (torch.norm(k_h, dim=-1, keepdim=True) + 1e-4)

        cos_sim = torch.bmm(q_hat, k_hat.transpose(1, 2))  # (H, N, M)

        sigma_d = self.log_sigma_d.float().clamp(math.log(0.03), math.log(0.60)).exp().view(h, 1, 1)
        sigma_r = self.log_sigma_r.float().clamp(math.log(0.05), math.log(0.80)).exp().view(h, 1, 1)
        tau = self.log_tau.float().clamp(0.0, math.log(30.0)).exp().view(h, 1, 1)

        dd2 = (d_q.float().view(1, n_q, 1) - d_k.float().view(1, 1, n_k)).pow(2)
        dr2 = (r_q.float().view(1, n_q, 1) - r_k.float().view(1, 1, n_k)).pow(2)
        d_geo = dd2 / (2.0 * sigma_d.pow(2)) + dr2 / (2.0 * sigma_r.pow(2))  # (H, N, M)

        # In-band softmax
        w_in = F.softmax(tau * cos_sim - d_geo, dim=-1)  # (H, N, M)
        s_in = (w_in * cos_sim).sum(dim=-1).transpose(0, 1)  # (N, H)
        v_in_h = torch.bmm(w_in, v_h)  # (H, N, Dh)
        v_in = v_in_h.permute(1, 0, 2).reshape(n_q, self.channels)  # (N, C)

        gamma = self.effective_gamma()
        if self.use_out_of_band_contrast:
            # Garde-bande stricte >= 2 sigma (D_geo >= 2.0) + température hors-bande modérée apprise
            # (tau_out init 4.0) : rejette le parenchyme dense hétérogène C/D sans fuite intra-bande
            # sur les lésions multi-pixels ni écrasement des cancers multifocaux.
            tau_out = self.log_tau_out.float().clamp(0.0, math.log(12.0)).exp().view(h, 1, 1)
            d_guard = d_geo.detach()
            strict_out = d_guard >= 2.0
            has_strict = strict_out.any(dim=-1, keepdim=True)
            d_med = d_guard.median(dim=-1, keepdim=True).values
            out_valid = torch.where(has_strict, strict_out, d_guard >= d_med)
            out_logits = (tau_out * cos_sim).masked_fill(~out_valid, -1e4)
            w_out = F.softmax(out_logits, dim=-1)  # (H, N, M)
            s_out = (w_out * cos_sim).sum(dim=-1).transpose(0, 1)  # (N, H)
            v_out_h = torch.bmm(w_out, v_h)  # (H, N, Dh)
            v_out = v_out_h.permute(1, 0, 2).reshape(n_q, self.channels)  # (N, C)
        else:
            s_out = torch.zeros_like(s_in)
            v_out_h = torch.zeros_like(v_in_h)
            v_out = torch.zeros_like(v_in)

        # Contraste scalaire pur (s_in - s_out = 0 exactement sur fond dense uniforme)
        # et contraste feature pondéré par gamma (v_in - gamma * v_out).
        delta_s = s_in - s_out  # (N, H)
        v_contrast = v_in - gamma * v_out  # (N, C)

        # Hadamard Cross-SE normalisé PAR TÊTE et rescalé par sqrt(Dh) -> amplitude O(1) cohérente avec delta_s
        v_in_hat_h = v_in_h / (torch.norm(v_in_h, dim=-1, keepdim=True) + 1e-4)
        v_out_hat_h = (
            v_out_h / (torch.norm(v_out_h, dim=-1, keepdim=True) + 1e-4)
            if self.use_out_of_band_contrast
            else v_out_h
        )
        c_diff = (q_hat * (v_in_hat_h - gamma * v_out_hat_h) * math.sqrt(float(dh))).permute(1, 0, 2).reshape(n_q, self.channels)

        se_dt = self.se_fc1.weight.dtype
        se_in = torch.cat([c_diff, delta_s], dim=-1).to(se_dt)
        gate = torch.sigmoid(self.se_fc2(self.se_act(self.se_fc1(se_in)))).float()  # (N, C)

        return v_contrast, gate, s_in, s_out, delta_s, w_in

    def forward(
        self,
        f_t: torch.Tensor,
        f_c: torch.Tensor,
        anat_t: Dict[str, Any],
        anat_c: Dict[str, Any],
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
        """Applique `EC-CrossSE` pour une image `(1, C, Ht, Wt)` et sa vue compagne `(1, C, Hc, Wc)`."""
        assert f_t.shape[0] == 1 and f_c.shape[0] == 1, "EpipolarContrastiveCrossSE opère par paire (B=1)."
        _, c, ht, wt = f_t.shape
        _, _, hc, wc = f_c.shape
        device = f_t.device
        dtype = f_t.dtype

        q_mask = _resize_map_to_tensor(anat_t["parenchyma_mask"], (ht, wt), device, is_mask=True) > 0.5
        kv_mask = _resize_map_to_tensor(anat_c["kv_eroded_mask"], (hc, wc), device, is_mask=True) > 0.5

        q_coords = torch.nonzero(q_mask, as_tuple=False)   # (N, 2) [y, x]
        kv_coords = torch.nonzero(kv_mask, as_tuple=False)  # (M, 2) [y, x]

        if q_coords.shape[0] == 0 or kv_coords.shape[0] == 0:
            zero_d = torch.zeros_like(f_t)
            return f_t, zero_d, (None if not return_attention else {"empty": True})

        # Soupape de sécurité mémoire : stride-2 déterministe uniquement si > max_kv_tokens
        if self.max_kv_tokens > 0 and kv_coords.shape[0] > self.max_kv_tokens:
            step = max(2, math.ceil(kv_coords.shape[0] / self.max_kv_tokens))
            kv_coords = kv_coords[::step][: self.max_kv_tokens]

        d_t_map = _resize_map_to_tensor(anat_t["d_pnl_map"], (ht, wt), device, is_mask=False)
        r_t_map = _resize_map_to_tensor(anat_t["r_nipple_map"], (ht, wt), device, is_mask=False)
        d_c_map = _resize_map_to_tensor(anat_c["d_pnl_map"], (hc, wc), device, is_mask=False)
        r_c_map = _resize_map_to_tensor(anat_c["r_nipple_map"], (hc, wc), device, is_mask=False)

        qy, qx = q_coords[:, 0], q_coords[:, 1]
        ky, kx = kv_coords[:, 0], kv_coords[:, 1]

        q_tok = f_t[0, :, qy, qx].transpose(0, 1).contiguous()  # (N, C)
        k_tok = f_c[0, :, ky, kx].transpose(0, 1).contiguous()  # (M, C)
        v_tok = k_tok
        d_q, r_q = d_t_map[qy, qx], r_t_map[qy, qx]
        d_k, r_k = d_c_map[ky, kx], r_c_map[ky, kx]

        use_ckpt = self.training and self.use_grad_checkpoint and torch.is_grad_enabled() and not return_attention
        if use_ckpt:
            v_contrast, gate, s_in, s_out, delta_s, w_in = torch_ckpt(
                lambda qt, kt, vt, dq, rq, dk, rk: self._core_token_cross_se(qt, kt, vt, dq, rq, dk, rk)[:5] + (qt.new_empty(0),),
                q_tok, k_tok, v_tok, d_q, r_q, d_k, r_k,
                use_reentrant=False,
            )
        else:
            v_contrast, gate, s_in, s_out, delta_s, w_in = self._core_token_cross_se(
                q_tok, k_tok, v_tok, d_q, r_q, d_k, r_k
            )

        # Scatter sur la grille spatiale cible : 100 % cross-view [g * v_contrast || S_in, S_out, ΔS_epi]
        # LayerNorm appliquée uniquement sur les tokens parenchyme (zéro pollution par les zéros de l'air).
        v_mod = gate * v_contrast
        tok_cat = self.tok_norm(torch.cat([v_mod, s_in, s_out, delta_s], dim=-1).to(dtype=self.tok_norm.weight.dtype)).float()  # (N, C + 3H)

        grid_cat = torch.zeros((1, tok_cat.shape[1], ht, wt), device=device, dtype=torch.float32)
        grid_cat[0, :, qy, qx] = tok_cat.transpose(0, 1)

        mask_f = q_mask.to(dtype=dtype)[None, None]
        h1 = self.fuse_drop(F.gelu(self.fuse_conv1(grid_cat.to(dtype=dtype)))) * mask_f
        h2 = F.gelu(self.fuse_conv2(h1)) * mask_f
        delta = (self.alpha.to(dtype=dtype) * self.zero_conv(h2)) * mask_f
        f_out = f_t + delta

        attn_info = None
        if return_attention:
            s_in_map = torch.zeros((ht, wt), device=device, dtype=torch.float32)
            s_out_map = torch.zeros((ht, wt), device=device, dtype=torch.float32)
            ds_map = torch.zeros((ht, wt), device=device, dtype=torch.float32)
            s_in_map[qy, qx] = s_in.mean(dim=-1).detach()
            s_out_map[qy, qx] = s_out.mean(dim=-1).detach()
            ds_map[qy, qx] = delta_s.mean(dim=-1).detach()
            attn_info = {
                "empty": False,
                "q_coords": q_coords.detach().cpu(),
                "kv_coords": kv_coords.detach().cpu(),
                "attn_mean_heads": w_in.mean(dim=0).detach().cpu(),  # (N, M)
                "s_in_map": s_in_map.cpu(),
                "s_out_map": s_out_map.cpu(),
                "delta_s_map": ds_map.cpu(),
                "q_hw": (ht, wt),
                "kv_hw": (hc, wc),
            }
        return f_out, delta, attn_info


class ECCrossSEFPNBridge(nn.Module):
    """Pont symétrique `EC-CrossSE` partagé sur `p4`, `p5`, propagation `p4 -> p3` et `p6 = maxpool(p5)`."""

    def __init__(
        self,
        channels: int = 256,
        num_heads: int = 4,
        head_dim: int = 64,
        gamma_init: float = 0.70,
        alpha_init: float = 1.0,
        use_out_of_band_contrast: bool = True,
        use_grad_checkpoint: bool = True,
        max_kv_tokens: int = 2048,
        bridge_dropout: float = 0.10,
    ):
        super().__init__()
        self.bridge_p4 = EpipolarContrastiveCrossSE(
            channels=channels, num_heads=num_heads, head_dim=head_dim,
            gamma_init=gamma_init, alpha_init=alpha_init,
            use_out_of_band_contrast=use_out_of_band_contrast,
            use_grad_checkpoint=use_grad_checkpoint,
            max_kv_tokens=max_kv_tokens,
            bridge_dropout=bridge_dropout,
        )
        self.bridge_p5 = EpipolarContrastiveCrossSE(
            channels=channels, num_heads=num_heads, head_dim=head_dim,
            gamma_init=gamma_init, alpha_init=alpha_init,
            use_out_of_band_contrast=use_out_of_band_contrast,
            use_grad_checkpoint=use_grad_checkpoint,
            max_kv_tokens=max_kv_tokens,
            bridge_dropout=bridge_dropout,
        )
        # Init normale légère (std=0.02) : delta_p4 est déjà 0 à step 0 via bridge_p4.zero_conv
        # -> évite le blocage double-zéro (0 × 0) sur p4 -> p3 tout en préservant l'identité exacte.
        self.p4_to_p3 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        nn.init.normal_(self.p4_to_p3.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.p4_to_p3.bias)
        self.register_buffer("alpha_p3", torch.tensor(float(alpha_init), dtype=torch.float32))
        self.eval_alpha_scale: float = 1.0

    def gate_summary(self) -> Dict[str, Any]:
        return {
            "alpha_p3": round(float(self.alpha_p3.item()), 4),
            "alpha_p4": round(float(self.bridge_p4.alpha.item()), 4),
            "alpha_p5": round(float(self.bridge_p5.alpha.item()), 4),
            "gamma_p4": round(float(self.bridge_p4.effective_gamma().item()), 4),
            "gamma_p5": round(float(self.bridge_p5.effective_gamma().item()), 4),
            "tau_out_p4": round(float(self.bridge_p4.log_tau_out.detach().clamp(0.0, math.log(12.0)).exp().mean().item()), 3),
            "tau_out_p5": round(float(self.bridge_p5.log_tau_out.detach().clamp(0.0, math.log(12.0)).exp().mean().item()), 3),
            "sigma_d_p4": [round(float(v), 4) for v in self.bridge_p4.log_sigma_d.detach().float().clamp(math.log(0.03), math.log(0.60)).exp().tolist()],
            "sigma_r_p4": [round(float(v), 4) for v in self.bridge_p4.log_sigma_r.detach().float().clamp(math.log(0.05), math.log(0.80)).exp().tolist()],
            "sigma_d_p5": [round(float(v), 4) for v in self.bridge_p5.log_sigma_d.detach().float().clamp(math.log(0.03), math.log(0.60)).exp().tolist()],
            "sigma_r_p5": [round(float(v), 4) for v in self.bridge_p5.log_sigma_r.detach().float().clamp(math.log(0.05), math.log(0.80)).exp().tolist()],
            "w_norm_p4": round(float(self.bridge_p4.zero_conv.weight.detach().norm().item()), 5),
            "w_norm_p5": round(float(self.bridge_p5.zero_conv.weight.detach().norm().item()), 5),
        }

    def forward_single_direction(
        self,
        feat_t: Dict[str, torch.Tensor],
        feat_c: Optional[Dict[str, torch.Tensor]],
        anat_t: Dict[str, Any],
        anat_c: Optional[Dict[str, Any]],
        return_attention: bool = False,
    ) -> Tuple[Dict[str, torch.Tensor], Optional[Dict[str, Any]]]:
        if feat_c is None or anat_c is None:
            return feat_t, None

        scale = 1.0 if self.training else float(self.eval_alpha_scale)
        if scale == 0.0 and not return_attention:
            return feat_t, None

        p4_out, delta_p4, attn_p4 = self.bridge_p4(
            feat_t["p4"], feat_c["p4"], anat_t, anat_c, return_attention=return_attention
        )
        p5_out, delta_p5, attn_p5 = self.bridge_p5(
            feat_t["p5"], feat_c["p5"], anat_t, anat_c, return_attention=return_attention
        )

        if scale != 1.0:
            delta_p4 = delta_p4 * scale
            delta_p5 = delta_p5 * scale
            p4_out = feat_t["p4"] + delta_p4
            p5_out = feat_t["p5"] + delta_p5

        out: Dict[str, torch.Tensor] = dict(feat_t)
        out["p4"] = p4_out
        out["p5"] = p5_out

        if "p3" in feat_t and scale != 0.0:
            h3, w3 = feat_t["p3"].shape[-2:]
            m3 = _resize_map_to_tensor(anat_t["parenchyma_mask"], (h3, w3), feat_t["p3"].device, is_mask=True)
            up_d4 = F.interpolate(delta_p4, size=(h3, w3), mode="bilinear", align_corners=False)
            out["p3"] = feat_t["p3"] + (self.alpha_p3.to(dtype=feat_t["p3"].dtype) * self.p4_to_p3(up_d4)) * m3.to(dtype=feat_t["p3"].dtype)[None, None]

        if "p6" in feat_t:
            out["p6"] = F.max_pool2d(p5_out, kernel_size=1, stride=2, padding=0)

        attn_pack = None
        if return_attention:
            r4 = float(delta_p4.detach().float().norm().item() / (feat_t["p4"].detach().float().norm().item() + 1e-8))
            r5 = float(delta_p5.detach().float().norm().item() / (feat_t["p5"].detach().float().norm().item() + 1e-8))
            attn_pack = {"p4": attn_p4, "p5": attn_p5, "delta_ratio_p4": r4, "delta_ratio_p5": r5}
        return out, attn_pack


class SiameseECCrossSEDetector(nn.Module):
    """Wrapper siamois complet : Encodeur/FPN partagé (08f v3) -> Pont EC-CrossSE -> Détecteur partagé."""

    def __init__(
        self,
        base_detector: nn.Module,
        fpn_channels: int = 256,
        num_heads: int = 4,
        head_dim: int = 64,
        gamma_init: float = 0.70,
        alpha_init: float = 1.0,
        use_out_of_band_contrast: bool = True,
        use_grad_checkpoint: bool = True,
        max_kv_tokens: int = 2048,
        bridge_dropout: float = 0.10,
    ):
        super().__init__()
        self.base_detector = base_detector
        self.ec_bridge = ECCrossSEFPNBridge(
            channels=fpn_channels,
            num_heads=num_heads,
            head_dim=head_dim,
            gamma_init=gamma_init,
            alpha_init=alpha_init,
            use_out_of_band_contrast=use_out_of_band_contrast,
            use_grad_checkpoint=use_grad_checkpoint,
            max_kv_tokens=max_kv_tokens,
            bridge_dropout=bridge_dropout,
        )
        self.current_stage_idx = 1

    @property
    def device(self) -> torch.device:
        return next(self.ec_bridge.parameters()).device

    def configure_training_stage(self, stage_idx: int) -> Dict[str, int]:
        """Configure le protocole LP-FT en 2 phases (miroir exact de `08f v3`).

        - Phase 1 (`stage_idx=1`, LP) : DINOv2 100 % gelé ; `SPM + FPN + EC-CrossSE + RPN + Cascade` actifs.
        - Phase 2 (`stage_idx=2`, FT) : idem + LoRA `attn` `5..23` et LoRA `mlp` `16..23` actifs.
        """
        assert stage_idx in (1, 2), f"stage_idx invalide : {stage_idx} (attendu 1=LP ou 2=FT)"
        self.current_stage_idx = stage_idx

        bb = self.base_detector.backbone
        for p in self.ec_bridge.parameters():
            p.requires_grad = True

        for mod in (bb.spm, bb.lat2, bb.lat3, bb.lat4, bb.lat5_pre, bb.lat5_down, bb.ref2, bb.ref3, bb.ref4, bb.ref5, bb.vit_net.level_norms):
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True
        for gn in ("td_gate2", "td_gate3", "td_gate4"):
            if hasattr(bb, gn):
                getattr(bb, gn).requires_grad = True
        for mod in (self.base_detector.proposal_generator, self.base_detector.roi_heads):
            for p in mod.parameters():
                p.requires_grad = True
        bb.set_progressive_freeze_stage(None if stage_idx == 1 else 5)

        n_train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in self.parameters())
        return {"trainable": int(n_train), "total": int(n_total)}

    def _run_backbone_single(self, view: Dict[str, Any], no_grad: bool = False):
        inp = {"image": view["image"].to(self.device), "height": view["height"], "width": view["width"]}
        if no_grad:
            with torch.no_grad():
                images = self.base_detector.preprocess_image([inp])
                feats = self.base_detector.backbone(images.tensor)
        else:
            images = self.base_detector.preprocess_image([inp])
            feats = self.base_detector.backbone(images.tensor)
        return images, feats

    def _split_dict_tensor(self, feat_cat: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        return (
            {k: v[0:1] for k, v in feat_cat.items()},
            {k: v[1:2] for k, v in feat_cat.items()},
        )

    def _compute_view_losses(self, images, features: Dict[str, torch.Tensor], gt_instances) -> Dict[str, torch.Tensor]:
        gt_dev = [gt_instances.to(self.device)]
        proposals, prop_losses = self.base_detector.proposal_generator(images, features, gt_dev)
        _, det_losses = self.base_detector.roi_heads(images, features, proposals, gt_dev)
        out = {}
        out.update(prop_losses)
        out.update(det_losses)
        return out

    def _infer_view(self, images, features: Dict[str, torch.Tensor], orig_h: int, orig_w: int):
        from detectron2.modeling.postprocessing import detector_postprocess

        proposals, _ = self.base_detector.proposal_generator(images, features, None)
        res_rs, _ = self.base_detector.roi_heads(images, features, proposals, None)
        return detector_postprocess(res_rs[0], orig_h, orig_w)

    def forward_pair(
        self,
        view_a: Dict[str, Any],
        view_b: Optional[Dict[str, Any]] = None,
        return_attention: bool = False,
    ):
        """Passe siamoise complète sur 1 paire ipsilatérale `(CC, MLO)`."""
        sup_a = bool(view_a.get("supervise", True))
        sup_b = bool(view_b is not None and view_b.get("supervise", False))

        if self.training:
            if view_b is None:
                images_a, feat_a = self._run_backbone_single(view_a, no_grad=False)
                losses = self._compute_view_losses(images_a, feat_a, view_a["instances"])
                return losses, 1

            if sup_a and sup_b:
                # Passe siamoise groupée -> 2 vues supervisées en 1 seul forward backbone
                # Si les tailles diffèrent, traite chacune séparément mais avec gradient complet
                if view_a["image"].shape[-2:] == view_b["image"].shape[-2:]:
                    inps = [
                        {"image": view_a["image"].to(self.device), "height": view_a["height"], "width": view_a["width"]},
                        {"image": view_b["image"].to(self.device), "height": view_b["height"], "width": view_b["width"]},
                    ]
                    images_ab = self.base_detector.preprocess_image(inps)
                    feats_ab = self.base_detector.backbone(images_ab.tensor)
                    feat_a, feat_b = self._split_dict_tensor(feats_ab)
                    img_a = type(images_ab)(images_ab.tensor[0:1], [images_ab.image_sizes[0]])
                    img_b = type(images_ab)(images_ab.tensor[1:2], [images_ab.image_sizes[1]])
                else:
                    img_a, feat_a = self._run_backbone_single(view_a, no_grad=False)
                    img_b, feat_b = self._run_backbone_single(view_b, no_grad=False)

                feat_a_out, _ = self.ec_bridge.forward_single_direction(feat_a, feat_b, view_a["anatomy"], view_b["anatomy"])
                feat_b_out, _ = self.ec_bridge.forward_single_direction(feat_b, feat_a, view_b["anatomy"], view_a["anatomy"])

                la = self._compute_view_losses(img_a, feat_a_out, view_a["instances"])
                lb = self._compute_view_losses(img_b, feat_b_out, view_b["instances"])
                losses = {k: la.get(k, 0.0) + lb.get(k, 0.0) for k in set(la) | set(lb)}
                return losses, 2

            # Une seule vue supervisée : la compagne passe strictement sous no_grad()
            tgt, cmp_v = (view_a, view_b) if sup_a else (view_b, view_a)
            img_t, feat_t = self._run_backbone_single(tgt, no_grad=False)
            _, feat_c = self._run_backbone_single(cmp_v, no_grad=True)
            feat_t_out, _ = self.ec_bridge.forward_single_direction(feat_t, feat_c, tgt["anatomy"], cmp_v["anatomy"])
            losses = self._compute_view_losses(img_t, feat_t_out, tgt["instances"])
            return losses, 1

        # Mode inférence (Val / Test / Visualisation)
        outputs: List[Dict[str, Any]] = []
        img_a, feat_a = self._run_backbone_single(view_a, no_grad=True)
        if view_b is None:
            if sup_a:
                inst_a = self._infer_view(img_a, feat_a, view_a["height"], view_a["width"])
                outputs.append({"image_id": int(view_a["image_id"]), "instances": inst_a, "attention": None})
            return outputs

        img_b, feat_b = self._run_backbone_single(view_b, no_grad=True)
        if sup_a:
            feat_a_out, attn_a = self.ec_bridge.forward_single_direction(
                feat_a, feat_b, view_a["anatomy"], view_b["anatomy"], return_attention=return_attention
            )
            inst_a = self._infer_view(img_a, feat_a_out, view_a["height"], view_a["width"])
            outputs.append({"image_id": int(view_a["image_id"]), "instances": inst_a, "attention": attn_a})
        if sup_b:
            feat_b_out, attn_b = self.ec_bridge.forward_single_direction(
                feat_b, feat_a, view_b["anatomy"], view_a["anatomy"], return_attention=return_attention
            )
            inst_b = self._infer_view(img_b, feat_b_out, view_b["height"], view_b["width"])
            outputs.append({"image_id": int(view_b["image_id"]), "instances": inst_b, "attention": attn_b})
        return outputs
