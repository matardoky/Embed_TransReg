"""Prétraitement 16-bit Multi-Window & ResizeShortestEdge multi-échelle à la volée (parité `SymRoI-XAttn`).

Principes clés :
- **Zéro resizing au stockage** : les PNG 16-bit sur disque sont conservés en pleine résolution native.
- **Redimensionnement isotrope à la volée durant l'entraînement** (`MIN_SIZE_TRAIN = (640..800)`,
  `MAX_SIZE = 1333` ; `MIN_SIZE_TEST = 800`, `MAX_SIZE = 1333`) + padding minimal `0..13 px` côté air
  pour être multiple de `14` (zéro déformation `dx == dy` en `mm`).
- **Alignement canonique paroi à gauche** : les seins gauches et droits sont tous deux canonisés
  paroi thoracique à gauche (`chest_side == 'left'`) afin que les convolutions et la cross-attention
  `L <-> R` voient une orientation anatomique strictement symétrique.
- **Exactitude des 6 canaux 16-bit** : `[Glob16 x3, CLAHE16, Dense16, Glob16]` normalisés par
  `PIXEL_MEAN = [71.4, 71.4, 71.4, 127.5, 127.5, 127.5]`, `PIXEL_STD = [67.575, 67.575, 67.575, 127.5, 127.5, 127.5]`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.multiview_4v.anatomy_pnl import (
    compute_anatomical_pnl_maps,
    flip_anatomy_maps_horizontal,
    rotate_view_and_anatomy,
)

DEFAULT_MIN_SIZES_TRAIN: Tuple[int, ...] = (640, 672, 704, 736, 768, 800)
DEFAULT_MAX_SIZE_TRAIN: int = 1333
DEFAULT_MIN_SIZE_TEST: int = 800
DEFAULT_MAX_SIZE_TEST: int = 1333

PIXEL_MEAN_6CH: Tuple[float, ...] = (71.4, 71.4, 71.4, 127.5, 127.5, 127.5)
PIXEL_STD_6CH: Tuple[float, ...] = (67.575, 67.575, 67.575, 127.5, 127.5, 127.5)


def compute_isotropic_resize_hw(
    orig_h: int,
    orig_w: int,
    min_size: int,
    max_size: int,
) -> Tuple[int, int]:
    """Calcule `(new_h, new_w)` identique à `ResizeShortestEdge` de Detectron2 (isotropie stricte)."""
    oh = max(int(orig_h), 1)
    ow = max(int(orig_w), 1)
    scale = float(min_size) / float(min(oh, ow))
    if max(oh, ow) * scale > float(max_size):
        scale = float(max_size) / float(max(oh, ow))
    new_h = max(14, int(round(oh * scale)))
    new_w = max(14, int(round(ow * scale)))
    return new_h, new_w


def _apply_mild_photometric_spm_only(
    arr6: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Jitter photométrique 16-bit doux sur `ch3..5` (SPM), air strictement masqué à `0.0`."""
    out = arr6.astype(np.float32, copy=True)
    tissue_mask = (out[0:1] > np.float32(6.375)).astype(np.float32)
    gain = float(rng.uniform(0.92, 1.08))
    bias = float(rng.uniform(-6.0, 6.0))
    gamma = float(rng.uniform(0.92, 1.08))
    sigma_u8 = float(rng.uniform(0.0, 1.8)) if float(rng.random()) < 0.5 else 0.0

    norm = np.clip((out[3:6] * gain + bias) / 255.0, 0.0, 1.0)
    norm = np.power(norm, gamma, dtype=np.float32)
    if sigma_u8 > 0.0:
        norm = np.clip(norm + rng.normal(0.0, sigma_u8 / 255.0, size=norm.shape).astype(np.float32), 0.0, 1.0)
    out[3:6] = (norm * tissue_mask) * np.float32(255.0)
    return out


def pad_to_patch_multiple(
    tensor_6ch: torch.Tensor,
    d_pnl: torch.Tensor,
    y_rel: torch.Tensor,
    kv_mask: torch.Tensor,
    patch_size: int = 14,
    pad_values: Optional[Sequence[float]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """Ajoute un padding minimal `0..(patch_size-1)` en bas et à droite (air exact normalisé) pour la grille ViT."""
    c, h, w = tensor_6ch.shape
    pad_h = (patch_size - (h % patch_size)) % patch_size
    pad_w = (patch_size - (w % patch_size)) % patch_size
    if pad_h == 0 and pad_w == 0:
        return tensor_6ch, d_pnl, y_rel, kv_mask, (h, w)

    # Valeur exacte d'air noir après normalisation (pixel=0 -> -mean/std), jamais 0.0 (gris moyen)
    if pad_values is None:
        if c == len(PIXEL_MEAN_6CH):
            air_vals = [-float(m) / float(s) for m, s in zip(PIXEL_MEAN_6CH, PIXEL_STD_6CH)]
        else:
            air_vals = [0.0] * int(c)
    else:
        air_vals = [float(v) for v in pad_values]

    t_pad = torch.empty((c, h + pad_h, w + pad_w), dtype=tensor_6ch.dtype, device=tensor_6ch.device)
    for ci, aval in enumerate(air_vals):
        t_pad[ci].fill_(aval)
    t_pad[:, :h, :w] = tensor_6ch
    # Les zones paddées sont strictement hors masque (`kv_mask = 0`)
    d_pad = torch.nn.functional.pad(d_pnl.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
    y_pad = torch.nn.functional.pad(y_rel.unsqueeze(0), (0, pad_w, 0, pad_h), mode="replicate").squeeze(0)
    m_pad = torch.nn.functional.pad(kv_mask.unsqueeze(0), (0, pad_w, 0, pad_h), mode="constant", value=0.0).squeeze(0)
    return t_pad, d_pad, y_pad, m_pad, (h, w)


def prepare_single_view_16bit(
    raw_img: np.ndarray,
    canonical_view: str,
    min_size: int = DEFAULT_MIN_SIZE_TEST,
    max_size: int = DEFAULT_MAX_SIZE_TEST,
    pixel_spacing_mm: Optional[float] = None,
    pnl_norm_mode: str = "mm",
    mm_scale_ref: float = 100.0,
    skin_erosion_frac: float = 0.03,
    rotate_deg: float = 0.0,
    photometric_prob: float = 0.0,
    rng: Optional[np.random.Generator] = None,
    patch_size: int = 14,
) -> Dict[str, Any]:
    """Prépare 1 vue 16-bit native à la volée : canonisation paroi à gauche, 6 ch, PNL `mm`, resize isotrope.

    Retourne un dictionnaire prêt pour `BilateralAsymmetryNet` :
    - `image_6ch`: `FloatTensor (6, H_pad, W_pad)` normalisé par `PIXEL_MEAN_6CH / PIXEL_STD_6CH`
    - `d_pnl_map`: `FloatTensor (H_pad, W_pad)` (en décimètres physiques `0.10 == 1 cm` si `mm`)
    - `y_rel_map`: `FloatTensor (H_pad, W_pad)` dans `[0, 1]` (coordonnée verticale relative à la hauteur du sein)
    - `kv_eroded_mask`: `FloatTensor (H_pad, W_pad)` dans `{0.0, 1.0}` (air + bord peau + pectoral MLO exclus)
    - `orig_hw`, `resized_hw`, `padded_hw`, `flipped_to_left`, `pnl_norm_mode`, `l_pnl_mm`
    """
    img = raw_img[:, :, 0] if raw_img.ndim == 3 else raw_img
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
    cview = "MLO" if "MLO" in str(canonical_view or "").upper() else "CC"

    # 1. Géométrie PNL sur cliché uint16 natif intact (calibration physique mm si pixel_spacing_mm disponible)
    anat = compute_anatomical_pnl_maps(
        img,
        canonical_view=cview,
        skin_erosion_frac=skin_erosion_frac,
        pixel_spacing_mm=pixel_spacing_mm,
        pnl_norm_mode=pnl_norm_mode,
        mm_scale_ref=mm_scale_ref,
    )

    # 2. Canonisation bilatérale : paroi thoracique toujours à GAUCHE (`chest_side == 'left'`)
    flipped_to_left = False
    if anat.get("chest_side") == "right":
        img = np.ascontiguousarray(np.fliplr(img))
        anat = flip_anatomy_maps_horizontal(anat, orig_width=float(orig_w))
        flipped_to_left = True

    # 3. Encodage 6 canaux dual_16bit en float32 AVANT toute rotation (parité exacte SymRoI-XAttn)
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

    # 4. Rotation rigide douce synchronisée avec anat (0 contamination CLAHE)
    if abs(float(rotate_deg)) > 1e-4:
        (ch_r, ch_g, ch_b), anat, _ = rotate_view_and_anatomy(
            (ch_r, ch_g, ch_b), anat, angle_deg=float(rotate_deg), gt_boxes_xyxy=None
        )

    # 5. ResizeShortestEdge isotrope à la volée
    new_h, new_w = compute_isotropic_resize_hw(orig_h, orig_w, int(min_size), int(max_size))
    ch_r_rs = cv2.resize(ch_r, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    ch_g_rs = cv2.resize(ch_g, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    ch_b_rs = cv2.resize(ch_b, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    arr6 = np.stack([ch_r_rs, ch_r_rs, ch_r_rs, ch_b_rs, ch_g_rs, ch_r_rs], axis=0)
    if rng is not None and photometric_prob > 0.0 and float(rng.random()) < float(photometric_prob):
        arr6 = _apply_mild_photometric_spm_only(arr6, rng)

    # Normalisation exacte SymRoI-XAttn / DINOv2 NB04
    mean = np.asarray(PIXEL_MEAN_6CH, dtype=np.float32).reshape(6, 1, 1)
    std = np.asarray(PIXEL_STD_6CH, dtype=np.float32).reshape(6, 1, 1)
    arr6_norm = (arr6 - mean) / std

    # Redimensionnement des cartes anatomiques vers (new_h, new_w)
    d_rs = cv2.resize(anat["d_pnl_map"].astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    kv_rs = (
        cv2.resize(anat["kv_eroded_mask"].astype(np.float32), (new_w, new_h), interpolation=cv2.INTER_NEAREST) > 0.5
    ).astype(np.float32)

    # Coordonnée verticale relative `y_rel` normalisée par l'étendue verticale du parenchyme (invariante au crop)
    ys = np.where(kv_rs.sum(axis=1) > 0)[0]
    if len(ys) >= 2:
        y_min, y_max = float(ys[0]), float(ys[-1])
        y_lin = np.clip((np.arange(new_h, dtype=np.float32) - y_min) / max(y_max - y_min, 1.0), 0.0, 1.0)
    else:
        y_lin = np.linspace(0.0, 1.0, new_h, dtype=np.float32)
    y_rel_rs = np.broadcast_to(y_lin[:, None], (new_h, new_w)).copy()

    # Padding minimal côté air (bas / droite) vers un multiple de 14
    t_img = torch.from_numpy(np.ascontiguousarray(arr6_norm, dtype=np.float32))
    t_d = torch.from_numpy(np.ascontiguousarray(d_rs, dtype=np.float32))
    t_y = torch.from_numpy(np.ascontiguousarray(y_rel_rs, dtype=np.float32))
    t_kv = torch.from_numpy(np.ascontiguousarray(kv_rs, dtype=np.float32))
    t_img, t_d, t_y, t_kv, _ = pad_to_patch_multiple(t_img, t_d, t_y, t_kv, patch_size=int(patch_size))

    return {
        "image_6ch": t_img,
        "d_pnl_map": t_d,
        "y_rel_map": t_y,
        "kv_eroded_mask": t_kv,
        "orig_hw": (orig_h, orig_w),
        "resized_hw": (new_h, new_w),
        "padded_hw": (int(t_img.shape[1]), int(t_img.shape[2])),
        "flipped_to_left": flipped_to_left,
        "pnl_norm_mode": str(anat.get("pnl_norm_mode", "pnl")),
        "l_pnl_mm": anat.get("l_pnl_mm"),
    }


def resolve_png_path(png_name: str, search_dirs: Sequence[str | Path]) -> Optional[Path]:
    """Résout le chemin complet d'un PNG 16-bit dans une liste de dossiers locaux/Drive."""
    if not png_name:
        return None
    p_direct = Path(png_name)
    if p_direct.is_file():
        return p_direct
    bn = p_direct.name
    for d in search_dirs:
        cand = Path(d) / bn
        if cand.is_file():
            return cand
    return None


class BilateralExamDataset16Bit(Dataset):
    """Dataset 4-vues (`L_CC, R_CC, L_MLO, R_MLO`) lisant les PNG 16-bit natifs avec multi-échelle à la volée."""

    def __init__(
        self,
        cohort_df: pd.DataFrame,
        png_search_dirs: Sequence[str | Path],
        pixel_spacing_map: Optional[Mapping[str, Any]] = None,
        is_train: bool = True,
        min_sizes_train: Sequence[int] = DEFAULT_MIN_SIZES_TRAIN,
        max_size_train: int = DEFAULT_MAX_SIZE_TRAIN,
        min_size_test: int = DEFAULT_MIN_SIZE_TEST,
        max_size_test: int = DEFAULT_MAX_SIZE_TEST,
        swap_lr_prob: float = 0.5,
        rotate_deg_max: float = 5.0,
        photometric_prob: float = 0.4,
        pnl_norm_mode: str = "mm",
        seed: int = 42,
    ):
        self.df = cohort_df.reset_index(drop=True).copy()
        self.png_search_dirs = [Path(d) for d in png_search_dirs]
        self.pixel_spacing_map = dict(pixel_spacing_map or {})
        self.is_train = bool(is_train)
        self.min_sizes_train = tuple(int(s) for s in min_sizes_train)
        self.max_size_train = int(max_size_train)
        self.min_size_test = int(min_size_test)
        self.max_size_test = int(max_size_test)
        self.swap_lr_prob = float(swap_lr_prob) if self.is_train else 0.0
        self.rotate_deg_max = float(rotate_deg_max) if self.is_train else 0.0
        self.photometric_prob = float(photometric_prob) if self.is_train else 0.0
        self.pnl_norm_mode = str(pnl_norm_mode)
        self.base_seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.df)

    def _lookup_spacing(self, png_name: str, dicom_path: str) -> Optional[float]:
        for key in (Path(png_name).name, str(dicom_path)):
            if key in self.pixel_spacing_map:
                v = self.pixel_spacing_map[key]
                if isinstance(v, Mapping):
                    v = v.get("mm_per_px") or v.get("pixel_spacing_mm")
                if v is not None and float(v) > 0:
                    return float(v)
        return None

    def _load_uint16(self, png_name: str) -> np.ndarray:
        fp = resolve_png_path(png_name, self.png_search_dirs)
        if fp is None:
            raise FileNotFoundError(f"PNG 16-bit introuvable : {png_name} (dossiers={self.png_search_dirs})")
        arr = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Échec lecture PNG 16-bit : {fp}")
        return arr

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[int(idx)]
        rng = np.random.default_rng(self.base_seed + 1000003 * self._epoch + 7919 * int(idx))

        if self.is_train:
            min_sz = int(self.min_sizes_train[int(rng.integers(0, len(self.min_sizes_train)))])
            max_sz = self.max_size_train
        else:
            min_sz = self.min_size_test
            max_sz = self.max_size_test

        do_swap = bool(self.is_train and self.swap_lr_prob > 0.0 and float(rng.random()) < self.swap_lr_prob)

        views_out: Dict[str, Dict[str, Any]] = {}
        for vkey in ("L_CC", "R_CC", "L_MLO", "R_MLO"):
            png_name = str(row.get(f"resolved_png_{vkey}") or row.get(f"png_{vkey}") or "")
            dcm_path = str(row.get(f"dicom_{vkey}") or "")
            raw = self._load_uint16(png_name)
            ps_mm = self._lookup_spacing(png_name, dcm_path)
            rot = float(rng.uniform(-self.rotate_deg_max, self.rotate_deg_max)) if self.rotate_deg_max > 0 else 0.0
            cview = "MLO" if "MLO" in vkey else "CC"
            views_out[vkey] = prepare_single_view_16bit(
                raw_img=raw,
                canonical_view=cview,
                min_size=min_sz,
                max_size=max_sz,
                pixel_spacing_mm=ps_mm,
                pnl_norm_mode=self.pnl_norm_mode,
                rotate_deg=rot,
                photometric_prob=self.photometric_prob,
                rng=rng if self.is_train else None,
            )

        y_left = int(row["y_left"])
        y_right = int(row["y_right"])
        y_exam = int(row["y_exam"])
        if do_swap:
            views_out["L_CC"], views_out["R_CC"] = views_out["R_CC"], views_out["L_CC"]
            views_out["L_MLO"], views_out["R_MLO"] = views_out["R_MLO"], views_out["L_MLO"]
            y_left, y_right = y_right, y_left

        return {
            "acc_anon": str(row["acc_str"]),
            "empi_anon": str(row["pid_str"]),
            "split": str(row["split"]),
            "cohort_role": str(row["cohort_role"]),
            "manufacturer": str(row.get("manufacturer", "Unknown")),
            "tissueden_clean": int(row["tissueden_clean"]) if pd.notna(row.get("tissueden_clean")) else -1,
            "age_at_study": float(row["age_at_study"]) if pd.notna(row.get("age_at_study")) else float("nan"),
            "histology": str(row.get("histology", "Unknown")),
            "primary_morphology": str(row.get("primary_morphology", "Unknown")),
            "y_exam": y_exam,
            "y_left": y_left,
            "y_right": y_right,
            "is_bilateral_cancer": int(row.get("is_bilateral_cancer", 0)),
            "swapped_lr": do_swap,
            "views": views_out,
        }
