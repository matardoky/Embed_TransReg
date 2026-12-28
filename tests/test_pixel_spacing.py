"""Tests unitaires pour la calibration physique en millimètres (`mm`) de `d_PNL` (règle clinique ACR/IARC ≤ 1 cm)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.data.extract_pixel_spacing import (
    extract_mm_per_px_from_dataset,
    load_pixel_spacing_cache,
)
from src.multiview_4v.anatomy_pnl import compute_anatomical_pnl_maps
from src.multiview_4v.train_sym_roi_xattn import build_dual_16bit_view_and_anatomy


def _make_cc_phantom(height: int, width: int, breast_depth_px: int, half_height_px: int) -> np.ndarray:
    """Construit un fantôme CC 16-bit semi-elliptique (paroi thoracique à gauche)."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    cy = 0.5 * float(height)
    ell = (xx / max(float(breast_depth_px), 1.0)) ** 2 + ((yy - cy) / max(float(half_height_px), 1.0)) ** 2
    img = np.zeros((height, width), dtype=np.uint16)
    img[ell <= 1.0] = 28000
    # Accentue légèrement le centre pour simuler le parenchyme
    img[ell <= 0.6] = 36000
    return img


def test_extract_mm_per_px_priority_and_fallbacks():
    ds_ps = SimpleNamespace(
        PixelSpacing=[0.07, 0.07],
        ImagerPixelSpacing=[0.10, 0.10],
        EstimatedRadiographicMagnificationFactor=1.1,
    )
    mm, src = extract_mm_per_px_from_dataset(ds_ps)
    assert src == "PixelSpacing"
    assert abs(mm - 0.07) < 1e-6

    ds_ips_mag = SimpleNamespace(
        ImagerPixelSpacing=[0.10, 0.10],
        EstimatedRadiographicMagnificationFactor=1.25,
    )
    mm, src = extract_mm_per_px_from_dataset(ds_ips_mag)
    assert src == "ImagerPixelSpacing/Mag"
    assert abs(mm - 0.08) < 1e-6

    ds_ips = SimpleNamespace(ImagerPixelSpacing=[0.094, 0.094])
    mm, src = extract_mm_per_px_from_dataset(ds_ips)
    assert src == "ImagerPixelSpacing"
    assert abs(mm - 0.094) < 1e-6

    ds_bad = SimpleNamespace(PixelSpacing=[-1.0, 0.0], ImagerPixelSpacing=None)
    mm, src = extract_mm_per_px_from_dataset(ds_bad)
    assert mm is None
    assert src == "missing"


def test_load_pixel_spacing_cache_roundtrip(tmp_path: Path):
    cache_path = tmp_path / "pixel_spacing_cache.json"
    doc = {
        "schema": "embed_pixel_spacing_v1",
        "by_file_name": {
            "hologic_cc.png": {"mm_per_px": 0.07, "source": "PixelSpacing"},
            "ge_mlo.png": 0.10,
            "invalid.png": {"mm_per_px": -0.5},
            "none.png": {"mm_per_px": None},
        },
    }
    cache_path.write_text(json.dumps(doc), encoding="utf-8")

    loaded = load_pixel_spacing_cache(cache_path)
    assert loaded == {"hologic_cc.png": 0.07, "ge_mlo.png": 0.10}
    assert load_pixel_spacing_cache(tmp_path / "missing.json") == {}
    assert load_pixel_spacing_cache(None) == {}


def test_physical_mm_invariance_hologic_small_vs_ge_large():
    # Petit sein (8 cm) sur Hologic (0.07 mm/px) vs grand sein (16 cm) sur GE (0.10 mm/px)
    ps_hologic = 0.07
    depth_h_px = int(round(80.0 / ps_hologic))  # 1143 px
    img_h = _make_cc_phantom(height=1000, width=1300, breast_depth_px=depth_h_px, half_height_px=380)

    ps_ge = 0.10
    depth_g_px = int(round(160.0 / ps_ge))  # 1600 px
    img_g = _make_cc_phantom(height=1200, width=1750, breast_depth_px=depth_g_px, half_height_px=450)

    # En mode mm (ref=100.0 => 0.10 == 1.0 cm), 5.0 cm derrière le mamelon vaut ≈ 0.50 sur les deux clichés
    an_h_mm = compute_anatomical_pnl_maps(img_h, "CC", pixel_spacing_mm=ps_hologic, pnl_norm_mode="mm", mm_scale_ref=100.0)
    an_g_mm = compute_anatomical_pnl_maps(img_g, "CC", pixel_spacing_mm=ps_ge, pnl_norm_mode="mm", mm_scale_ref=100.0)

    assert an_h_mm["pnl_norm_mode"] == "mm"
    assert an_g_mm["pnl_norm_mode"] == "mm"
    assert abs(an_h_mm["l_pnl_mm"] - 80.0) < 4.0
    assert abs(an_g_mm["l_pnl_mm"] - 160.0) < 5.0

    def _sample_d_at_5cm(anat, img_shape, ps_mm):
        oh, ow = img_shape
        sh, sw = anat["d_pnl_map"].shape
        nx_orig, ny_orig = anat["nipple_xy"]
        x_5cm = nx_orig - (50.0 / ps_mm)
        sx = int(np.clip(round(x_5cm * sw / ow), 0, sw - 1))
        sy = int(np.clip(round(ny_orig * sh / oh), 0, sh - 1))
        return float(anat["d_pnl_map"][sy, sx])

    d_h_mm = _sample_d_at_5cm(an_h_mm, img_h.shape, ps_hologic)
    d_g_mm = _sample_d_at_5cm(an_g_mm, img_g.shape, ps_ge)
    assert abs(d_h_mm - 0.50) < 0.03
    assert abs(d_g_mm - 0.50) < 0.03
    assert abs(d_h_mm - d_g_mm) < 0.03

    # En mode relatif "pnl", les mêmes 5 cm donnent ~0.625 vs ~0.3125
    an_h_rel = compute_anatomical_pnl_maps(img_h, "CC", pixel_spacing_mm=ps_hologic, pnl_norm_mode="pnl")
    an_g_rel = compute_anatomical_pnl_maps(img_g, "CC", pixel_spacing_mm=ps_ge, pnl_norm_mode="pnl")
    assert an_h_rel["pnl_norm_mode"] == "pnl"
    assert abs(_sample_d_at_5cm(an_h_rel, img_h.shape, ps_hologic) - 0.625) < 0.05
    assert abs(_sample_d_at_5cm(an_g_rel, img_g.shape, ps_ge) - 0.3125) < 0.05


def test_build_dual_16bit_view_and_anatomy_preserves_mm_metadata():
    img = _make_cc_phantom(height=600, width=700, breast_depth_px=550, half_height_px=240)
    tensor6, anat, _, _ = build_dual_16bit_view_and_anatomy(
        raw_img=img,
        canonical_view="CC",
        min_size=256,
        max_size=512,
        do_flip=True,
        rotate_deg=4.0,
        pixel_spacing_mm=0.07,
        pnl_norm_mode="mm",
        mm_scale_ref=100.0,
    )
    assert tensor6.shape[0] == 6
    assert anat["pnl_norm_mode"] == "mm"
    assert abs(anat["pixel_spacing_mm"] - 0.07) < 1e-6
    assert abs(anat["mm_scale_ref"] - 100.0) < 1e-6
    assert anat["l_pnl_mm"] is not None and anat["l_pnl_mm"] > 20.0
