"""Unified ipsilateral EC-CrossSE (CC <-> MLO) multi-view architecture on top of 08f v3."""

from src.multiview_4v.ec_cross_se import (
    ECCrossSEFPNBridge,
    EpipolarContrastiveCrossSE,
    SiameseECCrossSEDetector,
    compute_anatomical_pnl_maps,
    flip_anatomy_maps_horizontal,
)

__all__ = [
    "compute_anatomical_pnl_maps",
    "flip_anatomy_maps_horizontal",
    "EpipolarContrastiveCrossSE",
    "ECCrossSEFPNBridge",
    "SiameseECCrossSEDetector",
]
