"""Architecture bi-vue ipsilatérale `SymRoI-XAttn` (`CC <-> MLO`) sur Detectron2 Cascade R-CNN."""

from src.multiview_4v.anatomy_pnl import compute_anatomical_pnl_maps, flip_anatomy_maps_horizontal
from src.multiview_4v.roi_xattn import (
    ARCH_NAME,
    RoIXAttnCascadeBridge,
    RoIXAttnHead,
    SiameseRoIXAttnDetector,
    correspondence_hit_rate,
    correspondence_hits,
    register_roixattn_cascade_roi_heads,
)

__all__ = [
    "ARCH_NAME",
    "compute_anatomical_pnl_maps",
    "flip_anatomy_maps_horizontal",
    "RoIXAttnHead",
    "RoIXAttnCascadeBridge",
    "SiameseRoIXAttnDetector",
    "register_roixattn_cascade_roi_heads",
    "correspondence_hits",
    "correspondence_hit_rate",
]
