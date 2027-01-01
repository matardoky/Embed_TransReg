"""Module indépendant d'asymétrie bilatérale mammaire (`L <-> R`, t = 0, EMBED 16-bit).

Complètement isolé du pipeline de détection `SymRoI-XAttn` :
- `cohort_builder` : cohorte 4-vues CLAIM sans fuite patiente (`1:5` Train, `1:8` Val/Test, dédup aveugle) ;
- `preprocessing` : prétraitement 16-bit Multi-Window & `ResizeShortestEdge` multi-échelle à la volée ;
- `data_prep` : décodage incrémental crash-safe en PNG 16-bit pleine résolution native + `PixelSpacing` ;
- `bilateral_model` : DINOv2 NB04 (+ LoRA 18..23 / Lite-SPM) + tête équivariante `L <-> R` multi-échelle ;
- `metrics` : AUROC + IC 95 %, AUPRC, calibration, matrices de confusion 3 seuils, sous-groupes & heatmaps ;
- `train_eval` : entraîneur `B=1` + accumulation stratifiée (`accum=12`), `EMA`, `Early Stopping`, crash-safe ;
- `inference` : `AsymmetryInferenceEngine` et export/rechargement de Model Bundle signé SHA-256.
"""

from __future__ import annotations

__all__ = [
    "cohort_builder",
    "preprocessing",
    "data_prep",
    "bilateral_model",
    "metrics",
    "train_eval",
    "inference",
]
