"""Moteur de déploiement et d'inférence autonome (`AsymmetryInferenceEngine`) avec Model Bundle signé SHA-256.

Bonnes pratiques de déploiement clinique :
- Export atomique d'un bundle autonome :
  - `model_bundle.pt` (poids entraînables légers : tête + Lite-SPM + LoRA éventuel),
  - `config.json` (`BilateralModelConfig`),
  - `calibration_val.json` (température `T` + 3 seuils cliniques `youden`, `sens90`, `spec90` figés sur Val),
  - `bundle_manifest_sha256.json` (empreintes SHA-256 vérifiées au chargement).
- Deux points d'entrée d'inférence :
  1. `predict_from_png_paths(png_paths_4v, pixel_spacing_mm_4v)` (prétraitement 16-bit identique à `SymRoI-XAttn`) ;
  2. `predict_from_features(views_feats)` (inférence sur grilles DINOv2 pré-extraites).
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.asymmetry.bilateral_model import BilateralAsymmetryNet, BilateralModelConfig
from src.asymmetry.preprocessing import (
    DEFAULT_MAX_SIZE_TEST,
    DEFAULT_MIN_SIZE_TEST,
    prepare_single_view_16bit,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(f"{path}.tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(path))


def _extract_bundle_weights(model: nn.Module) -> Dict[str, torch.Tensor]:
    sd = {}
    for name, tensor in model.state_dict().items():
        if name.startswith("backbone.model.") and (
            "lora_A" not in name and "lora_B" not in name and not name.startswith("backbone.model.norm.")
        ):
            continue
        sd[name] = tensor.detach().cpu()
    return sd


def export_model_bundle(
    model: BilateralAsymmetryNet,
    model_cfg: BilateralModelConfig,
    calibration_doc: Mapping[str, Any],
    bundle_dir: str | Path,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Exporte un Model Bundle autonome et signé SHA-256 prêt pour le déploiement."""
    bdir = Path(bundle_dir)
    bdir.mkdir(parents=True, exist_ok=True)

    weights_path = bdir / "model_bundle.pt"
    cfg_path = bdir / "config.json"
    calib_path = bdir / "calibration_val.json"
    manifest_path = bdir / "bundle_manifest_sha256.json"

    tmp_pt = Path(f"{weights_path}.tmp.{os.getpid()}")
    torch.save({"trainable_state_dict": _extract_bundle_weights(model)}, tmp_pt)
    os.replace(str(tmp_pt), str(weights_path))

    _atomic_write_json(cfg_path, model_cfg.to_dict())
    _atomic_write_json(calib_path, dict(calibration_doc))

    manifest = {
        "schema": "asym_deployment_bundle_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files_sha256": {
            "model_bundle.pt": _sha256_file(weights_path),
            "config.json": _sha256_file(cfg_path),
            "calibration_val.json": _sha256_file(calib_path),
        },
        "metadata": dict(extra_metadata or {}),
    }
    _atomic_write_json(manifest_path, manifest)
    return bdir


class AsymmetryInferenceEngine:
    """Moteur d'inférence clinique calibré pour l'asymétrie bilatérale 4-vues."""

    def __init__(
        self,
        model: BilateralAsymmetryNet,
        calibration: Mapping[str, Any],
        device: torch.device,
        bundle_sha256: str = "",
        use_bf16: bool = True,
    ):
        self.model = model.to(device).eval()
        self.device = device
        self.temperature = float(calibration.get("temperature", 1.0))
        self.thresholds = {k: float(v) for k, v in calibration.get("thresholds", {"youden": 0.5, "sens90": 0.3, "spec90": 0.7}).items()}
        self.bundle_sha256 = str(bundle_sha256)
        self.use_bf16 = bool(use_bf16 and device.type == "cuda")

    @classmethod
    def from_bundle(
        cls,
        bundle_dir: str | Path,
        dinov2_ckpt_path: Optional[str] = None,
        device: str = "auto",
        verify_sha256: bool = True,
        vit_model_override: Optional[nn.Module] = None,
    ) -> "AsymmetryInferenceEngine":
        """Recharge un Model Bundle vérifié SHA-256 et prépare le moteur en mode `.eval()`."""
        bdir = Path(bundle_dir)
        manifest_path = bdir / "bundle_manifest_sha256.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifeste SHA-256 absent dans {bdir}")
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if verify_sha256:
            for fname, expected_hex in manifest.get("files_sha256", {}).items():
                actual_hex = _sha256_file(bdir / fname)
                if actual_hex != expected_hex:
                    raise ValueError(f"Intégrité SHA-256 compromise pour {fname} : attendu {expected_hex}, obtenu {actual_hex}")

        with open(bdir / "config.json", "r", encoding="utf-8") as f:
            cfg_dict = json.load(f)
        if dinov2_ckpt_path is not None:
            cfg_dict["dinov2_ckpt_path"] = str(dinov2_ckpt_path)
        model_cfg = BilateralModelConfig(**cfg_dict)

        with open(bdir / "calibration_val.json", "r", encoding="utf-8") as f:
            calib = json.load(f)

        dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available()) else ("cpu" if device == "auto" else device))
        model = BilateralAsymmetryNet(model_cfg, vit_model_override=vit_model_override)
        bundle_pt = torch.load(bdir / "model_bundle.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(bundle_pt["trainable_state_dict"], strict=False)
        return cls(
            model=model,
            calibration=calib,
            device=dev,
            bundle_sha256=manifest["files_sha256"]["model_bundle.pt"][:16],
        )

    def _format_output(self, raw_out: Mapping[str, Any], latency_ms: float, return_heatmaps: bool) -> Dict[str, Any]:
        t = max(self.temperature, 1e-4)
        l_ex = float(raw_out["logit_exam"].float().item())
        l_l = float(raw_out["logit_left"].float().item())
        l_r = float(raw_out["logit_right"].float().item())

        p_exam = float(1.0 / (1.0 + np.exp(-np.clip(l_ex / t, -40.0, 40.0))))
        p_left = float(1.0 / (1.0 + np.exp(-np.clip(l_l / t, -40.0, 40.0))))
        p_right = float(1.0 / (1.0 + np.exp(-np.clip(l_r / t, -40.0, 40.0))))

        flags = {name: bool(p_exam >= tau) for name, tau in self.thresholds.items()}
        laterality = "L" if l_l >= l_r else "R"

        res: Dict[str, Any] = {
            "p_exam": round(p_exam, 5),
            "p_left": round(p_left, 5),
            "p_right": round(p_right, 5),
            "logit_exam": round(l_ex, 5),
            "logit_left": round(l_l, 5),
            "logit_right": round(l_r, 5),
            "laterality_pred": laterality,
            "flags_by_operating_point": flags,
            "thresholds_used": dict(self.thresholds),
            "temperature_used": self.temperature,
            "delta_dpnl_L_mm": round(float(raw_out["delta_dpnl_L_dm"].float().item()) * 100.0, 1),
            "delta_dpnl_R_mm": round(float(raw_out["delta_dpnl_R_dm"].float().item()) * 100.0, 1),
            "latency_ms": round(float(latency_ms), 2),
            "bundle_sha256": self.bundle_sha256,
        }
        if return_heatmaps and "heatmaps" in raw_out:
            res["heatmaps"] = {
                vk: hm.detach().float().cpu().numpy() for vk, hm in raw_out["heatmaps"].items()
            }
        return res

    @torch.no_grad()
    def predict_from_views_tensors(
        self,
        views: Mapping[str, Mapping[str, Any]],
        return_heatmaps: bool = True,
    ) -> Dict[str, Any]:
        """Inférence sur un examen 4 vues déjà préparé via `prepare_single_view_16bit`."""
        t0 = time.perf_counter()
        v_dev = {
            vk: {k: v.to(self.device) for k, v in vd.items() if isinstance(v, torch.Tensor)}
            for vk, vd in views.items()
        }
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            raw = self.model(v_dev, return_heatmaps=return_heatmaps)
        return self._format_output(raw, (time.perf_counter() - t0) * 1000.0, return_heatmaps=return_heatmaps)

    @torch.no_grad()
    def predict_from_features(
        self,
        views_feats: Mapping[str, Mapping[str, torch.Tensor]],
        return_heatmaps: bool = True,
    ) -> Dict[str, Any]:
        """Inférence directement depuis des grilles `grid14` déjà extraites par DINOv2."""
        t0 = time.perf_counter()
        f_dev = {
            vk: {k: v.to(self.device) for k, v in vd.items() if isinstance(v, torch.Tensor)}
            for vk, vd in views_feats.items()
        }
        with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_bf16):
            raw = self.model.forward_from_features(f_dev, return_heatmaps=return_heatmaps)
        return self._format_output(raw, (time.perf_counter() - t0) * 1000.0, return_heatmaps=return_heatmaps)

    @torch.no_grad()
    def predict_from_png_paths(
        self,
        png_paths_4v: Mapping[str, str | Path],
        pixel_spacing_mm_4v: Optional[Mapping[str, Optional[float]]] = None,
        min_size: int = DEFAULT_MIN_SIZE_TEST,
        max_size: int = DEFAULT_MAX_SIZE_TEST,
        return_heatmaps: bool = True,
    ) -> Dict[str, Any]:
        """Inférence complète depuis les 4 fichiers PNG 16-bit natifs (`L_CC, R_CC, L_MLO, R_MLO`)."""
        t0 = time.perf_counter()
        views: Dict[str, Dict[str, Any]] = {}
        ps_map = pixel_spacing_mm_4v or {}
        for vk in ("L_CC", "R_CC", "L_MLO", "R_MLO"):
            fp = Path(png_paths_4v[vk])
            raw = cv2.imread(str(fp), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise IOError(f"Impossible de lire le PNG 16-bit : {fp}")
            views[vk] = prepare_single_view_16bit(
                raw_img=raw,
                canonical_view="MLO" if "MLO" in vk else "CC",
                min_size=min_size,
                max_size=max_size,
                pixel_spacing_mm=ps_map.get(vk),
                pnl_norm_mode="mm",
            )
        out = self.predict_from_views_tensors(views, return_heatmaps=return_heatmaps)
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return out
