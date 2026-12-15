"""16-bit Multi-Windowing BGR mapper and paired (CC, MLO) augmentations."""

from __future__ import annotations

import copy
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

_CLAHE_POOL: Dict[float, cv2.CLAHE] = {}


def _get_clahe16(clip_limit: float = 2.0) -> cv2.CLAHE:
    key = round(float(clip_limit), 2)
    if key not in _CLAHE_POOL:
        _CLAHE_POOL[key] = cv2.createCLAHE(clipLimit=float(key), tileGridSize=(8, 8))
    return _CLAHE_POOL[key]


def build_3ch_16bit_bgr(
    img_raw: np.ndarray,
    input_mode: str = "multi_window_16bit",
    apply_window_jitter: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Convert raw 16-bit mammogram into continuous float32 BGR in [0.0, 255.0].

    Channels (BGR, matching Detectron2 Faster R-CNN 08d convention):
      - B (0): Native 16-bit CLAHE (CV_16UC1) for spicules & architectural distortions
      - G (1): Dense fibroglandular window [p25_fg, p99.5_fg]
      - R (2): Global breast window [p1, p99]
    """
    if input_mode not in ("multi_window_16bit", "linear_16bit_x3"):
        raise ValueError(f"Invalid input_mode: {input_mode}")

    img = img_raw[:, :, 0] if img_raw.ndim == 3 else img_raw
    step = max(1, min(img.shape[:2]) // 300)
    sub = img[::step, ::step]
    rng = rng or np.random.default_rng()

    if apply_window_jitter:
        lo_p = float(rng.uniform(0.5, 2.0))
        hi_p = float(rng.uniform(98.5, 99.7))
        lo_dp = float(rng.uniform(15.0, 35.0))
        hi_dp = float(rng.uniform(99.0, 99.8))
        clahe_clip = float(rng.choice((1.5, 2.0, 2.5)))
    else:
        lo_p, hi_p = 1.0, 99.0
        lo_dp, hi_dp = 25.0, 99.5
        clahe_clip = 2.0

    lo_g, hi_g = np.percentile(sub, (lo_p, hi_p))
    img_f32 = img.astype(np.float32)
    f_glob = np.clip((img_f32 - np.float32(lo_g)) / np.float32(max(float(hi_g - lo_g), 1e-6)), 0.0, 1.0)
    ch_r = (f_glob * np.float32(255.0)).astype(np.float32)

    meta: Dict[str, Any] = {
        "applied": bool(apply_window_jitter),
        "lo_p": lo_p,
        "hi_p": hi_p,
        "lo_dp": lo_dp,
        "hi_dp": hi_dp,
        "clahe_clip": clahe_clip,
    }

    if input_mode == "linear_16bit_x3":
        return np.repeat(ch_r[:, :, None], 3, axis=2), meta

    fg_mask = sub > lo_g
    fg = sub[fg_mask] if int(fg_mask.sum()) >= 64 else sub
    lo_d, hi_d = np.percentile(fg, (lo_dp, hi_dp))
    f_dense = np.clip((img_f32 - np.float32(lo_d)) / np.float32(max(float(hi_d - lo_d), 1e-6)), 0.0, 1.0)
    ch_g = (f_dense * np.float32(255.0)).astype(np.float32)

    u16_norm = np.round(f_glob * np.float32(65535.0)).astype(np.uint16)
    clahe_u16 = _get_clahe16(clahe_clip).apply(u16_norm)
    ch_b = (clahe_u16.astype(np.float32) * np.float32(255.0 / 65535.0)).astype(np.float32)

    return np.stack([ch_b, ch_g, ch_r], axis=2), meta


def apply_post_resize_photometric(
    image: np.ndarray,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Fast post-resize vectorized float32 gamma/contrast/brightness/noise augmentation.

    Strictly preserves pure air background at 0.0 via tissue_mask on Global channel [R].
    """
    rng = rng or np.random.default_rng()
    tissue_mask = (image[:, :, 2:3] > np.float32(0.025)).astype(np.float32)
    x = np.clip(image * np.float32(1.0 / 255.0), 0.0, 1.0)

    gamma = float(rng.uniform(0.85, 1.15))
    alpha = float(rng.uniform(0.88, 1.12))
    beta = float(rng.uniform(-0.04, 0.04))
    noise_sigma = float(rng.uniform(0.003, 0.015)) if float(rng.random()) < 0.50 else 0.0

    np.power(x, np.float32(gamma), out=x)
    x -= np.float32(0.5)
    x *= np.float32(alpha)
    x += np.float32(0.5 + beta)
    if noise_sigma > 0.0:
        x += rng.normal(0.0, noise_sigma, size=(x.shape[0], x.shape[1], 1)).astype(np.float32)
    np.clip(x, 0.0, 1.0, out=x)
    x *= tissue_mask
    x *= np.float32(255.0)
    return x, {"gamma": gamma, "alpha": alpha, "beta": beta, "noise_sigma": noise_sigma}


def apply_lesion_aware_crop(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    annos: Optional[List[Dict[str, Any]]] = None,
    scale_range: Tuple[float, float] = (0.65, 0.90),
    min_area_retention: float = 0.50,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]], Dict[str, Any]]:
    """Non-centered lesion-aware crop [0.65, 0.90] matching NB 08d Train logic."""
    rng = rng or np.random.default_rng()
    h_im, w_im = image.shape[:2]
    annos = list(annos or [])
    if h_im < 64 or w_im < 64:
        return image, boxes_xyxy, annos, {"applied": False}

    s_min, s_max = float(scale_range[0]), float(scale_range[1])
    ch = max(64, min(h_im, int(round(h_im * float(rng.uniform(s_min, s_max))))))
    cw = max(64, min(w_im, int(round(w_im * float(rng.uniform(s_min, s_max))))))

    if len(boxes_xyxy) > 0:
        tgt_idx = int(rng.integers(0, len(boxes_xyxy)))
        tx1, ty1, tx2, ty2 = [float(v) for v in boxes_xyxy[tgt_idx]]
        tx1 = max(0.0, min(float(w_im), tx1))
        ty1 = max(0.0, min(float(h_im), ty1))
        tx2 = max(tx1, min(float(w_im), tx2))
        ty2 = max(ty1, min(float(h_im), ty2))

        cw = min(w_im, max(cw, int(math.ceil((tx2 - tx1) * 1.10))))
        ch = min(h_im, max(ch, int(math.ceil((ty2 - ty1) * 1.10))))

        x0_min = max(0, int(math.ceil(tx2)) - cw)
        x0_max = min(w_im - cw, int(math.floor(tx1)))
        y0_min = max(0, int(math.ceil(ty2)) - ch)
        y0_max = min(h_im - ch, int(math.floor(ty1)))

        x0 = int(rng.integers(x0_min, x0_max + 1)) if x0_min <= x0_max else max(0, min(w_im - cw, int(round(0.5 * (tx1 + tx2) - 0.5 * cw))))
        y0 = int(rng.integers(y0_min, y0_max + 1)) if y0_min <= y0_max else max(0, min(h_im - ch, int(round(0.5 * (ty1 + ty2) - 0.5 * ch))))

        kept_boxes: List[List[float]] = []
        kept_annos: List[Dict[str, Any]] = []
        for idx, (ax1, ay1, ax2, ay2) in enumerate(boxes_xyxy.tolist()):
            orig_area = max((ax2 - ax1) * (ay2 - ay1), 1e-6)
            nx1 = max(0.0, float(ax1) - x0)
            ny1 = max(0.0, float(ay1) - y0)
            nx2 = min(float(cw), float(ax2) - x0)
            ny2 = min(float(ch), float(ay2) - y0)
            nw, nh = nx2 - nx1, ny2 - ny1
            if nw < 4.0 or nh < 4.0 or (nw * nh) / orig_area < min_area_retention:
                continue
            kept_boxes.append([nx1, ny1, nx2, ny2])
            if idx < len(annos):
                na = copy.deepcopy(annos[idx])
                na["bbox"] = [nx1, ny1, nw, nh]
                na["area"] = float(nw * nh)
                kept_annos.append(na)

        if not kept_boxes:
            return image, boxes_xyxy, annos, {"applied": False}
        out_boxes = np.asarray(kept_boxes, dtype=np.float32).reshape(-1, 4)
    else:
        # Healthy image: pick crop containing >= 15% breast foreground tissue
        glob_plane = image[:, :, 2]
        best_x0, best_y0, best_fg = 0, 0, -1.0
        max_x, max_y = max(0, w_im - cw), max(0, h_im - ch)
        for _ in range(5):
            cx0 = int(rng.integers(0, max_x + 1)) if max_x > 0 else 0
            cy0 = int(rng.integers(0, max_y + 1)) if max_y > 0 else 0
            fg_frac = float((glob_plane[cy0 : cy0 + ch : 4, cx0 : cx0 + cw : 4] > 1.0).mean())
            if fg_frac > best_fg:
                best_x0, best_y0, best_fg = cx0, cy0, fg_frac
            if fg_frac >= 0.15:
                break
        x0, y0 = best_x0, best_y0
        out_boxes = np.zeros((0, 4), dtype=np.float32)
        kept_annos = []

    cropped = np.ascontiguousarray(image[y0 : y0 + ch, x0 : x0 + cw, :])
    return cropped, out_boxes, kept_annos, {
        "applied": True,
        "x0": int(x0),
        "y0": int(y0),
        "cw": int(cw),
        "ch": int(ch),
        "orig_w": int(w_im),
        "orig_h": int(h_im),
    }


def apply_horizontal_flip(image: np.ndarray, boxes_xyxy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Anatomically valid horizontal flip ONLY (never vertical flip)."""
    w_im = image.shape[1]
    flipped = np.ascontiguousarray(image[:, ::-1, :])
    if len(boxes_xyxy) == 0:
        return flipped, boxes_xyxy.copy()
    nb = boxes_xyxy.copy()
    nb[:, 0] = float(w_im) - boxes_xyxy[:, 2]
    nb[:, 2] = float(w_im) - boxes_xyxy[:, 0]
    return flipped, nb


def resize_float32_short_edge(
    image: np.ndarray,
    boxes_xyxy: np.ndarray,
    short_edge: int,
    max_size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear float32 short-edge resize preserving Detectron2 geometry (no uint8 truncation)."""
    h_im, w_im = image.shape[:2]
    if h_im <= 0 or w_im <= 0:
        return image, boxes_xyxy
    scale = float(short_edge) / float(min(h_im, w_im))
    if h_im < w_im:
        newh, neww = float(short_edge), scale * w_im
    else:
        newh, neww = scale * h_im, float(short_edge)
    if max(newh, neww) > float(max_size):
        scale = float(max_size) / float(max(newh, neww))
        newh *= scale
        neww *= scale
    th = max(1, int(round(newh)))
    tw = max(1, int(round(neww)))

    if (th, tw) == (h_im, w_im):
        return image, boxes_xyxy.copy()

    t = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1))).unsqueeze(0)
    t_res = F.interpolate(t, size=(th, tw), mode="bilinear", align_corners=False)
    out_img = np.ascontiguousarray(t_res.squeeze(0).numpy().transpose(1, 2, 0))

    if len(boxes_xyxy) == 0:
        return out_img, boxes_xyxy.copy()
    sx = float(tw) / float(w_im)
    sy = float(th) / float(h_im)
    out_boxes = boxes_xyxy.copy()
    out_boxes[:, [0, 2]] *= sx
    out_boxes[:, [1, 3]] *= sy
    return out_img, out_boxes


class PairedMammogramMapper:
    """Loads & preprocesses a (CC, MLO) pair into continuous 16-bit BGR float32 tensors."""

    def __init__(
        self,
        primary_img_dir: str,
        companion_img_dirs: Optional[Sequence[str]] = None,
        is_train: bool = True,
        input_mode: str = "multi_window_16bit",
        min_size_train: Sequence[int] = (640, 672, 704, 736, 768, 800),
        max_size_train: int = 1333,
        min_size_test: int = 800,
        max_size_test: int = 1333,
        use_horizontal_flip: bool = True,
        use_photometric_aug: bool = True,
        photometric_aug_prob: float = 0.80,
        use_lesion_aware_crop: bool = False,
        lesion_crop_prob: float = 0.35,
        lesion_crop_scale: Tuple[float, float] = (0.65, 0.90),
        seed: Optional[int] = None,
    ):
        self.primary_img_dir = str(primary_img_dir)
        self.companion_img_dirs = [str(d) for d in (companion_img_dirs or []) if d]
        self.is_train = bool(is_train)
        self.input_mode = input_mode
        self.min_size_train = tuple(int(s) for s in min_size_train)
        self.max_size_train = int(max_size_train)
        self.min_size_test = int(min_size_test)
        self.max_size_test = int(max_size_test)
        self.use_horizontal_flip = bool(use_horizontal_flip)
        self.use_photometric_aug = bool(use_photometric_aug)
        self.photometric_aug_prob = float(photometric_aug_prob)
        self.use_lesion_aware_crop = bool(use_lesion_aware_crop)
        self.lesion_crop_prob = float(lesion_crop_prob)
        self.lesion_crop_scale = (float(lesion_crop_scale[0]), float(lesion_crop_scale[1]))
        self._rng = np.random.default_rng(seed)

    def _resolve_image_path(self, file_name: str) -> str:
        base = os.path.basename(file_name)
        for root in [self.primary_img_dir] + self.companion_img_dirs:
            cand = os.path.join(root, file_name)
            if os.path.isfile(cand):
                return cand
            cand_base = os.path.join(root, base)
            if os.path.isfile(cand_base):
                return cand_base
        raise FileNotFoundError(f"16-bit PNG not found for {file_name} in {[self.primary_img_dir] + self.companion_img_dirs}")

    def _process_view(
        self,
        view_entry: Optional[Dict[str, Any]],
        force_hflip: Optional[bool] = None,
        short_edge_override: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        if view_entry is None:
            return None

        img_path = self._resolve_image_path(view_entry["file_name"])
        raw = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"OpenCV failed to decode image: {img_path}")

        supervise = bool(view_entry.get("supervise", True))
        apply_photo = bool(self.is_train and self.use_photometric_aug and (float(self._rng.random()) < self.photometric_aug_prob))
        image_bgr, photo_meta = build_3ch_16bit_bgr(
            raw,
            input_mode=self.input_mode,
            apply_window_jitter=apply_photo,
            rng=self._rng,
        )

        annos = [dict(a) for a in view_entry.get("annotations", []) if a.get("iscrowd", 0) == 0] if supervise else []
        boxes_xyxy = np.asarray(
            [
                [float(a["bbox"][0]), float(a["bbox"][1]), float(a["bbox"][0]) + float(a["bbox"][2]), float(a["bbox"][1]) + float(a["bbox"][3])]
                for a in annos
            ],
            dtype=np.float32,
        ).reshape(-1, 4)

        crop_meta: Dict[str, Any] = {"applied": False}
        if self.is_train and supervise and self.use_lesion_aware_crop and (float(self._rng.random()) < self.lesion_crop_prob):
            image_bgr, boxes_xyxy, annos, crop_meta = apply_lesion_aware_crop(
                image_bgr, boxes_xyxy, annos=annos, scale_range=self.lesion_crop_scale, rng=self._rng
            )

        # Short-edge resize (synchronized across pair when short_edge_override is passed)
        if self.is_train:
            short_edge = int(short_edge_override) if short_edge_override is not None else int(self._rng.choice(self.min_size_train))
            max_sz = self.max_size_train
        else:
            short_edge = self.min_size_test
            max_sz = self.max_size_test

        image_bgr, boxes_xyxy = resize_float32_short_edge(image_bgr, boxes_xyxy, short_edge=short_edge, max_size=max_sz)

        # Synchronized horizontal flip ONLY (never vertical!) preserving CC<->MLO chest-wall alignment
        if force_hflip is None:
            do_flip = bool(self.is_train and self.use_horizontal_flip and (float(self._rng.random()) < 0.50))
        else:
            do_flip = bool(force_hflip)
        if do_flip:
            image_bgr, boxes_xyxy = apply_horizontal_flip(image_bgr, boxes_xyxy)
        flipped_h = do_flip

        # Post-resize photometric jitter on tissue only
        if apply_photo:
            image_bgr, post_meta = apply_post_resize_photometric(image_bgr, rng=self._rng)
            photo_meta.update(post_meta)

        out_h, out_w = image_bgr.shape[:2]
        image_tensor = torch.as_tensor(np.ascontiguousarray(image_bgr.transpose(2, 0, 1)), dtype=torch.float32)

        return {
            "image": image_tensor,
            "height": int(out_h),
            "width": int(out_w),
            "orig_height": int(view_entry.get("height") or raw.shape[0]),
            "orig_width": int(view_entry.get("width") or raw.shape[1]),
            "image_id": int(view_entry.get("image_id", -1)),
            "file_name": str(view_entry["file_name"]),
            "supervise": supervise,
            "view": str(view_entry.get("view", "")),
            "canonical_view": str(view_entry.get("canonical_view", "")),
            "boxes_xyxy": torch.as_tensor(boxes_xyxy, dtype=torch.float32).reshape(-1, 4),
            "labels": torch.zeros((len(boxes_xyxy),), dtype=torch.int64),
            "tissueden_clean": view_entry.get("tissueden_clean"),
            "manufacturer": str(view_entry.get("manufacturer") or "Unknown"),
            "exam_source": str(view_entry.get("exam_source") or "unknown"),
            "is_positive": bool(view_entry.get("is_positive", len(boxes_xyxy) > 0)),
            "annotations_meta": annos,
            "aug_meta": {"photo": photo_meta, "crop": crop_meta, "flipped_h": flipped_h},
        }

    def __call__(self, pair_record: Dict[str, Any]) -> Dict[str, Any]:
        # Synchronize horizontal flip and short-edge scale across (CC, MLO) pair
        flip_pair = bool(self.is_train and self.use_horizontal_flip and (float(self._rng.random()) < 0.50))
        short_pair = int(self._rng.choice(self.min_size_train)) if self.is_train else None
        cc_out = self._process_view(pair_record.get("cc"), force_hflip=flip_pair, short_edge_override=short_pair)
        mlo_out = self._process_view(pair_record.get("mlo"), force_hflip=flip_pair, short_edge_override=short_pair)
        has_both = bool(cc_out is not None and mlo_out is not None)
        return {
            "pair_id": str(pair_record.get("pair_id", "")),
            "empi_anon": str(pair_record.get("empi_anon", "")),
            "acc_anon": str(pair_record.get("acc_anon", "")),
            "side": str(pair_record.get("side", "")),
            "pairing_type": str(pair_record.get("pairing_type", "")),
            "has_both_views": has_both,
            "cc": cc_out,
            "mlo": mlo_out,
        }
