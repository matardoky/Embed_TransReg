"""Sinusoidal 2D positional encoding on normalized proposal centers scaled to [0, 1000]."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class PositionEmbeddingSine(nn.Module):
    """2D sinusoidal positional embedding for RoI proposal centers.

    Matches levi3001/multiview-mamo/detection/position_encoding.py frequency spectrum
    (coordinates in [0, 1000] divided by 10000^(2k/512)) while remaining invariant
    to multi-scale image resizing via (cx / W) * scale, (cy / H) * scale.
    """

    def __init__(
        self,
        num_pos_feats: int = 512,
        temperature: float = 10000.0,
        normalize: bool = True,
        scale: float | None = None,
    ):
        super().__init__()
        self.num_pos_feats = int(num_pos_feats)
        self.temperature = float(temperature)
        self.normalize = bool(normalize)
        if scale is not None and not normalize:
            raise ValueError("normalize should be True when scale is passed")
        # Default scale=1000.0 matches official TransReg pixel-coordinate frequency range [0, ~1000]
        self.scale = float(1000.0 if scale is None else scale)

    def forward(self, boxes_xyxy: torch.Tensor, image_size: Tuple[int, int]) -> torch.Tensor:
        """Encode proposal box centers for one image.

        Args:
            boxes_xyxy: Tensor of shape (N, 4) in [x1, y1, x2, y2] pixel coordinates.
            image_size: (height, width) of the image tensor.
        Returns:
            Tensor of shape (N, 2 * num_pos_feats).
        """
        n_boxes = int(boxes_xyxy.shape[0])
        out_dim = 2 * self.num_pos_feats
        if n_boxes == 0:
            return torch.zeros((0, out_dim), dtype=boxes_xyxy.dtype, device=boxes_xyxy.device)

        cx_raw = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
        cy_raw = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])

        if self.normalize:
            h_im, w_im = float(max(int(image_size[0]), 1)), float(max(int(image_size[1]), 1))
            cx = (cx_raw / w_im).clamp(0.0, 1.0) * self.scale
            cy = (cy_raw / h_im).clamp(0.0, 1.0) * self.scale
        else:
            cx = cx_raw
            cy = cy_raw

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=boxes_xyxy.device)
        dim_t = self.temperature ** (2.0 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats)

        pos_x = cx.float().unsqueeze(-1) / dim_t
        pos_y = cy.float().unsqueeze(-1) / dim_t

        pos_x = torch.stack((pos_x[:, 0::2].sin(), pos_x[:, 1::2].cos()), dim=-1).flatten(1)
        pos_y = torch.stack((pos_y[:, 0::2].sin(), pos_y[:, 1::2].cos()), dim=-1).flatten(1)

        pos = torch.cat((pos_y, pos_x), dim=-1)
        return pos.to(dtype=boxes_xyxy.dtype)

    def forward_batch(
        self,
        boxes_list: Sequence[torch.Tensor],
        image_sizes: Sequence[Tuple[int, int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of variable-length proposal lists with padding mask."""
        if len(boxes_list) == 0:
            raise ValueError("boxes_list cannot be empty")
        device = boxes_list[0].device
        dtype = boxes_list[0].dtype
        out_dim = 2 * self.num_pos_feats
        max_n = max(int(b.shape[0]) for b in boxes_list)
        bsz = len(boxes_list)

        pos_batch = torch.zeros((bsz, max_n, out_dim), dtype=dtype, device=device)
        pad_mask = torch.ones((bsz, max_n), dtype=torch.bool, device=device)
        for i, (b, sz) in enumerate(zip(boxes_list, image_sizes)):
            n = int(b.shape[0])
            if n > 0:
                pos_batch[i, :n] = self.forward(b, sz)
                pad_mask[i, :n] = False
        return pos_batch, pad_mask
