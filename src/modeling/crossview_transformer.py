"""Bidirectional Cross-View Transformer with LayerScale residual gating."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class CrossviewLayer(nn.Module):
    """Single cross-attention + FFN layer for query view attending to companion view."""

    def __init__(
        self,
        d_model: int = 1024,
        nhead: int = 8,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_self_attn: bool = False,
    ):
        super().__init__()
        self.use_self_attn = bool(use_self_attn)
        if self.use_self_attn:
            self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.norm0 = nn.LayerNorm(d_model)
            self.dropout0 = nn.Dropout(dropout)

        self.multihead_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.activation = nn.ReLU(inplace=True)
        self.dropout_ffn = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        pos_tgt: Optional[torch.Tensor] = None,
        pos_mem: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = tgt
        if self.use_self_attn:
            q_self = x + pos_tgt if pos_tgt is not None else x
            self_out, _ = self.self_attn(
                q_self, q_self, x, key_padding_mask=tgt_key_padding_mask, need_weights=False
            )
            x = self.norm0(x + self.dropout0(self_out))

        q = x + pos_tgt if pos_tgt is not None else x
        k = memory + pos_mem if pos_mem is not None else memory
        attn_out, attn_weights = self.multihead_attn(
            query=q,
            key=k,
            value=memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=True,
        )
        x = self.norm1(x + self.dropout1(attn_out))
        ffn_out = self.linear2(self.dropout_ffn(self.activation(self.linear1(x))))
        x = self.norm2(x + self.dropout2(ffn_out))
        return x, attn_weights


class CrossviewTransformer(nn.Module):
    """Bidirectional (CC <-> MLO) Cross-View Transformer with LayerScale gating.

    Output preserves exact mono-view identity when gamma == 0:
        out_cc  = feat_cc  + gamma_cc  * (transformed_cc  - feat_cc)
        out_mlo = feat_mlo + gamma_mlo * (transformed_mlo - feat_mlo)
    """

    def __init__(
        self,
        d_model: int = 1024,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        use_self_attn: bool = False,
        layerscale_init: float = 1e-3,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.layers_cc_to_mlo = nn.ModuleList(
            [
                CrossviewLayer(d_model, nhead, dim_feedforward, dropout, use_self_attn)
                for _ in range(self.num_layers)
            ]
        )
        self.layers_mlo_to_cc = nn.ModuleList(
            [
                CrossviewLayer(d_model, nhead, dim_feedforward, dropout, use_self_attn)
                for _ in range(self.num_layers)
            ]
        )
        self.gamma_cc = nn.Parameter(torch.full((self.d_model,), float(layerscale_init)))
        self.gamma_mlo = nn.Parameter(torch.full((self.d_model,), float(layerscale_init)))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in (*self.layers_cc_to_mlo, *self.layers_mlo_to_cc):
            for p in module.parameters():
                if p.dim() > 1:
                    nn.init.xavier_uniform_(p)

    def forward(
        self,
        feat_cc: Optional[torch.Tensor],
        feat_mlo: Optional[torch.Tensor],
        pos_cc: Optional[torch.Tensor] = None,
        pos_mlo: Optional[torch.Tensor] = None,
        pad_mask_cc: Optional[torch.Tensor] = None,
        pad_mask_mlo: Optional[torch.Tensor] = None,
        compute_attn: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
        """Run bidirectional cross-view attention, or clean mono-view bypass when one view is absent."""
        empty_attn: Dict[str, Optional[torch.Tensor]] = {
            "attn_cc_to_mlo": None,
            "attn_mlo_to_cc": None,
        }
        if (
            feat_cc is None
            or feat_mlo is None
            or feat_cc.shape[1] == 0
            or feat_mlo.shape[1] == 0
        ):
            return feat_cc, feat_mlo, empty_attn

        x_cc = feat_cc
        attn_cc_to_mlo: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers_cc_to_mlo):
            want_w = bool(compute_attn and (idx == self.num_layers - 1))
            x_cc, w = layer(
                tgt=x_cc,
                memory=feat_mlo,
                pos_tgt=pos_cc,
                pos_mem=pos_mlo,
                tgt_key_padding_mask=pad_mask_cc,
                memory_key_padding_mask=pad_mask_mlo,
                need_weights=want_w,
            )
            if want_w:
                attn_cc_to_mlo = w

        x_mlo = feat_mlo
        attn_mlo_to_cc: Optional[torch.Tensor] = None
        for idx, layer in enumerate(self.layers_mlo_to_cc):
            want_w = bool(compute_attn and (idx == self.num_layers - 1))
            x_mlo, w = layer(
                tgt=x_mlo,
                memory=feat_cc,
                pos_tgt=pos_mlo,
                pos_mem=pos_cc,
                tgt_key_padding_mask=pad_mask_mlo,
                memory_key_padding_mask=pad_mask_cc,
                need_weights=want_w,
            )
            if want_w:
                attn_mlo_to_cc = w

        out_cc = feat_cc + self.gamma_cc.view(1, 1, -1) * (x_cc - feat_cc)
        out_mlo = feat_mlo + self.gamma_mlo.view(1, 1, -1) * (x_mlo - feat_mlo)

        return out_cc, out_mlo, {
            "attn_cc_to_mlo": attn_cc_to_mlo,
            "attn_mlo_to_cc": attn_mlo_to_cc,
        }
