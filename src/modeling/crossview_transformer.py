"""Bidirectional Cross-View Transformer aligned with levi3001/multiview-mamo + Additive LayerScale."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


class CrossviewLayer(nn.Module):
    """Single TransformerDecoderLayer matching levi3001/multiview-mamo/detection/transformer.py."""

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
    """Bidirectional (CC <-> MLO) Cross-View Transformer with Input LayerNorm & Additive LayerScale.

    Faithful to levi3001/multiview-mamo/detection/transformer.py:
      - Default num_layers = 1 (matching official num_decoder_layers=1).
      - Input LayerNorms (decoder_norm1, decoder_norm2) normalize ReLU RoI features to unit
        scale BEFORE adding sinusoidal positional encodings.
      - Synchronous layer updates across CC and MLO when num_layers > 1.
      - Supports distinct (query, memory) tensors so training never leaks appended GT boxes into K/V.
      - Pure additive residual onto native 08d features:
            out_cc  = feat_cc  + gamma_cc  * u_cc_decoded
            out_mlo = feat_mlo + gamma_mlo * u_mlo_decoded
        preserving exact mono-view identity when gamma == 0 and avoiding scale drift on feat_cc.
    """

    def __init__(
        self,
        d_model: int = 1024,
        nhead: int = 8,
        num_layers: int = 1,
        dim_feedforward: int = 2048,
        dropout: float = 0.15,
        use_self_attn: bool = False,
        layerscale_init: float = 1e-3,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        # Input LayerNorms matching official TwoviewTransformerDecoder.norm1 / norm2
        self.input_norm_cc = nn.LayerNorm(self.d_model)
        self.input_norm_mlo = nn.LayerNorm(self.d_model)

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
        mem_cc: Optional[torch.Tensor] = None,
        mem_mlo: Optional[torch.Tensor] = None,
        pos_mem_cc: Optional[torch.Tensor] = None,
        pos_mem_mlo: Optional[torch.Tensor] = None,
        pad_mask_mem_cc: Optional[torch.Tensor] = None,
        pad_mask_mem_mlo: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Dict[str, Optional[torch.Tensor]]]:
        """Run bidirectional cross-view attention, or clean mono-view bypass when one view is absent."""
        empty_attn: Dict[str, Optional[torch.Tensor]] = {
            "attn_cc_to_mlo": None,
            "attn_mlo_to_cc": None,
        }
        eff_mem_cc = feat_cc if mem_cc is None else mem_cc
        eff_mem_mlo = feat_mlo if mem_mlo is None else mem_mlo

        if (
            feat_cc is None
            or feat_mlo is None
            or eff_mem_cc is None
            or eff_mem_mlo is None
            or feat_cc.shape[1] == 0
            or feat_mlo.shape[1] == 0
            or eff_mem_cc.shape[1] == 0
            or eff_mem_mlo.shape[1] == 0
        ):
            return feat_cc, feat_mlo, empty_attn

        eff_pos_mem_cc = pos_cc if pos_mem_cc is None else pos_mem_cc
        eff_pos_mem_mlo = pos_mlo if pos_mem_mlo is None else pos_mem_mlo
        eff_pad_mem_cc = pad_mask_cc if pad_mask_mem_cc is None else pad_mask_mem_cc
        eff_pad_mem_mlo = pad_mask_mlo if pad_mask_mem_mlo is None else pad_mask_mem_mlo

        # Pre-normalize RoI ReLU features to unit scale matching sinusoidal embeddings
        u_cc = self.input_norm_cc(feat_cc)
        u_mlo = self.input_norm_mlo(feat_mlo)
        same_q_mem = (mem_cc is None) and (mem_mlo is None)
        k_cc = u_cc if same_q_mem else self.input_norm_cc(eff_mem_cc)
        k_mlo = u_mlo if same_q_mem else self.input_norm_mlo(eff_mem_mlo)

        attn_cc_to_mlo: Optional[torch.Tensor] = None
        attn_mlo_to_cc: Optional[torch.Tensor] = None

        for idx in range(self.num_layers):
            want_w = bool(compute_attn and (idx == self.num_layers - 1))
            u_cc_next, w_cc = self.layers_cc_to_mlo[idx](
                tgt=u_cc,
                memory=k_mlo,
                pos_tgt=pos_cc,
                pos_mem=eff_pos_mem_mlo,
                tgt_key_padding_mask=pad_mask_cc,
                memory_key_padding_mask=eff_pad_mem_mlo,
                need_weights=want_w,
            )
            u_mlo_next, w_mlo = self.layers_mlo_to_cc[idx](
                tgt=u_mlo,
                memory=k_cc,
                pos_tgt=pos_mlo,
                pos_mem=eff_pos_mem_cc,
                tgt_key_padding_mask=pad_mask_mlo,
                memory_key_padding_mask=eff_pad_mem_cc,
                need_weights=want_w,
            )
            u_cc, u_mlo = u_cc_next, u_mlo_next
            if same_q_mem:
                k_cc, k_mlo = u_cc, u_mlo
            if want_w:
                attn_cc_to_mlo = w_cc
                attn_mlo_to_cc = w_mlo

        # Pure additive gated cross-view residual preserving native 08d feature space
        out_cc = feat_cc + self.gamma_cc.view(1, 1, -1) * u_cc
        out_mlo = feat_mlo + self.gamma_mlo.view(1, 1, -1) * u_mlo

        return out_cc, out_mlo, {
            "attn_cc_to_mlo": attn_cc_to_mlo,
            "attn_mlo_to_cc": attn_mlo_to_cc,
        }
