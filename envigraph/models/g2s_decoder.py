"""
enviGraph Decoder with Relative Positional Encoding.

Implements Transformer-XL style relative positional embeddings for the decoder,
following the same formulation as the encoder's AttnEncoderXL but adapted for
sequence-based (rather than graph-based) distances.

The decoder uses:
- Self-attention with relative positional encoding (causal mask)
- Standard cross-attention to encoder outputs (no relative PE)
- Pre-LN architecture for stability
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


def generate_relative_positions(length: int, max_rel_pos: int, device: torch.device) -> torch.Tensor:
    """
    Generate sequence-based relative position matrix.

    Computes distance[i,j] = j - i (how far j is from i in the sequence).
    Clips to [-max_rel_pos, +max_rel_pos] and shifts to non-negative indices
    for embedding lookup: [0, 2*max_rel_pos].
    """
    positions = torch.arange(length, device=device)
    distances = positions.unsqueeze(0) - positions.unsqueeze(1)
    distances = torch.clamp(distances, -max_rel_pos, max_rel_pos)
    distances = distances + max_rel_pos
    return distances


def get_sin_encodings(num_positions: int, model_dim: int) -> torch.Tensor:
    """Get sinusoidal positional encodings for relative positions."""
    pe = torch.zeros(num_positions + 1, model_dim)
    position = torch.arange(0, num_positions).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, model_dim, 2, dtype=torch.float) * -(math.log(10000.0) / model_dim)
    )
    pe[:-1, 0::2] = torch.sin(position.float() * div_term)
    pe[:-1, 1::2] = torch.cos(position.float() * div_term)
    return pe


class MultiHeadedRelAttentionDecoder(nn.Module):
    """
    Multi-headed self-attention with relative positional encoding for decoder.

    Implements Transformer-XL formulation: (Q+u)K^T + (Q+v)R^T
    where u and v are content and position biases, R is relative position embedding.
    """

    def __init__(
        self,
        head_count: int,
        model_dim: int,
        dropout: float,
        max_rel_pos: int,
        rel_pos_type: str = "emb_only",
        u: Optional[nn.Parameter] = None,
        v: Optional[nn.Parameter] = None,
    ):
        super().__init__()
        assert model_dim % head_count == 0

        self.dim_per_head = model_dim // head_count
        self.model_dim = model_dim
        self.head_count = head_count
        self.max_rel_pos = max_rel_pos

        self.linear_query = nn.Linear(model_dim, model_dim)
        self.linear_keys = nn.Linear(model_dim, model_dim)
        self.linear_values = nn.Linear(model_dim, model_dim)
        self.final_linear = nn.Linear(model_dim, model_dim)

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        num_rel_positions = 2 * max_rel_pos + 1

        if rel_pos_type == "enc_only":
            self.relative_pe = nn.Embedding.from_pretrained(
                embeddings=get_sin_encodings(num_rel_positions, model_dim),
                freeze=True,
                padding_idx=num_rel_positions,
            )
        elif rel_pos_type == "emb_only":
            self.relative_pe = nn.Embedding(
                num_rel_positions + 1,
                model_dim,
                padding_idx=num_rel_positions,
            )
        else:
            self.relative_pe = None

        if u is not None:
            self.u = u
        else:
            self.u = nn.Parameter(torch.randn(model_dim), requires_grad=True)

        if v is not None:
            self.v = v
        else:
            self.v = nn.Parameter(torch.randn(model_dim), requires_grad=True)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        rel_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = query.size(0)
        query_len = query.size(1)
        key_len = key.size(1)

        def shape(x):
            return x.view(batch_size, -1, self.head_count, self.dim_per_head).transpose(1, 2)

        def unshape(x):
            return x.transpose(1, 2).contiguous().view(batch_size, -1, self.model_dim)

        q = shape(self.linear_query(query))
        k = shape(self.linear_keys(key))
        v = shape(self.linear_values(value))

        q = q / math.sqrt(self.dim_per_head)

        if self.relative_pe is None or rel_positions is None:
            scores = torch.matmul(q, k.transpose(-2, -1))
        else:
            u = self.u.view(1, self.head_count, 1, self.dim_per_head)
            content_scores = torch.matmul(q + u, k.transpose(-2, -1))

            rel_emb = self.relative_pe(rel_positions)
            rel_emb = rel_emb.view(1, query_len, key_len, self.head_count, self.dim_per_head)
            rel_emb_t = rel_emb.permute(0, 3, 1, 4, 2)

            v_bias = self.v.view(1, self.head_count, 1, 1, self.dim_per_head)
            q_expanded = q.unsqueeze(-2)
            position_scores = torch.matmul(q_expanded + v_bias, rel_emb_t).squeeze(-2)

            scores = content_scores + position_scores

        if mask is not None:
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(mask, float("-inf"))

        attn = self.softmax(scores)
        attn = self.dropout(attn)

        context = torch.matmul(attn, v)
        output = unshape(context)
        output = self.final_linear(output)

        return output, attn


class TransformerDecoderLayerXL(nn.Module):
    """Single Transformer decoder layer with relative positional encoding (pre-LN)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        max_rel_pos: int,
        rel_pos_type: str = "emb_only",
        u: Optional[nn.Parameter] = None,
        v: Optional[nn.Parameter] = None,
    ):
        super().__init__()

        self.self_attn = MultiHeadedRelAttentionDecoder(
            head_count=n_heads,
            model_dim=d_model,
            dropout=dropout,
            max_rel_pos=max_rel_pos,
            rel_pos_type=rel_pos_type,
            u=u,
            v=v,
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

        self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
        self.norm3 = nn.LayerNorm(d_model, eps=1e-6)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
        rel_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self_attn_mask = self._combine_masks(
            tgt_mask, tgt_key_padding_mask, tgt.size(1), tgt.device
        )

        tgt_norm = self.norm1(tgt)
        self_attn_out, _ = self.self_attn(
            tgt_norm,
            tgt_norm,
            tgt_norm,
            mask=self_attn_mask,
            rel_positions=rel_positions,
        )
        tgt = tgt + self.dropout(self_attn_out)

        tgt_norm = self.norm2(tgt)
        cross_attn_out, _ = self.cross_attn(
            tgt_norm,
            memory,
            memory,
            key_padding_mask=memory_key_padding_mask,
            need_weights=False,
        )
        tgt = tgt + self.dropout(cross_attn_out)

        tgt_norm = self.norm3(tgt)
        ff_out = self.feed_forward(tgt_norm)
        tgt = tgt + ff_out

        return tgt

    def _combine_masks(
        self,
        causal_mask: Optional[torch.Tensor],
        padding_mask: Optional[torch.Tensor],
        seq_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        batch_size = padding_mask.size(0) if padding_mask is not None else 1

        if causal_mask is not None:
            combined = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            combined = torch.zeros(batch_size, seq_len, seq_len, dtype=torch.bool, device=device)

        if padding_mask is not None:
            padding_expanded = padding_mask.unsqueeze(1).expand(-1, seq_len, -1)
            combined = combined | padding_expanded

        return combined


class TransformerDecoderXL(nn.Module):
    """Transformer decoder stack with relative positional encoding."""

    def __init__(
        self,
        num_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float,
        max_rel_pos: int = 4,
        rel_pos_type: str = "emb_only",
    ):
        super().__init__()

        self.num_layers = num_layers
        self.d_model = d_model
        self.max_rel_pos = max_rel_pos

        self.u = nn.Parameter(torch.randn(d_model), requires_grad=True)
        self.v = nn.Parameter(torch.randn(d_model), requires_grad=True)

        self.layers = nn.ModuleList(
            [
                TransformerDecoderLayerXL(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    max_rel_pos=max_rel_pos,
                    rel_pos_type=rel_pos_type,
                    u=self.u,
                    v=self.v,
                )
                for _ in range(num_layers)
            ]
        )

        self.norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        tgt_key_padding_mask: Optional[torch.Tensor] = None,
        memory_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        tgt_len = tgt.size(1)
        rel_positions = generate_relative_positions(tgt_len, self.max_rel_pos, tgt.device)

        if tgt_mask is None:
            tgt_mask = self._generate_causal_mask(tgt_len, tgt.device)

        output = tgt
        for layer in self.layers:
            output = layer(
                output,
                memory,
                tgt_mask=tgt_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask,
                rel_positions=rel_positions,
            )

        output = self.norm(output)
        return output

    def _generate_causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        """Generate causal (upper triangular) mask for autoregressive decoding."""
        return torch.triu(torch.ones(size, size, dtype=torch.bool, device=device), diagonal=1)
