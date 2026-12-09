"""
Graph2SMILES Encoder Components (D-GAT-GRU and AttnEncoderXL).

Adapted from Graph2SMILES (Tu & Coley, 2022, Journal of Chemical Information
and Modeling, 62(15), 3503-3513; https://github.com/coleygroup/Graph2SMILES).

MIT License

Copyright (c) 2021 coleygroup

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import math
from typing import Tuple

import torch
import torch.nn as nn


def index_select_ND(source: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    """
    Select values from source tensor along dimension dim using indices in index tensor.
    Similar to torch.index_select but works with N-dimensional indices.
    """
    index_size = index.size()
    suffix_dim = source.size()[1:]
    final_size = index_size + suffix_dim
    target = source.index_select(dim, index.view(-1))
    return target.view(final_size)


class DGATGRU(nn.Module):
    """GRU Message Passing layer with attention."""

    def __init__(self, input_size: int, h_size: int, depth: int, n_heads: int, dropout: float, attn_dropout: float):
        super().__init__()
        self.input_size = input_size
        self.h_size = h_size
        self.depth = depth
        self.head_count = n_heads
        self.dim_per_head = h_size // n_heads

        # GRU components
        self.W_z = nn.Linear(input_size + h_size, h_size)
        self.W_r = nn.Linear(input_size, h_size, bias=False)
        self.U_r = nn.Linear(h_size, h_size)
        self.W_h = nn.Linear(input_size + h_size, h_size)

        # Attention components
        self.leaky_relu = nn.LeakyReLU()
        self.attn_alpha = nn.Parameter(
            torch.Tensor(1, 1, n_heads, 2 * self.dim_per_head), requires_grad=True
        )
        self.attn_bias = nn.Parameter(
            torch.Tensor(1, 1, n_heads), requires_grad=True
        )
        self.attn_W_q = nn.Linear(input_size, h_size, bias=True)
        self.attn_W_k = nn.Linear(h_size, h_size, bias=True)
        self.attn_W_v = nn.Linear(h_size, h_size, bias=True)

        self.softmax = nn.Softmax(dim=1)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attn_dropout)

        self._init_params()

    def _init_params(self):
        nn.init.xavier_uniform_(self.attn_alpha)
        nn.init.zeros_(self.attn_bias)

    def GRU(self, x: torch.Tensor, h_nei: torch.Tensor) -> torch.Tensor:
        """GRU with attention-based aggregation."""
        n_node, max_nn, h_size = h_nei.size()
        head_count = self.head_count
        dim_per_head = self.dim_per_head

        # Attention
        q = self.attn_W_q(x).unsqueeze(1).repeat(1, max_nn, 1)
        q = q.reshape(n_node, max_nn, head_count, dim_per_head)

        k = self.attn_W_k(h_nei).reshape(n_node, max_nn, head_count, dim_per_head)
        v = self.attn_W_v(h_nei).reshape(n_node, max_nn, head_count, dim_per_head)

        qk = torch.cat([q, k], dim=-1)
        qk = self.leaky_relu(qk)

        attn_score = qk * self.attn_alpha
        attn_score = torch.sum(attn_score, dim=-1) + self.attn_bias

        attn_mask = (h_nei.sum(dim=2) == 0).unsqueeze(2)
        attn_score = attn_score.masked_fill(attn_mask, -1e18)

        attn_weight = self.softmax(attn_score).unsqueeze(3)
        attn_context = (attn_weight * v).reshape(n_node, max_nn, h_size)
        sum_h = attn_context.sum(dim=1)

        # GRU
        z_input = torch.cat([x, sum_h], dim=1)
        z = torch.sigmoid(self.W_z(z_input))

        r_1 = self.W_r(x)
        r_2 = self.U_r(sum_h)
        r = torch.sigmoid(r_1 + r_2)

        sum_gated_h = r * sum_h
        h_input = torch.cat([x, sum_gated_h], dim=1)
        pre_h = torch.tanh(self.W_h(h_input))
        new_h = (1.0 - z) * sum_h + z * pre_h

        return new_h

    def forward(self, fmess: torch.Tensor, bgraph: torch.Tensor) -> torch.Tensor:
        """Forward pass of the RNN."""
        h = torch.zeros(fmess.size()[0], self.h_size, device=fmess.device)
        mask = torch.ones(h.size()[0], 1, device=h.device)
        mask[0, 0] = 0  # first message is padding

        for _ in range(self.depth):
            h_nei = index_select_ND(h, 0, bgraph)
            h = self.GRU(fmess, h_nei)
            h = h * mask
        return h


class DGATEncoder(nn.Module):
    """Directed Graph Attention encoder."""

    def __init__(self, input_size: int, node_fdim: int, h_size: int, depth: int, n_heads: int, dropout: float, attn_dropout: float):
        super().__init__()
        self.h_size = h_size
        self.depth = depth
        self.input_size = input_size
        self.node_fdim = node_fdim
        self.head_count = n_heads
        self.dim_per_head = h_size // n_heads

        self.leaky_relu = nn.LeakyReLU()

        # Layers
        self.W_o = nn.Sequential(nn.Linear(node_fdim + h_size, h_size), nn.GELU())
        self.rnn = DGATGRU(input_size, h_size, depth, n_heads, dropout, attn_dropout)

        # Attention
        self.attn_alpha = nn.Parameter(
            torch.Tensor(1, 1, n_heads, 2 * self.dim_per_head), requires_grad=True
        )
        self.attn_bias = nn.Parameter(
            torch.Tensor(1, 1, n_heads), requires_grad=True
        )
        self.attn_W_q = nn.Linear(node_fdim, h_size, bias=True)
        self.attn_W_k = nn.Linear(h_size, h_size, bias=True)
        self.attn_W_v = nn.Linear(h_size, h_size, bias=True)

        self.softmax = nn.Softmax(dim=1)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(attn_dropout)

        self._init_params()

    def _init_params(self):
        nn.init.xavier_uniform_(self.attn_alpha)
        nn.init.zeros_(self.attn_bias)

    def forward(
        self,
        fnode: torch.Tensor,
        fmess: torch.Tensor,
        agraph: torch.Tensor,
        bgraph: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of the DGAT encoder."""
        h = self.rnn(fmess, bgraph)
        nei_message = index_select_ND(h, 0, agraph)

        # Attention-based aggregation
        n_node, max_nn, h_size = nei_message.size()
        head_count = self.head_count
        dim_per_head = self.dim_per_head

        q = self.attn_W_q(fnode).unsqueeze(1).repeat(1, max_nn, 1)
        q = q.reshape(n_node, max_nn, head_count, dim_per_head)

        k = self.attn_W_k(nei_message).reshape(n_node, max_nn, head_count, dim_per_head)
        v = self.attn_W_v(nei_message).reshape(n_node, max_nn, head_count, dim_per_head)

        qk = torch.cat([q, k], dim=-1)
        qk = self.leaky_relu(qk)

        attn_score = qk * self.attn_alpha
        attn_score = torch.sum(attn_score, dim=-1) + self.attn_bias

        attn_mask = (nei_message.sum(dim=2) == 0).unsqueeze(2)
        attn_score = attn_score.masked_fill(attn_mask, -1e18)

        attn_weight = self.softmax(attn_score).unsqueeze(3)
        attn_context = (attn_weight * v).reshape(n_node, max_nn, h_size)
        nei_message = attn_context.sum(dim=1)

        # Readout
        node_hiddens = torch.cat([fnode, nei_message], dim=1)
        node_hiddens = self.W_o(node_hiddens)

        if mask is None:
            mask = torch.ones(node_hiddens.size(0), 1, device=fnode.device)
            mask[0, 0] = 0  # first node is padding

        return node_hiddens * mask, h


class GraphFeatEncoder(nn.Module):
    """GraphFeat encoder that embeds molecule features."""

    def __init__(self, n_atom_feat: int, n_bond_feat: int, h_size: int, depth: int, n_heads: int, dropout: float, attn_dropout: float):
        super().__init__()
        self.n_atom_feat = n_atom_feat
        self.n_bond_feat = n_bond_feat

        self.mpn = DGATEncoder(
            input_size=n_atom_feat + n_bond_feat,
            node_fdim=n_atom_feat,
            h_size=h_size,
            depth=depth,
            n_heads=n_heads,
            dropout=dropout,
            attn_dropout=attn_dropout,
        )

    def forward(self, reaction_batch) -> Tuple[torch.Tensor, None]:
        """Forward pass of the graph encoder."""
        fnode = reaction_batch.fnode
        fmess = reaction_batch.fmess
        agraph = reaction_batch.agraph
        bgraph = reaction_batch.bgraph

        # Embed graph
        hnode = fnode.clone()
        fmess1 = hnode.index_select(index=fmess[:, 0].long(), dim=0)
        fmess2 = fmess[:, 2:].clone()
        hmess = torch.cat([fmess1, fmess2], dim=-1)

        # Encode
        hatom, _ = self.mpn(hnode, hmess, agraph, bgraph, mask=None)
        hmol = None

        return hatom, hmol


def get_sin_encodings(rel_pos_buckets, model_dim) -> torch.Tensor:
    """Get sinusoidal positional encodings."""
    pe = torch.zeros(rel_pos_buckets + 1, model_dim)
    position = torch.arange(0, rel_pos_buckets).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, model_dim, 2, dtype=torch.float) * -(math.log(10000.0) / model_dim)
    )
    pe[:-1, 0::2] = torch.sin(position.float() * div_term)
    pe[:-1, 1::2] = torch.cos(position.float() * div_term)
    return pe


class MultiHeadedRelAttention(nn.Module):
    """Multi-headed attention with relative positional encoding."""

    def __init__(
        self,
        head_count,
        model_dim,
        dropout,
        rel_pos_buckets,
        rel_pos_type="enc_only",
        u=None,
        v=None,
    ):
        super().__init__()
        assert model_dim % head_count == 0
        self.dim_per_head = model_dim // head_count
        self.model_dim = model_dim
        self.head_count = head_count

        self.linear_keys = nn.Linear(model_dim, model_dim)
        self.linear_values = nn.Linear(model_dim, model_dim)
        self.linear_query = nn.Linear(model_dim, model_dim)

        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)
        self.final_linear = nn.Linear(model_dim, model_dim)

        self.rel_pos_buckets = rel_pos_buckets

        if rel_pos_type == "enc_only":
            self.relative_pe = nn.Embedding.from_pretrained(
                embeddings=get_sin_encodings(rel_pos_buckets, model_dim),
                freeze=True,
                padding_idx=rel_pos_buckets,
            )
        elif rel_pos_type == "emb_only":
            self.relative_pe = nn.Embedding(
                rel_pos_buckets + 1,
                model_dim,
                padding_idx=rel_pos_buckets,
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

    def forward(self, inputs, mask, distances):
        """Forward pass with relative positional encoding."""
        batch_size = inputs.size(0)
        dim_per_head = self.dim_per_head
        head_count = self.head_count

        def shape(x):
            return x.view(batch_size, -1, head_count, dim_per_head).transpose(1, 2)

        def unshape(x):
            return x.transpose(1, 2).contiguous().view(batch_size, -1, head_count * dim_per_head)

        query = self.linear_query(inputs)
        key = self.linear_keys(inputs)
        value = self.linear_values(inputs)

        key = shape(key)
        value = shape(value)
        query = shape(query)

        key_len = key.size(2)
        query_len = query.size(2)

        query = query / math.sqrt(dim_per_head)

        if self.relative_pe is None:
            scores = torch.matmul(query, key.transpose(2, 3))
        else:
            # a + c
            u = self.u.reshape(1, head_count, 1, dim_per_head)
            a_c = torch.matmul(query + u, key.transpose(2, 3))

            rel_emb = self.relative_pe(distances)
            rel_emb = rel_emb.reshape(
                batch_size, query_len, key_len, head_count, dim_per_head
            )

            # b + d
            query = query.unsqueeze(-2)
            rel_emb_t = rel_emb.permute(0, 3, 1, 4, 2)

            v = self.v.reshape(1, head_count, 1, 1, dim_per_head)
            b_d = torch.matmul(query + v, rel_emb_t).squeeze(-2)

            scores = a_c + b_d

        scores = scores.float()

        mask = mask.unsqueeze(1)
        scores = scores.masked_fill(mask, -1e18)

        attn = self.softmax(scores)
        drop_attn = self.dropout(attn)

        context_original = torch.matmul(drop_attn, value)
        context = unshape(context_original)

        output = self.final_linear(context)
        attns = attn.view(batch_size, head_count, query_len, key_len)

        return output, attns


class SALayerXL(nn.Module):
    """Self-attention layer with relative positional encoding (pre-LN)."""

    def __init__(
        self,
        d_model,
        heads,
        d_ff,
        dropout,
        attention_dropout,
        rel_pos_buckets,
        u=None,
        v=None,
        rel_pos_type="enc_only",
    ):
        super().__init__()

        self.self_attn = MultiHeadedRelAttention(
            heads,
            d_model,
            dropout=attention_dropout,
            rel_pos_buckets=rel_pos_buckets,
            rel_pos_type=rel_pos_type,
            u=u,
            v=v,
        )
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.layer_norm_2 = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, mask, distances):
        input_norm = self.layer_norm(inputs)
        context, _ = self.self_attn(input_norm, mask=mask, distances=distances)
        out = self.dropout(context) + inputs

        ffn_input = self.layer_norm_2(out)
        ffn_out = self.feed_forward(ffn_input)
        return ffn_out + out


class AttnEncoderXL(nn.Module):
    """Transformer encoder with graph-distance relative positional encoding."""

    def __init__(
        self,
        num_layers,
        d_model,
        heads,
        d_ff,
        dropout,
        attention_dropout,
        rel_pos_buckets=11,
        rel_pos_type="emb_only",
    ):
        super().__init__()
        self.num_layers = num_layers
        self.d_model = d_model
        self.heads = heads
        self.d_ff = d_ff
        self.attention_dropout = attention_dropout
        self.rel_pos_buckets = rel_pos_buckets

        self.dropout = nn.Dropout(p=dropout)

        # Shared u and v bias parameters across all layers (Transformer-XL style)
        self.u = nn.Parameter(torch.randn(d_model), requires_grad=True)
        self.v = nn.Parameter(torch.randn(d_model), requires_grad=True)

        self.attention_layers = nn.ModuleList(
            [
                SALayerXL(
                    d_model,
                    heads,
                    d_ff,
                    dropout,
                    attention_dropout,
                    rel_pos_buckets,
                    u=self.u,
                    v=self.v,
                    rel_pos_type=rel_pos_type,
                )
                for _ in range(num_layers)
            ]
        )
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, src, lengths, distances):
        """Forward pass."""
        out = src.transpose(0, 1).contiguous()
        out = out * math.sqrt(self.d_model)
        out = self.dropout(out)

        max_len = src.size(0)
        mask = torch.arange(max_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        mask = mask.unsqueeze(1)

        for layer in self.attention_layers:
            out = layer(out, mask, distances)
        out = self.layer_norm(out)

        return out.transpose(0, 1).contiguous()
