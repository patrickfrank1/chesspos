from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import torch
import torch.nn.functional as F
from torch import nn

from src.dataset.token_stream import (
    CLS,
    EMPTY,
    MASK,
    N_SLOTS,
    PAD,
    SEGMENT_LEN,
    SEP,
    TURN_WHITE,
    VOCAB_SIZE,
    resolve_max_segments,
)
from src.modeling.masking import IGNORE_INDEX
from src.modeling.varlen import (
    cu_seqlens,
    flatten_valid,
    group_cu_seqlens,
    scatter_valid,
    varlen_attention,
)
from src.training.aux_heads import AuxiliaryHeads

IGNORE_TOKENS = (CLS, SEP, MASK)
STRUCTURAL_SLOT = SEGMENT_LEN


def slot_indices(tokens: torch.Tensor, segment_ids: torch.Tensor) -> torch.Tensor:
    """Map every token to its slot within the segment's fixed content layout.

    Content tokens are indexed by their offset inside the 67-token block
    (squares 0-63, turn 64, castle 65, en-passant 66); structural tokens
    (CLS/SEP) and padding map to ``STRUCTURAL_SLOT``. Without this index the
    trunk's attention is permutation-equivariant over each segment, so a fully
    masked board would receive one identical prediction for every square.
    """
    positions = torch.arange(tokens.shape[1], device=tokens.device)
    is_group_start = torch.ones_like(segment_ids, dtype=torch.bool)
    is_group_start[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
    group_start = torch.cummax(
        torch.where(
            is_group_start,
            positions.unsqueeze(0).expand_as(segment_ids),
            torch.zeros_like(segment_ids),
        ),
        dim=1,
    ).values
    offset = positions.unsqueeze(0) - group_start
    structural = (tokens == CLS) | (tokens == SEP) | (tokens == PAD)
    content = (offset - 1).clamp(0, SEGMENT_LEN - 1)
    return torch.where(structural, STRUCTURAL_SLOT, content)


def content_isolation_mask(
    tokens: torch.Tensor,
    segment_ids: torch.Tensor,
    padding_mask: torch.Tensor,
) -> torch.Tensor:
    """Block content queries from attending to state or other segments.

    The mask is ``[batch, 1, query, key]``. State/CLS/SEP queries may attend to
    the whole segment; content queries may only attend to square tokens in the
    same segment. This makes content embeddings exactly invariant to the turn,
    castling, and en-passant tokens.
    """
    content = (tokens >= EMPTY) & (tokens < TURN_WHITE)
    same_segment = segment_ids[:, :, None] == segment_ids[:, None, :]
    allowed = padding_mask.bool()[:, None, :] & same_segment
    content_keys = content[:, None, :] & same_segment & padding_mask.bool()[:, None, :]
    allowed = torch.where(content[:, :, None], content_keys, allowed)
    return allowed[:, None, :, :]


@dataclass
class TransformerConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 512
    n_heads: int = 16
    n_layers: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    max_seq_len: int = 2048
    max_segments: int | None = None
    content_pooling: bool = True
    aux_heads: bool = False
    phase_classes: int = 3

    def __post_init__(self) -> None:
        self.max_segments = resolve_max_segments(self.max_seq_len, self.max_segments)
        return

    @property
    def n_segments(self) -> int:
        """Segment capacity, resolved from ``max_seq_len`` in ``__post_init__``."""
        if self.max_segments is None:
            raise ValueError("max_segments was not resolved")
        return self.max_segments


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.dropout = config.dropout
        self.ln_attn = nn.LayerNorm(config.d_model)
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.attn_out = nn.Linear(config.d_model, config.d_model)
        self.ln_ffn = nn.LayerNorm(config.d_model)
        self.fc_in = nn.Linear(config.d_model, config.d_ff)
        self.fc_out = nn.Linear(config.d_ff, config.d_model)
        return

    def forward(
        self, x: torch.Tensor, cu: torch.Tensor, max_seqlen: int
    ) -> torch.Tensor:
        """Run the block over flat valid tokens ``[T, d_model]``.

        ``cu`` delimits each row's valid run so attention never crosses rows;
        see :mod:`src.modeling.varlen`.
        """
        d_model = x.shape[-1]
        h = self.ln_attn(x)
        qkv = self.qkv(h).view(-1, 3, self.n_heads, d_model // self.n_heads)
        q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
        attended = varlen_attention(
            q,
            k,
            v,
            cu,
            max_seqlen,
            dropout_p=self.dropout if self.training else 0.0,
        )
        x = x + self.attn_out(attended.reshape(x.shape[0], d_model))
        x = x + self.fc_out(F.gelu(self.fc_in(self.ln_ffn(x))))
        return x

    def forward_padded(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the block with a dense attention mask (reference path).

        This materializes ``[batch, heads, seq, seq]`` attention scores, so it
        is used only to validate the flash-compatible varlen implementation.
        ``attn_mask`` may additionally restrict which keys each query sees.
        """
        batch, seq_len, d_model = x.shape
        h = self.ln_attn(x)
        qkv = self.qkv(h).view(batch, seq_len, 3, self.n_heads, d_model // self.n_heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if attn_mask is None:
            attn_mask = padding_mask[:, None, None, :]
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, seq_len, d_model)
        x = x + self.attn_out(attended)
        x = x + self.fc_out(F.gelu(self.fc_in(self.ln_ffn(x))))
        return x

    def forward_isolated(
        self,
        x: torch.Tensor,
        content_mask: torch.Tensor,
        state_mask: torch.Tensor,
        cu_content: torch.Tensor,
        max_content: int,
        cu_full: torch.Tensor,
        max_full: int,
        cu_state: torch.Tensor,
        max_state: int,
    ) -> torch.Tensor:
        """Run one layer on valid tokens with flash-compatible isolation.

        ``x`` is the flattened valid-token stream. Content queries attend only
        content keys from the same segment; state, CLS and SEP queries attend
        the whole segment. Both groups use variable-length attention, so no
        dense S x S mask is materialized.
        """
        tokens, d_model = x.shape
        head_dim = d_model // self.n_heads
        h = self.ln_attn(x)
        qkv = self.qkv(h).view(tokens, 3, self.n_heads, head_dim)
        q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)

        content_index = content_mask.unsqueeze(-1).unsqueeze(-1)
        content_q = torch.masked_select(q, content_index).view(
            -1, self.n_heads, head_dim
        )
        content_k = torch.masked_select(k, content_index).view(
            -1, self.n_heads, head_dim
        )
        content_v = torch.masked_select(v, content_index).view(
            -1, self.n_heads, head_dim
        )
        content = varlen_attention(
            content_q,
            content_k,
            content_v,
            cu_content,
            max_content,
            dropout_p=self.dropout if self.training else 0.0,
        )

        state_index = state_mask.unsqueeze(-1).unsqueeze(-1)
        state_q = torch.masked_select(q, state_index).view(-1, self.n_heads, head_dim)
        state = varlen_attention(
            state_q,
            k,
            v,
            cu_state,
            max_state,
            dropout_p=self.dropout if self.training else 0.0,
            cu_seqlens_k=cu_full,
            max_seqlen_k=max_full,
        )

        attended = content.new_zeros((tokens, d_model))
        attended = attended.masked_scatter(
            content_mask.unsqueeze(-1), content.reshape(-1, d_model)
        )
        attended = attended.masked_scatter(
            state_mask.unsqueeze(-1), state.reshape(-1, d_model)
        )
        x = x + self.attn_out(attended)
        x = x + self.fc_out(F.gelu(self.fc_in(self.ln_ffn(x))))
        return x


class MaskedStreamTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.segment_embedding = nn.Embedding(config.n_segments + 1, config.d_model)
        self.slot_embedding = nn.Embedding(SEGMENT_LEN + 1, config.d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.ln_final = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab_size)
        self.aux_heads = (
            AuxiliaryHeads(config.d_model, config.phase_classes)
            if config.aux_heads
            else None
        )
        return

    def forward(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        hidden = self._trunk(tokens, segment_ids, padding_mask)
        if targets is None:
            return {"logits": self.head(hidden), "hidden_states": hidden}
        return {
            "loss": self._loss(hidden, targets, weights),
            "hidden_states": hidden,
        }

    def _trunk(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = (
            self.token_embedding(tokens)
            + self.segment_embedding(segment_ids)
            + self.slot_embedding(slot_indices(tokens, segment_ids))
        )
        cu, max_seqlen = cu_seqlens(padding_mask)
        flat = flatten_valid(x, padding_mask)
        for block in self.blocks:
            flat = block(flat, cu, max_seqlen)
        return scatter_valid(self.ln_final(flat), padding_mask)

    def _trunk_isolated(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Content-isolated trunk using segment-grouped varlen attention.

        Only valid tokens enter the transformer blocks; padding is scattered
        back after the final layer for the pooling helpers.
        """
        valid = padding_mask.bool()
        x = (
            self.token_embedding(tokens)
            + self.segment_embedding(segment_ids)
            + self.slot_embedding(slot_indices(tokens, segment_ids))
        )
        x = flatten_valid(x, valid)
        content_mask = valid & (tokens >= EMPTY) & (tokens < TURN_WHITE)
        state_mask = valid & ~content_mask
        num_groups = self.config.n_segments + 1
        max_content = N_SLOTS
        max_full = SEGMENT_LEN + 1
        cu_content, max_content = group_cu_seqlens(
            content_mask,
            segment_ids,
            num_groups,
            max_len_hint=max_content,
        )
        cu_state, max_state = group_cu_seqlens(
            state_mask,
            segment_ids,
            num_groups,
            max_len_hint=max_full,
        )
        cu_full, max_full = group_cu_seqlens(
            valid,
            segment_ids,
            num_groups,
            max_len_hint=max_full,
        )
        content_flat = torch.masked_select(content_mask, valid)
        state_flat = torch.masked_select(state_mask, valid)
        for block in self.blocks:
            typed_block = cast(TransformerBlock, block)
            x = typed_block.forward_isolated(
                x,
                content_flat,
                state_flat,
                cu_content,
                max_content,
                cu_full,
                max_full,
                cu_state,
                max_state,
            )
        return scatter_valid(self.ln_final(x), valid)

    def content_hidden_states(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return final hidden states from the content-isolated trunk.

        This is the per-token representation used by the retrieval content
        pool. Applying the vocabulary head to these states at visible content
        positions gives the practical-alternative identity loss.
        """
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        return self._trunk_isolated(tokens, segment_ids, padding_mask)

    def _loss(
        self,
        hidden: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Supervised loss computed only at positions with targets.

        The vocabulary head runs solely on supervised rows (masked tokens);
        ignored positions (unmasked tokens, CLS/SEP, padding) never reach the
        head or the cross-entropy.
        """
        valid = targets.ne(IGNORE_INDEX)
        if not valid.any():
            return hidden.new_zeros(())
        flat_hidden = hidden[valid]
        logits = self.head(flat_hidden)
        per_token = F.cross_entropy(logits, targets[valid], reduction="none")
        if weights is not None:
            w = weights[valid].to(per_token.dtype)
            total = w.sum()
            if total > 0:
                return (per_token * w).sum() / total
        return per_token.mean()

    def encode(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return per-segment mean embeddings with gradients enabled."""
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        hidden = self._trunk(tokens, segment_ids, padding_mask)
        return self.pool_hidden(hidden, tokens, segment_ids, padding_mask)

    def encode_content(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool only square tokens (empty squares and pieces)."""
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        hidden = self._trunk_isolated(tokens, segment_ids, padding_mask)
        return self.pool_content(hidden, tokens, segment_ids, padding_mask)

    def encode_state(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool only turn/castling/en-passant tokens.

        State queries see every token in their segment. They use the same
        content-isolated trunk as :meth:`encode_views`, so state embeddings
        stay consistent between training and standalone evaluation while
        content queries cannot read state tokens.
        """
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        hidden = self._trunk_isolated(tokens, segment_ids, padding_mask)
        return self.pool_state(hidden, tokens, segment_ids, padding_mask)

    def encode_views(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute content and state pools from a single trunk pass."""
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        hidden = self._trunk_isolated(tokens, segment_ids, padding_mask)
        content, segment_mask = self.pool_content(
            hidden, tokens, segment_ids, padding_mask
        )
        state, _ = self.pool_state(hidden, tokens, segment_ids, padding_mask)
        return content, state, segment_mask

    def token_states(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
        isolated: bool = False,
    ) -> torch.Tensor:
        """Return final per-token hidden states, optionally content-isolated."""
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        if isolated:
            return self._trunk_isolated(tokens, segment_ids, padding_mask)
        return self._trunk(tokens, segment_ids, padding_mask)

    @torch.no_grad()
    def embed(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.config.content_pooling:
            return self.encode_content(tokens, segment_ids, padding_mask)
        return self.encode(tokens, segment_ids, padding_mask)

    def content_segment_mask(
        self,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return which segments contain at least one content token."""
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        valid = padding_mask & (tokens >= EMPTY) & (tokens < TURN_WHITE)
        valid = valid & segment_ids.lt(self.config.n_segments)
        batch = tokens.shape[0]
        n_segments = self.config.n_segments
        counts = torch.zeros(
            batch, n_segments, device=tokens.device, dtype=torch.float32
        )
        index = segment_ids.clamp(0, n_segments - 1)
        counts.scatter_add_(1, index, valid.to(counts.dtype))
        return counts > 0

    def _pool(
        self,
        hidden: torch.Tensor,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None,
        token_filter: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if padding_mask is None:
            padding_mask = tokens.ne(0)
        valid = padding_mask
        for token in IGNORE_TOKENS:
            valid = valid & tokens.ne(token)
        if token_filter is not None:
            valid = valid & token_filter
        valid = valid & segment_ids.lt(self.config.n_segments)

        batch, _, d_model = hidden.shape
        n_segments = self.config.n_segments
        sums = torch.zeros(batch, n_segments, d_model, device=hidden.device)
        counts = torch.zeros(batch, n_segments, device=hidden.device)
        index = segment_ids.clamp(0, n_segments - 1)
        sums.scatter_add_(
            1,
            index.unsqueeze(-1).expand_as(hidden),
            hidden.masked_fill(~valid.unsqueeze(-1), 0.0),
        )
        counts.scatter_add_(1, index, valid.to(counts.dtype))
        pooled = sums / counts.clamp_min(1.0).unsqueeze(-1)
        segment_mask = counts > 0
        return pooled, segment_mask

    def pool_hidden(
        self,
        hidden: torch.Tensor,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Mean-pool hidden states per segment, ignoring structural/mask tokens."""
        return self._pool(hidden, tokens, segment_ids, padding_mask, None)

    def pool_content(
        self,
        hidden: torch.Tensor,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_filter = (tokens >= EMPTY) & (tokens < TURN_WHITE)
        return self._pool(hidden, tokens, segment_ids, padding_mask, token_filter)

    def pool_state(
        self,
        hidden: torch.Tensor,
        tokens: torch.Tensor,
        segment_ids: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        token_filter = (tokens >= TURN_WHITE) & (tokens < VOCAB_SIZE)
        return self._pool(hidden, tokens, segment_ids, padding_mask, token_filter)
