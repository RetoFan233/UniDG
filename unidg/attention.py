"""
Custom Attention Mechanisms for Weighted Mask Attention

Supports:
1. Mask region weighted attention (basic)
2. Adaptive head attention with per-head importance weighting
"""

from typing import Optional

import torch
from diffusers.models.attention_processor import Attention, F


def custom_attn_forward(
    attn: Attention,
    hidden_states: torch.FloatTensor,
    encoder_hidden_states: torch.FloatTensor = None,
    attention_mask: Optional[torch.FloatTensor] = None,
    image_rotary_emb: Optional[torch.Tensor] = None,
    mask_region_indices: Optional[torch.Tensor] = None,
    mask_attention_weight: float = 2.0,
) -> torch.FloatTensor:
    """
    Custom attention forward with mask region weighting.

    Args:
        attn: Attention module
        hidden_states: hidden states
        encoder_hidden_states: encoder hidden states
        attention_mask: attention mask
        image_rotary_emb: rotary position embedding
        mask_region_indices: [B, seq_len] boolean tensor, True = mask region
        mask_attention_weight: multiplier for attention weights on mask region
    """
    batch_size, _, _ = (
        hidden_states.shape
        if encoder_hidden_states is None
        else encoder_hidden_states.shape
    )

    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    inner_dim = key.shape[-1]
    head_dim = inner_dim // attn.heads

    query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)

    if encoder_hidden_states is not None:
        encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
        encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
        encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

        encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)

        if attn.norm_added_q is not None:
            encoder_hidden_states_query_proj = attn.norm_added_q(
                encoder_hidden_states_query_proj
            )
        if attn.norm_added_k is not None:
            encoder_hidden_states_key_proj = attn.norm_added_k(
                encoder_hidden_states_key_proj
            )

        query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
        key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
        value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)

    if image_rotary_emb is not None:
        from diffusers.models.embeddings import apply_rotary_emb
        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)

    # Build attention bias for mask region weighting
    if mask_region_indices is not None and attention_mask is None:
        seq_len = query.shape[2]

        image_mask = mask_region_indices[0]
        image_seq_len = image_mask.shape[0]
        text_seq_len = seq_len - image_seq_len

        full_mask = torch.zeros(seq_len, dtype=torch.bool, device=query.device)
        full_mask[text_seq_len:] = image_mask

        attention_bias = torch.zeros(
            batch_size, 1, seq_len, seq_len,
            device=query.device, dtype=query.dtype
        )

        attention_bias[:, :, :, full_mask] = torch.log(
            torch.tensor(mask_attention_weight, device=query.device, dtype=query.dtype)
        )

        attention_mask = attention_bias

    hidden_states = F.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False, attn_mask=attention_mask
    )
    hidden_states = hidden_states.transpose(1, 2).reshape(
        batch_size, -1, attn.heads * head_dim
    )
    hidden_states = hidden_states.to(query.dtype)

    if encoder_hidden_states is not None:
        encoder_hidden_states, hidden_states = (
            hidden_states[:, : encoder_hidden_states.shape[1]],
            hidden_states[:, encoder_hidden_states.shape[1] :],
        )
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        return (hidden_states, encoder_hidden_states)
    else:
        return hidden_states


def custom_attn_adaptive_head_forward(
    attn: Attention,
    hidden_states: torch.FloatTensor,
    encoder_hidden_states: torch.FloatTensor = None,
    attention_mask: Optional[torch.FloatTensor] = None,
    image_rotary_emb: Optional[torch.Tensor] = None,
    mask_region_indices: Optional[torch.Tensor] = None,
    mask_attention_weight: float = 2.0,
    adaptive_head_strength: float = 0.5,
) -> torch.FloatTensor:
    """
    Adaptive head attention forward with per-head importance weighting.

    Computes cross-modal similarity per attention head to determine which
    heads are most relevant for the mask region, then applies per-head
    log-space bias accordingly.
    """
    batch_size, _, _ = (
        hidden_states.shape
        if encoder_hidden_states is None
        else encoder_hidden_states.shape
    )

    query = attn.to_q(hidden_states)
    key = attn.to_k(hidden_states)
    value = attn.to_v(hidden_states)

    inner_dim = key.shape[-1]
    head_dim = inner_dim // attn.heads

    query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
    value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

    if attn.norm_q is not None:
        query = attn.norm_q(query)
    if attn.norm_k is not None:
        key = attn.norm_k(key)

    encoder_query_for_adaptive = None
    hidden_key_for_adaptive = None

    if encoder_hidden_states is not None:
        encoder_hidden_states_query_proj = attn.add_q_proj(encoder_hidden_states)
        encoder_hidden_states_key_proj = attn.add_k_proj(encoder_hidden_states)
        encoder_hidden_states_value_proj = attn.add_v_proj(encoder_hidden_states)

        encoder_hidden_states_query_proj = encoder_hidden_states_query_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_key_proj = encoder_hidden_states_key_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)
        encoder_hidden_states_value_proj = encoder_hidden_states_value_proj.view(
            batch_size, -1, attn.heads, head_dim
        ).transpose(1, 2)

        if attn.norm_added_q is not None:
            encoder_hidden_states_query_proj = attn.norm_added_q(
                encoder_hidden_states_query_proj
            )
        if attn.norm_added_k is not None:
            encoder_hidden_states_key_proj = attn.norm_added_k(
                encoder_hidden_states_key_proj
            )

        encoder_query_for_adaptive = encoder_hidden_states_query_proj
        hidden_key_for_adaptive = key

        query = torch.cat([encoder_hidden_states_query_proj, query], dim=2)
        key = torch.cat([encoder_hidden_states_key_proj, key], dim=2)
        value = torch.cat([encoder_hidden_states_value_proj, value], dim=2)

    if image_rotary_emb is not None:
        from diffusers.models.embeddings import apply_rotary_emb
        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)

    # Compute adaptive per-head attention bias
    adaptive_head_bias = None
    if (encoder_query_for_adaptive is not None and
        hidden_key_for_adaptive is not None and
        mask_region_indices is not None and
        adaptive_head_strength > 0):

        with torch.no_grad():
            scale = 1.0 / (head_dim ** 0.5)
            cross_sim = torch.matmul(
                encoder_query_for_adaptive,
                hidden_key_for_adaptive.transpose(-2, -1)
            ) * scale

            image_mask = mask_region_indices[0]
            mask_expanded = image_mask.view(1, 1, 1, -1)
            masked_sim = cross_sim * mask_expanded.to(cross_sim.dtype)

            mask_count = mask_expanded.sum() + 1e-8
            head_scores = masked_sim.sum(dim=[2, 3]) / mask_count

            temperature = 2.0
            head_weights = torch.softmax(head_scores / temperature, dim=1)

            mean_weight = 1.0 / attn.heads
            relative_weights = head_weights / mean_weight
            log_weights = torch.log(relative_weights.clamp(min=1e-8))
            log_weights = log_weights * adaptive_head_strength

            adaptive_head_bias = log_weights.view(batch_size, attn.heads, 1, 1).to(query.dtype)

    # Build full attention mask
    if mask_region_indices is not None or adaptive_head_bias is not None:
        seq_len = query.shape[2]

        if attention_mask is None:
            attention_bias = torch.zeros(
                batch_size, attn.heads, seq_len, seq_len,
                device=query.device, dtype=query.dtype
            )
        else:
            attention_bias = attention_mask.clone()
            if attention_bias.shape[1] == 1:
                attention_bias = attention_bias.expand(-1, attn.heads, -1, -1)

        if mask_region_indices is not None:
            image_mask = mask_region_indices[0]
            image_seq_len = image_mask.shape[0]
            text_seq_len = seq_len - image_seq_len

            full_mask = torch.zeros(seq_len, dtype=torch.bool, device=query.device)
            full_mask[text_seq_len:] = image_mask

            attention_bias[:, :, :, full_mask] += torch.log(
                torch.tensor(mask_attention_weight, device=query.device, dtype=query.dtype)
            )

        if adaptive_head_bias is not None:
            attention_bias = attention_bias + adaptive_head_bias

        attention_mask = attention_bias

    hidden_states = F.scaled_dot_product_attention(
        query, key, value, dropout_p=0.0, is_causal=False, attn_mask=attention_mask
    )
    hidden_states = hidden_states.transpose(1, 2).reshape(
        batch_size, -1, attn.heads * head_dim
    )
    hidden_states = hidden_states.to(query.dtype)

    if encoder_hidden_states is not None:
        encoder_hidden_states, hidden_states = (
            hidden_states[:, : encoder_hidden_states.shape[1]],
            hidden_states[:, encoder_hidden_states.shape[1] :],
        )
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        return (hidden_states, encoder_hidden_states)
    else:
        return hidden_states
