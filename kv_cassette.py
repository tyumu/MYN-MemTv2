"""Native DynamicCache KV Cassette utilities for Gemma 4 12B (Path A / Issue #5).

Provides version-agnostic HuggingFace DynamicCache adapters (transformers 4.x & 5.x),
exact RoPE position-shift rotation for independently encoded cassettes, BOS-anchored
cassette slicing/concatenation (TurboRAG / KVLink style), Global-8-only sliding-window
prefix masking, and cassette footprint accounting.
"""

from __future__ import annotations

import copy
import inspect
from typing import Any

import torch

GLOBAL_LAYERS: tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)


def get_num_cache_layers(cache: Any) -> int:
    """Return number of layers stored in a DynamicCache (transformers 4.x or 5.x)."""
    if hasattr(cache, "layers"):
        return len(cache.layers)
    if hasattr(cache, "key_cache"):
        return len(cache.key_cache)
    return len(cache)


def get_cache_kv(cache: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (k, v) tensors for layer_idx from DynamicCache (4.x or 5.x)."""
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        return layer.keys, layer.values
    return cache.key_cache[layer_idx], cache.value_cache[layer_idx]


def set_cache_kv(
    cache: Any,
    layer_idx: int,
    k: torch.Tensor,
    v: torch.Tensor,
    total_seq_len: int | None = None,
) -> None:
    """Overwrite (k, v) tensors for layer_idx in DynamicCache (4.x or 5.x) and sync length metadata."""
    seq_len = int(k.shape[2]) if total_seq_len is None else int(total_seq_len)
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        sw = getattr(layer, "sliding_window", None)
        if isinstance(sw, int) and sw > 0 and k.shape[2] > sw:
            k = k[:, :, -sw:, :].contiguous()
            v = v[:, :, -sw:, :].contiguous()
        layer.keys = k
        layer.values = v
        if hasattr(layer, "cumulative_length"):
            layer.cumulative_length = seq_len
    else:
        cache.key_cache[layer_idx] = k
        cache.value_cache[layer_idx] = v
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = seq_len


def get_cache_seq_len(cache: Any, layer_idx: int = 0) -> int:
    """Return cumulative sequence length stored at layer_idx."""
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        if hasattr(layer, "cumulative_length") and layer.cumulative_length is not None:
            return int(layer.cumulative_length)
        return int(layer.keys.shape[2])
    k, _ = get_cache_kv(cache, layer_idx)
    return int(k.shape[2])


def clone_cache(cache: Any) -> Any:
    """Deep-clone a DynamicCache with cloned GPU/CPU tensors so generation does not mutate it."""
    new_cache = copy.copy(cache)
    n_layers = get_num_cache_layers(cache)
    if hasattr(cache, "layers"):
        new_layers = []
        for i in range(n_layers):
            layer_copy = copy.copy(cache.layers[i])
            if layer_copy.keys is not None:
                layer_copy.keys = layer_copy.keys.clone()
            if layer_copy.values is not None:
                layer_copy.values = layer_copy.values.clone()
            new_layers.append(layer_copy)
        new_cache.layers = new_layers
    elif hasattr(cache, "key_cache"):
        new_cache.key_cache = [t.clone() for t in cache.key_cache]
        new_cache.value_cache = [t.clone() for t in cache.value_cache]
    return new_cache


def slice_cache(cache: Any, start: int, end: int | None = None) -> Any:
    """Extract token slice [start:end] from every layer of a DynamicCache."""
    out = clone_cache(cache)
    n_layers = get_num_cache_layers(out)
    for i in range(n_layers):
        k, v = get_cache_kv(out, i)
        ks = k[:, :, start:end, :].contiguous()
        vs = v[:, :, start:end, :].contiguous()
        set_cache_kv(out, i, ks, vs, total_seq_len=int(ks.shape[2]))
    return out


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Standard half-split RoPE rotation helper."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope_to_key(
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply RoPE (cos, sin) to key tensor k of shape [B, H, T, D].

    Supports both full-dim RoPE (cos.shape[-1] == D) and partial RoPE
    (cos.shape[-1] < D, rotating the first rotary_dim channels and leaving the rest unchanged).
    Because RoPE forms an abelian 2D rotation group R(a) R(b) = R(a + b),
    passing (cos(delta), sin(delta)) shifts already-rotated keys by +delta positions.
    """
    orig_dtype = k.dtype
    k_f = k.float()
    cos_f = cos.float()
    sin_f = sin.float()

    if cos_f.ndim == 3:
        cos_f = cos_f.unsqueeze(1)
        sin_f = sin_f.unsqueeze(1)

    rot_dim = cos_f.shape[-1]
    head_dim = k_f.shape[-1]
    if rot_dim == head_dim:
        out = (k_f * cos_f) + (rotate_half(k_f) * sin_f)
    elif rot_dim < head_dim:
        k_rot = k_f[..., :rot_dim]
        k_pass = k_f[..., rot_dim:]
        k_rot = (k_rot * cos_f) + (rotate_half(k_rot) * sin_f)
        out = torch.cat((k_rot, k_pass), dim=-1)
    else:
        raise ValueError(f"rotary_dim ({rot_dim}) > head_dim ({head_dim})")
    return out.to(orig_dtype)


def compute_layer_cos_sin(
    rotary_emb: Any,
    x_ref: torch.Tensor,
    position_ids: torch.Tensor,
    layer_type: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call Gemma 4 / HF rotary_emb with automatic signature handling."""
    sig = inspect.signature(rotary_emb.forward)
    kwargs: dict[str, Any] = {}
    if layer_type is not None and "layer_type" in sig.parameters:
        kwargs["layer_type"] = layer_type
    cos, sin = rotary_emb(x_ref, position_ids, **kwargs)
    return cos, sin


def resolve_layer_types(model: Any, n_layers: int) -> list[str]:
    """Resolve exact attention layer_types ('full_attention' vs 'sliding_attention') for Gemma 4."""
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    ltypes = getattr(text_cfg, "layer_types", None)
    if isinstance(ltypes, (list, tuple)) and len(ltypes) == n_layers:
        return [str(x) for x in ltypes]
    return ["full_attention" if i in GLOBAL_LAYERS else "sliding_attention" for i in range(n_layers)]


def concat_kv_cassettes(
    cassettes: list[Any],
    *,
    apply_rope_shift: bool = True,
    rotary_emb_per_layer: dict[int, tuple[Any, str | None]] | None = None,
    encoded_start_positions: list[int] | None = None,
) -> Any:
    """Concatenate multiple independently encoded DynamicCache cassettes along sequence dim.

    Args:
        cassettes: List of DynamicCache objects to concatenate in order.
        apply_rope_shift: If True, rotate each cassette's keys by
            delta_i = target_offset_i - encoded_start_positions[i].
        rotary_emb_per_layer: Mapping layer_idx -> (rotary_emb_module, layer_type).
        encoded_start_positions: Starting position_id at which each cassette was originally encoded.
            Defaults to 0 for every cassette (standard standalone encoding).
            For BOS-anchored slices encoded right after a shared anchor of length L_anchor,
            pass [0, L_anchor, L_anchor, ...] so cassette 0 (anchor) shifts by 0,
            cassette 1 shifts by 0, cassette 2 shifts by L_1, etc.
    """
    if not cassettes:
        raise ValueError("cassettes must be non-empty")
    if len(cassettes) == 1:
        return clone_cache(cassettes[0])

    if encoded_start_positions is None:
        encoded_start_positions = [0] * len(cassettes)
    if len(encoded_start_positions) != len(cassettes):
        raise ValueError("encoded_start_positions length must match cassettes length")

    base = clone_cache(cassettes[0])
    n_layers = get_num_cache_layers(base)

    offsets: list[int] = [0]
    for c in cassettes[:-1]:
        offsets.append(offsets[-1] + get_cache_seq_len(c, 0))
    total_len = offsets[-1] + get_cache_seq_len(cassettes[-1], 0)

    for layer_idx in range(n_layers):
        k_list: list[torch.Tensor] = []
        v_list: list[torch.Tensor] = []
        for ci, c in enumerate(cassettes):
            k, v = get_cache_kv(c, layer_idx)
            delta = offsets[ci] - encoded_start_positions[ci]
            if apply_rope_shift and delta != 0 and rotary_emb_per_layer is not None:
                rot_emb, ltype = rotary_emb_per_layer[layer_idx]
                bsz, _nkv, slen, _hd = k.shape
                delta_pos = torch.full((bsz, slen), delta, device=k.device, dtype=torch.long)
                cos, sin = compute_layer_cos_sin(rot_emb, k, delta_pos, layer_type=ltype)
                k = apply_rope_to_key(k, cos, sin)
            k_list.append(k)
            v_list.append(v)
        set_cache_kv(
            base,
            layer_idx,
            torch.cat(k_list, dim=2),
            torch.cat(v_list, dim=2),
            total_seq_len=total_len,
        )
    return base


def compute_cassette_footprint_mib(
    cache: Any,
    global_layers: tuple[int, ...] = GLOBAL_LAYERS,
) -> dict[str, float]:
    """Compute exact fp16 and int8 memory footprint (MiB) for Full vs Global-8-only cassettes."""
    n_layers = get_num_cache_layers(cache)
    global_set = set(global_layers)
    full_elems = 0
    global_elems = 0
    for i in range(n_layers):
        k, v = get_cache_kv(cache, i)
        elems = int(k.numel() + v.numel())
        full_elems += elems
        if i in global_set:
            global_elems += elems
    mib = float(1024**2)
    return {
        "full_fp16_mib": round((full_elems * 2) / mib, 3),
        "full_int8_mib": round((full_elems * 1) / mib, 3),
        "global8_fp16_mib": round((global_elems * 2) / mib, 3),
        "global8_int8_mib": round((global_elems * 1) / mib, 3),
        "compression_ratio_full_over_g8": round(full_elems / max(1, global_elems), 2),
    }


def make_sliding_prefix_mask_hook(prefix_len: int, mask_start: int = 0):
    """Forward pre-hook for sliding-window layers masking [mask_start:prefix_len] in attention_mask.

    Setting mask_start=0 blocks the entire prefix (including <bos>).
    Setting mask_start=1 preserves the pos=0 <bos> attention sink while blocking all fact KV tokens.
    """

    def _hook(_mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]):
        if prefix_len <= mask_start:
            return None
        mask = kwargs.get("attention_mask", None)
        if mask is None or not isinstance(mask, torch.Tensor):
            return None
        if mask.ndim == 4 and mask.shape[-1] > prefix_len:
            new_mask = mask.clone()
            min_val = torch.finfo(new_mask.dtype).min if new_mask.is_floating_point() else 0
            new_mask[..., mask_start:prefix_len] = min_val
            new_kwargs = dict(kwargs)
            new_kwargs["attention_mask"] = new_mask
            return args, new_kwargs
        return None

    return _hook
