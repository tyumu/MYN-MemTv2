"""Production ExLlamaV3 `LLMGateway` implementation (EXL3 4.0bpw + Mode C Steering + LoRA toggle).

Addresses all Carbon Audit findings (C-2, W-1, W-2, W-4, S-2, S-3):
  - Native Gemma 4 hybrid cache (Global 8L Paged KV FP16 + SWA 40L Recurrent State).
  - Mode C (`suffix_and_decode`): steers ONLY tokens at `pos >= steer_token_start` (computed
    from `steer_from_message_idx`, i.e. latest `user_text` onward) + Decode, keeping
    `<memory_state>`, `<memory_update>`, and prior history neutral in Paged Prefix Cache.
  - Strict 1-token Prefill guard & position-fallback counter (no silent skip bugs).
  - Pre-loaded GPU steering tensor cache (zero per-request NumPy->CUDA copies).
  - Per-axis safety clamping (`clamp_steering_axes`), `stop_on_loop=(24, 6)`, and official
    Gemma 4 `<|tool_response>` stop token.
  - Zero-reload `enable_lora=False` context manager: temporarily detaches `lora_a_tensors` /
    `lora_b_tensors` on all Linear modules during background `MemoryExtractor` / summary calls
    so persona LoRAs never bias neutral JSON extraction.
  - Non-destructive output cleaner preserving indentation/code blocks.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import re
import threading
import time
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mvp.affect_engine import clamp_steering_axes, normalize_axis_name
from mvp.ports import ChatResult

logger = logging.getLogger(__name__)

_CHANNEL_TAG_RE = re.compile(r"<\|?turn\|?>")
_SPECIAL_CLOSE_RE = re.compile(r"<[^<>|\n]{0,24}\|>")
_SPECIAL_OPEN_RE = re.compile(r"<\|[^<>|\n]{0,24}>")


def build_gemma4_messages_prompt(
    messages: list[dict[str, str]],
    *,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
) -> str:
    """Format messages using Gemma 4 official turn tags and empty thought channel when OFF."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role", "user")
        content = (m.get("content") or "").strip()
        if role == "system":
            think_hdr = "<|think|>\n" if enable_thinking else ""
            parts.append(f"<|turn>system\n{think_hdr}{content}<turn|>\n")
        elif role == "assistant":
            parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{content}<turn|>\n")
        else:
            parts.append(f"<|turn>user\n{content}<turn|>\n")
    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|turn>model\n<|channel>thought\n")
        else:
            parts.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(parts)


def clean_gemma4_text(raw: str) -> str:
    """Strip Gemma 4 channel / control tags WITHOUT collapsing indentation or newlines."""
    t = str(raw)
    idx = t.rfind("<channel|>")
    if idx >= 0:
        t = t[idx + len("<channel|>") :]
    t = _CHANNEL_TAG_RE.sub("", t)
    t = _SPECIAL_CLOSE_RE.sub("", t)
    t = _SPECIAL_OPEN_RE.sub("", t)
    return t.strip()


# ---------------------------------------------------------------------------
# Pure Steering Hook State (CPU unit-testable without torch / exllamav3)
# ---------------------------------------------------------------------------

@dataclass
class GatewaySteeringState:
    """Mutable per-request steering state shared by single-install layer forward hooks."""

    active: bool = False
    layer_vecs: dict[int, Any] | None = None
    steer_token_start: int = 0
    prefill_calls: int = 0
    prefill_injected_tokens: int = 0
    decode_calls: int = 0
    decode_injected_tokens: int = 0
    position_fallback_skips: int = 0

    def reset_counters(self) -> None:
        self.prefill_calls = 0
        self.prefill_injected_tokens = 0
        self.decode_calls = 0
        self.decode_injected_tokens = 0
        self.position_fallback_skips = 0


def _resolve_positions_list_or_tensor(
    params: Mapping[str, Any], seq_len: int, t: Any
) -> tuple[Any, bool]:
    """Resolve per-token positions for a Prefill chunk.

    Returns `(positions, is_torch_tensor)`. Supports both `torch.Tensor` (GPU runtime)
    and plain Python `list[int]` / `tuple[int, ...]` (offline CPU unit tests).
    """
    pos = params.get("positions")
    if pos is None:
        pos = params.get("position_ids")

    if isinstance(pos, (list, tuple)):
        if len(pos) == seq_len:
            return [int(x) for x in pos], False
        if len(pos) == 1:
            start = int(pos[0])
            return [start + i for i in range(seq_len)], False

    cache_seqlens = params.get("cache_seqlens")
    if isinstance(cache_seqlens, (list, tuple)) and cache_seqlens:
        start = int(cache_seqlens[0])
        return [start + i for i in range(seq_len)], False

    # Torch path (lazy import so CPU unit tests run without torch)
    try:
        import torch
    except ImportError:
        return None, False

    for key in ("positions", "position_ids"):
        p = params.get(key)
        if isinstance(p, torch.Tensor):
            flat = p.reshape(-1)
            if flat.numel() == seq_len:
                return flat.to(device=t.device), True
            if flat.numel() == 1:
                start = int(flat.item())
                return torch.arange(start, start + seq_len, device=t.device), True

    if isinstance(cache_seqlens, torch.Tensor) and cache_seqlens.numel() >= 1:
        start = int(cache_seqlens.reshape(-1)[0].item())
        return torch.arange(start, start + seq_len, device=t.device), True

    return None, False


def apply_mode_c_steering(
    t: Any,
    layer_idx: int,
    params: Mapping[str, Any],
    state: GatewaySteeringState,
    *,
    track_layer: int | None = None,
) -> Any:
    """Apply Mode C (`suffix_and_decode`) steering to hidden state `t` (`[B, S, D]`).

    Handles both multi-token Prefill chunks and 1-token Prefill edge cases (Carbon Audit W-4):
      - If `params.get("prefill")` is True OR `seq_len > 1`, treat as Prefill and strictly
        require `token_pos >= state.steer_token_start`.
      - Even when `seq_len == 1` without a `prefill` flag, if `positions` explicitly reports
        a position strictly below `state.steer_token_start`, skip injection safely.
    """
    seq_len = int(t.shape[1]) if len(t.shape) >= 2 else 1
    has_prefill_flag = bool(params.get("prefill"))
    is_prefill = has_prefill_flag or (seq_len > 1)
    should_track = track_layer is None or layer_idx == track_layer

    if should_track:
        if is_prefill:
            state.prefill_calls += 1
        else:
            state.decode_calls += 1

    if not state.active or not state.layer_vecs or layer_idx not in state.layer_vecs:
        return t

    v = state.layer_vecs[layer_idx]
    if hasattr(v, "to"):
        v = v.to(device=t.device, dtype=t.dtype)

    cutoff = state.steer_token_start

    # Guard 1-token prefill chunk that arrived without `prefill=True` (Carbon Audit W-4)
    if not is_prefill and cutoff > 0:
        pos_obj, is_tensor = _resolve_positions_list_or_tensor(params, seq_len, t)
        if pos_obj is not None:
            pos0 = int(pos_obj[0].item()) if is_tensor else int(pos_obj[0])
            if pos0 < cutoff:
                return t
        if should_track:
            state.decode_injected_tokens += seq_len
        return t + v

    if not is_prefill:
        if should_track:
            state.decode_injected_tokens += seq_len
        return t + v

    # Prefill path: inject ONLY tokens at pos >= cutoff
    if cutoff <= 0:
        if should_track:
            state.prefill_injected_tokens += seq_len
        return t + v

    pos_obj, is_tensor = _resolve_positions_list_or_tensor(params, seq_len, t)
    if pos_obj is None:
        if should_track:
            state.position_fallback_skips += 1
            logger.warning(
                "ExLlamaV3Gateway: unable to resolve chunk positions on layer %s (seq_len=%s); skipping prefill steering",
                layer_idx,
                seq_len,
            )
        return t

    if is_tensor:
        mask = pos_obj >= cutoff
        n_hit = int(mask.sum().item())
        if n_hit == 0:
            return t
        if should_track:
            state.prefill_injected_tokens += n_hit
        if n_hit == seq_len:
            return t + v
        mask_f = mask.to(dtype=t.dtype).reshape(1, seq_len, 1)
        return t + v * mask_f

    # Pure-Python tensor double path (for offline CPU unit tests)
    mask_list = [1.0 if int(p) >= cutoff else 0.0 for p in pos_obj]
    n_hit = int(sum(mask_list))
    if n_hit == 0:
        return t
    if should_track:
        state.prefill_injected_tokens += n_hit
    if n_hit == seq_len:
        return t + v
    return t.add_masked(v, mask_list)


# ---------------------------------------------------------------------------
# Production ExLlamaV3 Gateway (GPU Runtime)
# ---------------------------------------------------------------------------

class ExLlamaV3Gateway:
    """Production `LLMGateway` backed by ExLlamaV3 (EXL3 4.0bpw, FP16 12k Paged KV, CUDA)."""

    def __init__(
        self,
        *,
        model_repo: str = "LuciaValentine/origin_gemma4_12b_exllama3_4.0bpw",
        vec_path: str | Path | None = None,
        max_num_tokens: int = 12288,
        kv_bits: int = 16,
        recurrent_checkpoint_interval: int = 256,
        recurrent_checkpoint_interval_pp: int = 2048,
        default_stop_on_loop: tuple[int, int] | None = (24, 6),
    ) -> None:
        import numpy as np
        import torch
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer
        from exllamav3.cache import CacheLayer_fp16, CacheLayer_quant
        from huggingface_hub import snapshot_download

        self._torch = torch
        self._lock = threading.Lock()
        self.model_repo = model_repo
        self.max_num_tokens = int(max_num_tokens)
        self.kv_bits = int(kv_bits)
        self.default_stop_on_loop = default_stop_on_loop

        md = snapshot_download(model_repo)
        self.cfg = Config.from_directory(md)
        self.tok = Tokenizer.from_config(self.cfg)
        self.model = Model.from_config(self.cfg)
        self.n_cache_layers = len(self.model.get_cache_layers())
        self.n_recurrent_layers = len(self.model.get_recurrent_layers())

        if kv_bits == 16:
            self.cache = Cache(
                self.model,
                max_num_tokens=self.max_num_tokens,
                layer_type=CacheLayer_fp16,
                max_batch_size=1,
            )
        else:
            self.cache = Cache(
                self.model,
                max_num_tokens=self.max_num_tokens,
                layer_type=CacheLayer_quant,
                k_bits=kv_bits,
                v_bits=kv_bits,
                max_batch_size=1,
            )
        self.model.load()

        # Pre-load steering vectors directly onto GPU (Carbon Audit S-3: zero per-request copy)
        self.span: list[int] = []
        self.available_axes: list[str] = []
        self._gpu_axes: dict[str, dict[int, Any]] = {}
        if vec_path is not None:
            d = np.load(str(vec_path))
            self.span = [int(x) for x in np.array(d["span"]).ravel()]
            self.available_axes = [k for k in d.keys() if k not in ("span", "n_embd")]
            for axis in self.available_axes:
                mat = np.array(d[axis], dtype=np.float32)
                self._gpu_axes[axis] = {
                    layer_idx: torch.tensor(mat[pos_i], dtype=torch.float32, device="cuda").reshape(1, 1, -1)
                    for pos_i, layer_idx in enumerate(self.span)
                }

        self.steer_state = GatewaySteeringState()
        self._track_layer = self.span[0] if self.span else None
        self.n_hooks = 0
        span_set = set(self.span)
        for m, _inst, idx in self.model.fwd_modules:
            if idx in span_set:
                orig_fwd = m.forward

                def _make_hook(orig: Any, layer_idx: int) -> Any:
                    def _fwd(x: Any, params: dict[str, Any]) -> Any:
                        out = orig(x, params)
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            t2 = apply_mode_c_steering(
                                t,
                                layer_idx,
                                params,
                                self.steer_state,
                                track_layer=self._track_layer,
                            )
                            return ((t2,) + tuple(out[1:])) if isinstance(out, tuple) else t2
                        return out

                    return _fwd

                m.forward = _make_hook(orig_fwd, idx)
                self.n_hooks += 1

        self.gen = Generator(
            self.model,
            self.cache,
            self.tok,
            max_batch_size=1,
            recurrent_checkpoint_interval=recurrent_checkpoint_interval,
            recurrent_checkpoint_interval_pp=recurrent_checkpoint_interval_pp,
        )

        # Official Gemma 4 stop conditions including `<|tool_response>` (Carbon Audit S-2)
        raw_stops = (
            self.tok.eos_token_id,
            self.tok.single_id("<eos>"),
            self.tok.single_id("<turn|>"),
            self.tok.single_id("<|tool_response>"),
        )
        self.stop_ids: list[int] = list(dict.fromkeys(x for x in raw_stops if isinstance(x, int)))
        self._loras: list[Any] = []

    def attach_lora(self, lora_dir: str | Path, *, lora_scaling: float = 1.0) -> Any:
        """Attach a PEFT LoRA directory (supports 2-stage skeleton + growth stacking)."""
        from exllamav3.model.lora import LoRA

        with self._lock:
            lora = LoRA.from_directory(self.model, str(lora_dir), lora_scaling=lora_scaling)
            self._loras.append(lora)
            return lora

    def unload_lora(self, lora: Any) -> None:
        """Hot-unload a specific LoRA instance without restarting the base model."""
        with self._lock:
            lora.unload()
            if lora in self._loras:
                self._loras.remove(lora)
            gc.collect()
            self._torch.cuda.empty_cache()

    @contextlib.contextmanager
    def _loras_disabled(self) -> Iterator[None]:
        """Temporarily detach active LoRA tensors during neutral extraction/summary calls."""
        if not self._loras:
            yield
            return
        from exllamav3.modules.linear import Linear

        stashed: list[tuple[Any, dict[Any, Any], dict[Any, Any]]] = []
        for mod in self.model:
            if isinstance(mod, Linear) and (mod.lora_a_tensors or mod.lora_b_tensors):
                stashed.append((mod, dict(mod.lora_a_tensors), dict(mod.lora_b_tensors)))
                mod.lora_a_tensors.clear()
                mod.lora_b_tensors.clear()
        try:
            yield
        finally:
            for mod, orig_a, orig_b in stashed:
                mod.lora_a_tensors.update(orig_a)
                mod.lora_b_tensors.update(orig_b)

    def _compose_gpu_layer_vecs(
        self, axes: Mapping[str, float] | None
    ) -> dict[int, Any] | None:
        safe = clamp_steering_axes(axes)
        if not safe or not self._gpu_axes:
            return None
        acc: dict[int, Any] = {}
        for axis_name, alpha in safe.items():
            key = normalize_axis_name(axis_name)
            layer_map = self._gpu_axes.get(key)
            if not layer_map:
                continue
            for layer_idx, base_vec in layer_map.items():
                scaled = base_vec * float(alpha)
                acc[layer_idx] = acc[layer_idx] + scaled if layer_idx in acc else scaled
        return acc or None

    def count_tokens(self, text: str, *, add_bos: bool = True) -> int:
        ids = self.tok.encode(text, encode_special_tokens=True, add_bos=add_bos)
        return int(tuple(ids.shape)[-1])

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "exllamav3",
            "model_repo": self.model_repo,
            "max_num_tokens": self.max_num_tokens,
            "kv_bits": self.kv_bits,
            "cache_layers": self.n_cache_layers,
            "recurrent_layers": self.n_recurrent_layers,
            "hooks": self.n_hooks,
            "loras_loaded": len(self._loras),
            "cache_stats": self.gen.get_cache_stats(),
            "vram_alloc_mib": round(self._torch.cuda.memory_allocated() / 2**20, 2),
        }

    def slots(self) -> list[dict[str, Any]]:
        return [{"id": 0, "state": 0, "cache_stats": self.gen.get_cache_stats()}]

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 48,
        temperature: float = 0.0,
        cache_prompt: bool = True,
        id_slot: int = 0,
        enable_thinking: bool = False,
        steering_axes: Mapping[str, float] | None = None,
        steer_from_message_idx: int | None = None,
        enable_lora: bool = True,
    ) -> ChatResult:
        from exllamav3.generator.sampler import ComboSampler

        _ = (cache_prompt, id_slot)  # ExLlamaV3 Paged KV automatically caches prefixes
        with self._lock:
            prompt = build_gemma4_messages_prompt(
                messages, enable_thinking=enable_thinking, add_generation_prompt=True
            )
            layer_vecs = self._compose_gpu_layer_vecs(steering_axes)
            steer_start = 0
            if layer_vecs and steer_from_message_idx is not None and steer_from_message_idx > 0:
                prefix_msgs = messages[:steer_from_message_idx]
                prefix_str = build_gemma4_messages_prompt(
                    prefix_msgs, enable_thinking=enable_thinking, add_generation_prompt=False
                )
                steer_start = self.count_tokens(prefix_str, add_bos=True)

            self.steer_state.active = layer_vecs is not None
            self.steer_state.layer_vecs = layer_vecs
            self.steer_state.steer_token_start = steer_start
            self.steer_state.reset_counters()

            sampler = ComboSampler(
                temperature=temperature,
                rep_p=1.08 if temperature > 0.0 else 1.0,
                rep_sustain_range=256,
                rep_decay_range=512,
                top_p=0.95 if temperature > 0.0 else 1.0,
                top_k=64 if temperature > 0.0 else 0,
                temp_last=True,
            )
            stop_loop = self.default_stop_on_loop if max_tokens >= 32 else None

            t0 = time.perf_counter()
            ctx_mgr = contextlib.nullcontext() if enable_lora else self._loras_disabled()
            try:
                with ctx_mgr:
                    raw_out, last_res = self.gen.generate(
                        prompt=prompt,
                        max_new_tokens=max_tokens,
                        sampler=sampler,
                        encode_special_tokens=True,
                        add_bos=True,
                        completion_only=True,
                        stop_conditions=self.stop_ids,
                        stop_on_loop=stop_loop,
                        return_last_results=True,
                    )
            finally:
                self.steer_state.active = False
                self.steer_state.layer_vecs = None

            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cleaned = clean_gemma4_text(raw_out)
            r = last_res or {}
            prompt_tokens = int(r.get("prompt_tokens", 0) or 0)
            cached_tokens = int(r.get("cached_tokens", 0) or 0)
            new_tokens = int(r.get("new_tokens", 0) or 0)
            prefill_ms = round(float(r.get("time_prefill", 0.0) or 0.0) * 1000.0, 2)
            gen_ms = round(float(r.get("time_generate", 0.0) or 0.0) * 1000.0, 2)
            return ChatResult(
                content=cleaned,
                prompt_n=max(0, prompt_tokens - cached_tokens),
                cache_n=cached_tokens,
                prompt_ms=prefill_ms,
                predicted_n=new_tokens,
                predicted_ms=gen_ms,
                wall_ms=wall_ms,
                raw={
                    "prompt_tokens": prompt_tokens,
                    "cached_tokens": cached_tokens,
                    "cached_pages": int(r.get("cached_pages", 0) or 0),
                    "eos_reason": r.get("eos_reason"),
                    "steer_token_start": steer_start,
                    "hook_prefill_injected_toks": self.steer_state.prefill_injected_tokens,
                    "hook_decode_injected_toks": self.steer_state.decode_injected_tokens,
                    "hook_position_fallback_skips": self.steer_state.position_fallback_skips,
                    "enable_lora": enable_lora,
                },
            )

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        """No-op for Protocol compatibility: ExLlamaV3 manages Paged Prefix Cache in VRAM/RAM."""
        return {"id_slot": id_slot, "filename": filename, "managed_by": "exllamav3_paged_cache"}, 0.0

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        """No-op for Protocol compatibility: ExLlamaV3 manages Paged Prefix Cache in VRAM/RAM."""
        return {"id_slot": id_slot, "filename": filename, "managed_by": "exllamav3_paged_cache"}, 0.0

    def unload(self) -> None:
        """Unload all attached LoRAs and the base model to release GPU VRAM cleanly."""
        with self._lock:
            for lora in list(self._loras):
                lora.unload()
            self._loras.clear()
            self._gpu_axes.clear()
            self.model.unload()
            gc.collect()
            self._torch.cuda.empty_cache()
