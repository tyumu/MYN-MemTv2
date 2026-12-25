"""Production ExLlamaV3 `LLMGateway` implementation (EXL3 4.0bpw + Mode C Steering + LoRA toggle).

Addresses all Carbon Audit findings (C-1, C-2, W-1, W-2, W-3, W-4, W-7, S-2, S-3):
  - Native Gemma 4 hybrid cache (Global 8L Paged KV FP16 + SWA 40L Recurrent State).
  - Mode C (`suffix_and_decode`): steers ONLY tokens at `pos >= steer_token_start` + Decode.
  - Cache invalidation on `attach_lora()` / `unload_lora()` to prevent cross-weight KV corruption.
  - Zero-reload `enable_lora=False` context manager for neutral extraction/summary calls.
  - Gemma 4 control-token sanitization for non-system inputs (prompt-injection defense, W-7).
  - Whitelist-only thought/control-tag cleaner preserving body text & code indentation (W-7, S-3).
  - Disables `stop_on_loop` on deterministic neutral JSON extraction/summary (`steering_axes=None, temp=0`).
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

# Known Gemma 4 control tokens (whitelist only — never strips arbitrary `<...>` user prose)
_GEMMA4_CONTROL_TOKENS = (
    "<|turn>",
    "<turn|>",
    "<|channel>",
    "<channel|>",
    "<|think|>",
    "<|tool>",
    "<|tool|>",
    "<tool|>",
    "<|tool_call>",
    "<tool_call|>",
    "<|tool_response>",
    "<tool_response|>",
    "<eos>",
    "<bos>",
    "<pad>",
    "<mask>",
    "<unk>",
    "<|\"|>",
    "<|image>",
    "<|image|>",
    "<image|>",
    "<|audio>",
    "<|audio|>",
    "<audio|>",
    "<|video>",
    "<|video|>",
    "<video|>",
)
_GEMMA4_CONTROL_RE = re.compile(
    "|".join(re.escape(tok) for tok in _GEMMA4_CONTROL_TOKENS)
)
# Strips leading thought block OR explicit `<|channel>thought...<channel|>` ghost blocks
_LEADING_THOUGHT_RE = re.compile(
    r"\A\s*(?:<\|channel>)?thought\b.*?<channel\|>", re.DOTALL
)
_INLINE_GHOST_THOUGHT_RE = re.compile(
    r"<\|channel>thought\b.*?<channel\|>", re.DOTALL
)


def sanitize_gemma4_control_tokens(text: str) -> str:
    """Neutralize raw Gemma 4 turn/channel/tool control tokens in non-system text (W-7)."""
    if "<" not in text:
        return text
    return _GEMMA4_CONTROL_RE.sub(lambda m: "<\u200b" + m.group(0)[1:], text)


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
        raw_content = (m.get("content") or "").strip()
        if role == "system":
            think_hdr = "<|think|>\n" if enable_thinking else ""
            parts.append(f"<|turn>system\n{think_hdr}{raw_content}<turn|>\n")
        else:
            safe_content = sanitize_gemma4_control_tokens(raw_content)
            if role == "assistant":
                parts.append(f"<|turn>model\n<|channel>thought\n<channel|>{safe_content}<turn|>\n")
            else:
                parts.append(f"<|turn>user\n{safe_content}<turn|>\n")
    if add_generation_prompt:
        if enable_thinking:
            parts.append("<|turn>model\n<|channel>thought\n")
        else:
            parts.append("<|turn>model\n<|channel>thought\n<channel|>")
    return "".join(parts)


def clean_gemma4_text(raw: str) -> str:
    """Strip ONLY thought channel blocks and known Gemma 4 control tokens (Carbon Audit W-7).

    Never truncates body text containing literal `<channel|>` mentions and preserves
    all code indentation and newlines.
    """
    t = str(raw)
    t = _LEADING_THOUGHT_RE.sub("", t, count=1)
    t = _INLINE_GHOST_THOUGHT_RE.sub("", t)
    t = _GEMMA4_CONTROL_RE.sub("", t)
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
    """Resolve per-token positions for a Prefill chunk."""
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
    """Apply Mode C (`suffix_and_decode`) steering to hidden state `t` (`[B, S, D]`)."""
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
        strict_job_hooks: bool = True,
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

        # Pre-load steering vectors directly onto GPU (Carbon Audit S-3)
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
                    layer_idx: torch.tensor(mat[pos_i], dtype=torch.float32, device="cuda").reshape(
                        1, 1, -1
                    )
                    for pos_i, layer_idx in enumerate(self.span)
                }

        self.steer_state = GatewaySteeringState()
        self._track_layer = self.span[0] if self.span else None
        self._orig_forwards: list[tuple[Any, Any]] = []
        self.n_hooks = 0
        span_set = set(self.span)
        for m, _inst, idx in self.model.fwd_modules:
            if idx in span_set:
                orig_fwd = m.forward
                self._orig_forwards.append((m, orig_fwd))

                def _make_hook(
                    orig: Any,
                    layer_idx: int,
                    state: GatewaySteeringState,
                    track_layer: int | None,
                ) -> Any:
                    def _fwd(x: Any, params: dict[str, Any]) -> Any:
                        out = orig(x, params)
                        t = out[0] if isinstance(out, tuple) else out
                        if isinstance(t, torch.Tensor):
                            t2 = apply_mode_c_steering(
                                t,
                                layer_idx,
                                params,
                                state,
                                track_layer=track_layer,
                            )
                            return ((t2,) + tuple(out[1:])) if isinstance(out, tuple) else t2
                        return out

                    return _fwd

                m.forward = _make_hook(orig_fwd, idx, self.steer_state, self._track_layer)
                self.n_hooks += 1

        self.gen = Generator(
            self.model,
            self.cache,
            self.tok,
            max_batch_size=1,
            recurrent_checkpoint_interval=recurrent_checkpoint_interval,
            recurrent_checkpoint_interval_pp=recurrent_checkpoint_interval_pp,
        )

        raw_stops = (
            self.tok.eos_token_id,
            self.tok.single_id("<eos>"),
            self.tok.single_id("<turn|>"),
            self.tok.single_id("<|tool_response>"),
        )
        self.stop_ids: list[int] = list(dict.fromkeys(x for x in raw_stops if isinstance(x, int)))
        self._loras: list[Any] = []
        self._cached_lora_active: bool | None = None
        # Snapshot ExLlamaV3 C++/CUDA-graph fast-paths so we can bypass them ONLY when LoRA is
        # active on a block (ExLlamaV3 1.5.4 BC_GatedMLP / bc_attn_step / bc_swa_step / multi_gu /
        # multi_qkv bypass Linear.forward and therefore skip Linear.apply_lora during decode & short prefill).
        self._saved_mlp_fast: list[tuple[Any, Any, list[Any]]] = []
        self._saved_attn_fast: list[tuple[Any, str, Any, Any, Any, Any]] = []
        self._capture_fast_paths()
        self._lora_eager_blocks: int = 0
        self._strict_job_hooks: bool = bool(strict_job_hooks)
        self._job_hooks_warned: bool = False
        self._verify_job_isolation_hooks(self._resolve_job_cls(), strict=self._strict_job_hooks)

    def _resolve_job_cls(self) -> Any:
        job_cls = getattr(self, "_job_cls", None)
        if job_cls is not None:
            return job_cls
        try:
            from exllamav3.generator.job import Job as _ExlJob

            return _ExlJob
        except ImportError:
            return None

    def _verify_job_isolation_hooks(self, job_cls: Any, *, strict: bool = False) -> list[str]:
        """Verify ExLlamaV3 `Job` methods required for chimeric-KV isolation exist."""
        missing: list[str] = []
        if job_cls is None:
            missing.append("exllamav3.generator.job.Job")
        else:
            for attr in ("hash_completed_page", "maybe_stash_recurrent"):
                if not callable(getattr(job_cls, attr, None)):
                    missing.append(f"Job.{attr}")
        if missing:
            msg = (
                "ExLlamaV3Gateway: missing isolation hooks required for cache_prompt=False "
                f"PageTable safety: {', '.join(missing)}"
            )
            if strict:
                raise RuntimeError(msg)
            if not getattr(self, "_job_hooks_warned", False):
                logger.warning(msg)
                self._job_hooks_warned = True
        return missing

    def _capture_fast_paths(self) -> None:
        from exllamav3.modules.attn import Attention
        from exllamav3.modules.mlp import GatedMLP
        from exllamav3.modules.sliding_attn import SlidingAttention

        self._saved_mlp_fast.clear()
        self._saved_attn_fast.clear()
        for mod in self.model:
            if isinstance(mod, GatedMLP):
                self._saved_mlp_fast.append((mod, mod.bc, list(mod.multi_gu)))
            elif isinstance(mod, Attention):
                self._saved_attn_fast.append(
                    (mod, "bc_attn_step", mod.bc_attn_step, mod.multi_qkv, mod.multi_qg, mod.multi_kv)
                )
            elif isinstance(mod, SlidingAttention):
                self._saved_attn_fast.append(
                    (mod, "bc_swa_step", mod.bc_swa_step, mod.multi_qkv, mod.multi_qg, mod.multi_kv)
                )

    def _sync_lora_fast_paths_locked(self, loras_active: bool) -> int:
        """Disable C++ fused/graphed fast-paths on blocks holding active LoRA tensors; restore when OFF."""
        eager_blocks = 0
        for mod, orig_bc, orig_mgu in self._saved_mlp_fast:
            has_lora = loras_active and any(
                bool(getattr(sub, "lora_a_tensors", None))
                for sub in (*mod.gates, *mod.ups, *mod.downs)
            )
            if has_lora:
                mod.bc = None
                mod.multi_gu = [None] * len(orig_mgu)
                eager_blocks += 1
            else:
                mod.bc = orig_bc
                mod.multi_gu = list(orig_mgu)

        for mod, step_attr, orig_bc_step, orig_mqkv, orig_mqg, orig_mkv in self._saved_attn_fast:
            sub_linears = (
                mod.q_proj,
                mod.k_proj,
                mod.v_proj,
                mod.o_proj,
                getattr(mod, "g_proj", None),
            )
            has_lora = loras_active and any(
                sub is not None and bool(getattr(sub, "lora_a_tensors", None))
                for sub in sub_linears
            )
            if has_lora:
                setattr(mod, step_attr, lambda *_a, **_kw: None)
                mod.multi_qkv = None
                mod.multi_qg = None
                mod.multi_kv = None
                eager_blocks += 1
            else:
                setattr(mod, step_attr, orig_bc_step)
                mod.multi_qkv = orig_mqkv
                mod.multi_qg = orig_mqg
                mod.multi_kv = orig_mkv

        self._lora_eager_blocks = eager_blocks
        return eager_blocks

    def _reset_cache_locked(self) -> None:
        """Invalidate Paged KV + recurrent cache whenever active LoRA weights change (C-1)."""
        self.gen.pagetable.reset_page_table()
        rc = getattr(self.gen, "recurrent_cache", None)
        if rc is not None:
            prune_fn = getattr(rc, "prune_stranded", None)
            if callable(prune_fn):
                prune_fn()
            for attr in ("clear", "reset"):
                fn = getattr(rc, attr, None)
                if callable(fn):
                    fn()
                    break
        self._cached_lora_active = None

    @contextlib.contextmanager
    def _ephemeral_uncached_pages(self) -> Iterator[None]:
        """Isolate `cache_prompt=False` calls from PageTable reads/writes and reclaim their pages (W-1, #33).

        Prevents all three failure modes:
          1. Cross-LoRA KV page reads when `enable_lora=False` shares a >=256-tok prefix with chat.
          2. `Job.hash_completed_page()` overwriting/evicting an existing LoRA-ON cached page with
             the same `phash` (causing chimeric Global LoRA-OFF + SWA LoRA-ON reuse on the next turn).
          3. Tree-LRU eviction of a paused 9k+ conversation Prefix KV during repeated idle background jobs.
        """
        pt = self.gen.pagetable
        orig_alloc = pt.allocate_pages
        allocated_pages: list[Any] = []

        # Resolve upstream Job class (or injected test mock) to suppress page hashing & recurrent stashing
        job_cls = self._resolve_job_cls()
        self._verify_job_isolation_hooks(
            job_cls, strict=bool(getattr(self, "_strict_job_hooks", False))
        )
        orig_hash_page = getattr(job_cls, "hash_completed_page", None) if job_cls is not None else None
        orig_stash_rec = getattr(job_cls, "maybe_stash_recurrent", None) if job_cls is not None else None

        def _uncached_alloc(
            page_hashes: list[Any],
            new_unique_pages: int,
            recurrent_pages: list[int] | None,
            protected_hashes: set[Any] | None = None,
            restore_limit: int | None = None,
        ) -> Any:
            res = orig_alloc(
                [],
                int(new_unique_pages) + len(page_hashes),
                None,
                protected_hashes=protected_hashes,
                restore_limit=0,
            )
            if isinstance(res, tuple) and res and isinstance(res[0], list):
                allocated_pages.extend(res[0])
            return res

        pt.allocate_pages = _uncached_alloc
        if job_cls is not None and orig_hash_page is not None:
            job_cls.hash_completed_page = lambda *_a, **_kw: None
        if job_cls is not None and orig_stash_rec is not None:
            job_cls.maybe_stash_recurrent = lambda *_a, **_kw: None
        try:
            yield
        finally:
            pt.allocate_pages = orig_alloc
            if job_cls is not None and orig_hash_page is not None:
                job_cls.hash_completed_page = orig_hash_page
            if job_cls is not None and orig_stash_rec is not None:
                job_cls.maybe_stash_recurrent = orig_stash_rec
            seen_ids: set[int] = set()
            for cp in allocated_pages:
                cid = id(cp)
                if cid in seen_ids:
                    continue
                seen_ids.add(cid)
                if getattr(cp, "ref_count", 0) == 0 and getattr(cp, "kv_position", 0) > 0:
                    cp.clear()
            rc = getattr(self.gen, "recurrent_cache", None)
            if rc is not None:
                prune_fn = getattr(rc, "prune_stranded", None)
                if callable(prune_fn):
                    prune_fn()

    def reset_cache(self) -> None:
        with self._lock:
            self._reset_cache_locked()

    def attach_lora(self, lora_dir: str | Path, *, lora_scaling: float = 1.0) -> Any:
        """Attach a PEFT LoRA directory, sync eager paths for decode LoRA, and invalidate KV cache (C-1)."""
        from exllamav3.model.lora import LoRA

        with self._lock:
            lora = LoRA.from_directory(self.model, str(lora_dir), lora_scaling=lora_scaling)
            self._loras.append(lora)
            self._sync_lora_fast_paths_locked(True)
            self._reset_cache_locked()
            return lora

    def unload_lora(self, lora: Any) -> None:
        """Hot-unload a specific LoRA instance, restore fast-paths if none remain, and reset KV cache (C-1)."""
        with self._lock:
            lora.unload()
            if lora in self._loras:
                self._loras.remove(lora)
            self._sync_lora_fast_paths_locked(bool(self._loras))
            self._reset_cache_locked()
            gc.collect()
            self._torch.cuda.empty_cache()

    @contextlib.contextmanager
    def _loras_disabled(self) -> Iterator[None]:
        """Temporarily detach active LoRA tensors and restore C++ fast-paths for neutral calls."""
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
        self._sync_lora_fast_paths_locked(False)
        try:
            yield
        finally:
            for mod, orig_a, orig_b in stashed:
                mod.lora_a_tensors.update(orig_a)
                mod.lora_b_tensors.update(orig_b)
            self._sync_lora_fast_paths_locked(bool(self._loras))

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
            "lora_eager_blocks": self._lora_eager_blocks,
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

        _ = id_slot
        with self._lock:
            effective_lora_active = bool(enable_lora and self._loras)
            if cache_prompt:
                if (
                    self._cached_lora_active is not None
                    and self._cached_lora_active != effective_lora_active
                ):
                    self._reset_cache_locked()
                self._cached_lora_active = effective_lora_active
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
            # Carbon Audit W-7: disable stop_on_loop on deterministic neutral JSON/summary calls
            is_structured_neutral = (layer_vecs is None) and (temperature == 0.0) and (not enable_lora)
            stop_loop = None if (is_structured_neutral or max_tokens < 32) else self.default_stop_on_loop

            t0 = time.perf_counter()
            lora_ctx = contextlib.nullcontext() if enable_lora else self._loras_disabled()
            cache_ctx = contextlib.nullcontext() if cache_prompt else self._ephemeral_uncached_pages()
            try:
                with lora_ctx, cache_ctx:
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
                    "lora_eager_blocks": self._lora_eager_blocks if effective_lora_active else 0,
                },
            )

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        return {"id_slot": id_slot, "filename": filename, "managed_by": "exllamav3_paged_cache"}, 0.0

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        return {"id_slot": id_slot, "filename": filename, "managed_by": "exllamav3_paged_cache"}, 0.0

    def unload(self) -> None:
        """Unload all attached LoRAs, KV cache, and base model to release GPU VRAM cleanly."""
        with self._lock:
            for lora in list(self._loras):
                lora.unload()
            self._loras.clear()
            self._sync_lora_fast_paths_locked(False)
            for m, orig_fwd in self._orig_forwards:
                m.forward = orig_fwd
            self._orig_forwards.clear()
            self._saved_mlp_fast.clear()
            self._saved_attn_fast.clear()
            self._gpu_axes.clear()
            self.steer_state.active = False
            self.steer_state.layer_vecs = None
            if getattr(self, "model", None) is not None:
                self.model.unload()
            self.gen = None
            self.cache = None
            self.model = None
            gc.collect()
            self._torch.cuda.empty_cache()
