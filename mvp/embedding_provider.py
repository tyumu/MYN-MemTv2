"""EmbeddingGemma 2 (CPU, 270M text-only, MRL) provider + binary vector utilities.

Implements `mvp.ports.EmbeddingProvider` for:
  1. `EmbeddingGemma2Provider`: loads `google/embeddinggemma-2` (Apache 2.0) on CPU in
     text-only mode (`vision_config=None, audio_config=None` -> ~270M params, 0 MiB VRAM)
     with float32/bfloat16 (never float16, per official EmbeddingGemma 2 docs), asymmetric
     official retrieval prefixes, and Matryoshka Representation Learning (MRL) truncation
     (`128 / 256 / 512 / 768`).
  2. `HashNGramEmbeddingProvider`: zero-dependency deterministic Japanese character n-gram
     hash embedder for fast offline CPU unit tests.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Sequence
from typing import Any

QUERY_PREFIX = "task: search result | query: "
VALID_MRL_DIMS = (128, 256, 512, 768)


def format_document_prompt(text: str, title: str = "") -> str:
    """Official EmbeddingGemma 2 asymmetric document prefix (`title: ... | text: ...`)."""
    t = title.strip() if title and title.strip() else "none"
    return f"title: {t} | text: {text.strip()}"


def format_query_prompt(text: str) -> str:
    """Official EmbeddingGemma 2 asymmetric query prefix."""
    return f"{QUERY_PREFIX}{text.strip()}"


def l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    inv = 1.0 / norm
    return [float(x) * inv for x in vec]


def truncate_and_normalize(vec: Sequence[float], dim: int) -> list[float]:
    """Apply MRL truncation to `dim` and re-apply L2 normalization."""
    if dim <= 0 or dim > len(vec):
        raise ValueError(f"Invalid MRL truncate dim={dim} for vector length {len(vec)}")
    return l2_normalize(vec[:dim])


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity between two float vectors (safe for unnormalized inputs)."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for xa, xb in zip(a, b):
        fa = float(xa)
        fb = float(xb)
        dot += fa * fb
        na += fa * fa
        nb += fb * fb
    denom = math.sqrt(na * nb)
    return dot / denom if denom > 1e-12 else 0.0


def pack_embedding(vec: Sequence[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 BLOB (`4 * dim` bytes)."""
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def unpack_embedding(blob: bytes | memoryview) -> list[float]:
    """Deserialize float32 BLOB back into a list of Python floats."""
    raw = bytes(blob)
    if not raw or len(raw) % 4 != 0:
        return []
    n = len(raw) // 4
    return list(struct.unpack(f"<{n}f", raw))


class EmbeddingGemma2Provider:
    """Production CPU EmbeddingGemma 2 provider (`google/embeddinggemma-2`, 270M text-only).

    Runs strictly on CPU (`device="cpu"`) by default so RTX 3060 12GB VRAM remains 100%
    dedicated to ExLlamaV3 + 2-stage LoRA + 12k Paged KV Cache.
    """

    def __init__(
        self,
        model_id: str = "google/embeddinggemma-2",
        *,
        truncate_dim: int = 256,
        device: str = "cpu",
        backend: str = "auto",
        local_files_only: bool = False,
    ) -> None:
        if truncate_dim not in VALID_MRL_DIMS:
            raise ValueError(f"truncate_dim must be one of {VALID_MRL_DIMS}, got {truncate_dim}")
        self.model_id = model_id
        self._dim = int(truncate_dim)
        self.device = device
        self._backend_name = ""
        self._st_model: Any = None
        self._hf_tok: Any = None
        self._hf_model: Any = None
        self._torch: Any = None

        self._load(backend=backend, local_files_only=local_files_only)

    def _load(self, *, backend: str, local_files_only: bool) -> None:
        import torch

        self._torch = torch
        # EmbeddingGemma 2 activations are incompatible with float16; use float32 on CPU / bf16 on CUDA.
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32
        text_only_cfg = {"vision_config": None, "audio_config": None}

        if backend in ("auto", "sentence_transformers"):
            try:
                from sentence_transformers import SentenceTransformer

                self._st_model = SentenceTransformer(
                    self.model_id,
                    device=self.device,
                    truncate_dim=self._dim,
                    local_files_only=local_files_only,
                    model_kwargs={"dtype": dtype},
                    config_kwargs=text_only_cfg,
                )
                self._backend_name = "sentence_transformers"
                return
            except ImportError:
                if backend == "sentence_transformers":
                    raise

        # Pure `transformers` fallback (AutoTokenizer + AutoModel + mean pooling + MRL normalize)
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        cfg = AutoConfig.from_pretrained(self.model_id, local_files_only=local_files_only)
        if hasattr(cfg, "vision_config"):
            cfg.vision_config = None
        if hasattr(cfg, "audio_config"):
            cfg.audio_config = None
        self._hf_tok = AutoTokenizer.from_pretrained(
            self.model_id, local_files_only=local_files_only
        )
        self._hf_model = AutoModel.from_pretrained(
            self.model_id,
            config=cfg,
            dtype=dtype,
            local_files_only=local_files_only,
        ).to(self.device)
        self._hf_model.eval()
        self._backend_name = "transformers"

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def backend_name(self) -> str:
        return self._backend_name

    def _encode_raw_texts(self, formatted_texts: Sequence[str]) -> list[list[float]]:
        if not formatted_texts:
            return []
        if self._st_model is not None:
            vecs = self._st_model.encode(
                list(formatted_texts),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [truncate_and_normalize(row.tolist(), self._dim) for row in vecs]

        torch = self._torch
        with torch.inference_mode():
            batch = self._hf_tok(
                list(formatted_texts),
                padding=True,
                truncation=True,
                max_length=2048,
                return_tensors="pt",
            ).to(self.device)
            out = self._hf_model(**batch)
            hidden = out.last_hidden_state.float()
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            rows = pooled.cpu().tolist()
        return [truncate_and_normalize(row, self._dim) for row in rows]

    def encode_query(self, text: str) -> list[float]:
        return self._encode_raw_texts([format_query_prompt(text)])[0]

    def encode_document(self, text: str, *, title: str = "") -> list[float]:
        return self._encode_raw_texts([format_document_prompt(text, title=title)])[0]

    def encode_documents(self, items: Sequence[tuple[str, str]]) -> list[list[float]]:
        formatted = [format_document_prompt(text, title=title) for title, text in items]
        return self._encode_raw_texts(formatted)


_WS_PUNCT_RE = re.compile(r"[\s、。,.!?！？「」『』()（）\[\]:：/\\]+")


class HashNGramEmbeddingProvider:
    """Deterministic zero-dependency Japanese/English n-gram hash embedder for unit tests."""

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        cleaned = _WS_PUNCT_RE.sub(" ", text.lower()).strip()
        vec = [0.0] * self._dim
        if not cleaned:
            return vec
        # Word-level + character 2-gram and 3-gram signed hashing
        features: list[str] = []
        for tok in cleaned.split(" "):
            if not tok:
                continue
            features.append(f"w:{tok}")
            if len(tok) >= 2:
                features.extend(f"2:{tok[i : i + 2]}" for i in range(len(tok) - 1))
            if len(tok) >= 3:
                features.extend(f"3:{tok[i : i + 3]}" for i in range(len(tok) - 2))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % self._dim
            sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
            vec[idx] += sign
        return l2_normalize(vec)

    def encode_query(self, text: str) -> list[float]:
        return self._embed(text)

    def encode_document(self, text: str, *, title: str = "") -> list[float]:
        combined = f"{title} {text}".strip() if title else text
        return self._embed(combined)

    def encode_documents(self, items: Sequence[tuple[str, str]]) -> list[list[float]]:
        return [self.encode_document(text, title=title) for title, text in items]
