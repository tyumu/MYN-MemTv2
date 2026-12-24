"""Minimal HTTP client for standard llama-server (llama.cpp) implementing `LLMGateway`."""

from __future__ import annotations

import json
import time
import urllib.request
from collections.abc import Mapping
from typing import Any

from mvp.ports import ChatResult


class LlamaServerClient:
    """Zero-dependency client for llama-server with cache_prompt + slot save/restore."""

    def __init__(self, base_url: str = "http://127.0.0.1:8080", timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request_json(
        self, method: str, path: str, payload: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], float]:
        url = f"{self.base_url}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return (json.loads(body) if body.strip() else {}), wall_ms

    def health(self) -> dict[str, Any]:
        data, _ = self._request_json("GET", "/health")
        return data

    def slots(self) -> list[dict[str, Any]]:
        data, _ = self._request_json("GET", "/slots")
        return data if isinstance(data, list) else []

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
        # llama-server does not support per-request dynamic steering or LoRA toggle;
        # extra parameters are accepted for LLMGateway protocol compatibility.
        _ = (steering_axes, steer_from_message_idx, enable_lora)
        payload: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": cache_prompt,
            "id_slot": id_slot,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        data, wall_ms = self._request_json("POST", "/v1/chat/completions", payload)
        choices = data.get("choices") or []
        content = ""
        if choices:
            msg = choices[0].get("message") or {}
            content = (msg.get("content") or "").strip()
        timings = data.get("timings") or {}
        return ChatResult(
            content=content,
            prompt_n=int(timings.get("prompt_n", 0)),
            cache_n=int(timings.get("cache_n", 0)),
            prompt_ms=round(float(timings.get("prompt_ms", 0.0)), 2),
            predicted_n=int(timings.get("predicted_n", 0)),
            predicted_ms=round(float(timings.get("predicted_ms", 0.0)), 2),
            wall_ms=wall_ms,
            raw=data,
        )

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        return self._request_json(
            "POST", f"/slots/{id_slot}?action=save", {"filename": filename}
        )

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        return self._request_json(
            "POST", f"/slots/{id_slot}?action=restore", {"filename": filename}
        )
