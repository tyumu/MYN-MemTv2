"""Comprehensive CPU unit tests for ExLlamaV3Gateway, EmbeddingGemma 2 port, affect afterglow,
power-law forgetting, spacing-effect rehearsal, and all Carbon Audit C-1..C-4 / W-1..W-5 fixes.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mvp.affect_engine import (
    clamp_steering_axes,
    compose_turn_steering,
    compute_activation,
    compute_affective_arousal,
    compute_embedding_surprise,
    compute_vividness,
    filter_affective_axes,
)
from mvp.embedding_provider import (
    HashNGramEmbeddingProvider,
    cosine_similarity,
    format_document_prompt,
    format_query_prompt,
    pack_embedding,
    truncate_and_normalize,
    unpack_embedding,
)
from mvp.exl3_gateway import (
    GatewaySteeringState,
    apply_mode_c_steering,
    build_gemma4_messages_prompt,
    clean_gemma4_text,
)
from mvp.extractor import MemoryExtractor
from mvp.memory_store import MemoryStore
from mvp.orchestrator import SessionOrchestrator
from mvp.ports import (
    ChatResult,
    EmbeddingProvider,
    LLMGateway,
    MemoryRepository,
    RuntimeFingerprint,
)
from mvp.prompt_formatter import SCOPED_SYS_RULES


class _PurePyTensor:
    """Zero-dependency 3D tensor double supporting masked boundary addition."""

    def __init__(self, data: list[list[list[float]]]) -> None:
        self.data = data
        self.shape = (len(data), len(data[0]), len(data[0][0]))
        self.device = "cpu"
        self.dtype = float

    def __add__(self, other: Any) -> _PurePyTensor:
        out = []
        for b in range(self.shape[0]):
            ob = []
            for s in range(self.shape[1]):
                os_idx = 0 if other.shape[1] == 1 else s
                ob.append([self.data[b][s][d] + other.data[0][os_idx][d] for d in range(self.shape[2])])
            out.append(ob)
        return _PurePyTensor(out)

    def add_masked(self, other: _PurePyTensor, mask: list[float]) -> _PurePyTensor:
        out = []
        for b in range(self.shape[0]):
            ob = []
            for s in range(self.shape[1]):
                m = mask[s]
                ob.append([self.data[b][s][d] + m * other.data[0][0][d] for d in range(self.shape[2])])
            out.append(ob)
        return _PurePyTensor(out)


class _RecordingGateway:
    """LLMGateway fake recording steering_axes, steer_from_message_idx, and enable_lora."""

    def __init__(self, responses: list[str] | None = None) -> None:
        self.responses = list(responses or [])
        self.calls: list[dict[str, Any]] = []

    def health(self) -> dict[str, Any]:
        return {"status": "ok", "backend": "recording_mock"}

    def slots(self) -> list[dict[str, Any]]:
        return [{"id": 0, "state": 0}]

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
        self.calls.append(
            {
                "messages": [dict(m) for m in messages],
                "max_tokens": max_tokens,
                "temperature": temperature,
                "cache_prompt": cache_prompt,
                "steering_axes": dict(steering_axes) if steering_axes else None,
                "steer_from_message_idx": steer_from_message_idx,
                "enable_lora": enable_lora,
            }
        )
        content = self.responses.pop(0) if self.responses else "了解です。"
        return ChatResult(content, 40, 3600, 12.0, 16, 40.0, 52.0, {})

    def save_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        return {"id_slot": id_slot, "filename": filename}, 0.0

    def restore_slot(self, filename: str, *, id_slot: int = 0) -> tuple[dict[str, Any], float]:
        return {"id_slot": id_slot, "filename": filename}, 0.0


def test_physiological_vs_affective_separation_and_safety_clamping() -> None:
    # Pure physiological fatigue must NOT inflate affective arousal or be saved as affect
    assert compute_affective_arousal({"sleepy_tone": 2.5, "hunger": 4.0}) == 0.0
    assert filter_affective_axes({"sleepy_tone": 2.5, "hunger": 3.0, "happy": -2.0}) == {"happy": -2.0}

    # Vividness synergy: boring vs surprising+emotional
    v_boring = compute_vividness(arousal=0.0, surprise=0.1)
    v_intense = compute_vividness(arousal=0.85, surprise=0.85)
    assert 0.15 <= v_boring <= 0.30
    assert v_intense >= 0.85

    # Hard per-axis safety clamp prevents repetition-collapse alpha ranges
    clamped = compose_turn_steering(
        {"happy": -3.0, "frustration": 2.0, "hunger": 3.0, "sleepy_tone": 2.4},
        {"happy": -2.5, "frustration": 1.8},
    )
    assert clamped["happy"] == -3.5
    assert clamped["frustration"] == 2.5
    assert clamped["sleepy_tone"] == 2.4
    assert "hunger" not in clamped
    assert clamp_steering_axes({"angry2": 3.0}) == {"frustration": 2.5}


def test_power_law_decay_spacing_rehearsal_and_reconsolidation(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "decay.db")
    try:
        assert isinstance(store, MemoryRepository)
        t0 = 1_700_000_000.0
        # Boring fact (V_e=0.25) vs vivid fact (V_e=0.85)
        id_boring = store.add_fact(
            "今日は少し曇りだった。",
            layer="base",
            vividness=0.25,
            affect_axes={"sleepy_tone": 2.0},  # physiological -> stripped
            now=t0,
        )
        id_vivid = store.add_fact(
            "金沢旅行で抹茶パフェの金箔を吹き飛ばした。",
            entity="金沢旅行",
            attr="episode",
            value="金箔",
            layer="base",
            vividness=0.85,
            affect_axes={"happy": -3.0, "sleepy_tone": 2.5},  # only happy kept
            now=t0,
        )

        # Verify physiological axis stripped at persistence boundary
        recs = {r.id: r for r in store.list_facts()}
        assert recs[id_boring].affect_dict() == {}
        assert recs[id_vivid].affect_dict() == {"happy": -3.0}

        # 30 days later: boring fades below tau=0.10, vivid stays well above tau=0.10
        t_30d = t0 + 30 * 86400.0
        assert compute_activation(0.25, 30.0) < 0.10
        assert compute_activation(0.85, 30.0) > 0.30
        epoch_facts = store.list_active_epoch_facts(layer="base", now=t_30d, min_activation=0.10)
        assert [f.id for f in epoch_facts] == [id_vivid]
        # Original boring fact is PERMANENTLY retained in SQLite (non-destructive forgetting)
        assert len(store.list_facts(layer="base", active_only=True)) == 2

        # Immediate repetition at dt=0 gives negligible strength boost
        r_imm = store.record_rehearsal(id_boring, similarity=0.95, now=t0)
        assert r_imm is not None and r_imm.recall_count == 0

        # Spaced recall after 10 days strengthens S_m and flattens decay_beta + reconsolidates affect
        r_spaced = store.record_rehearsal(
            id_vivid,
            similarity=0.90,
            now=t0 + 10 * 86400.0,
            current_affect={"happy": 3.5, "sleepy_tone": 2.0},
            current_arousal=0.8,
        )
        assert r_spaced is not None
        assert r_spaced.strength > 0.85
        assert r_spaced.decay_beta < 0.35
        assert r_spaced.recall_count == 1
        # Affect gently shifted toward warmer happy (+3.5) without storing sleepy_tone
        assert r_spaced.affect_dict()["happy"] > -3.0
        assert "sleepy_tone" not in r_spaced.affect_dict()
    finally:
        store.close()


def test_embedding_utilities_and_hash_provider() -> None:
    emb = HashNGramEmbeddingProvider(dim=256)
    assert isinstance(emb, EmbeddingProvider)
    assert emb.dim == 256
    assert format_query_prompt("金沢旅行") == "task: search result | query: 金沢旅行"
    assert format_document_prompt("湯呑みを買った", title="金沢旅行") == "title: 金沢旅行 | text: 湯呑みを買った"
    assert format_document_prompt("湯呑みを買った") == "title: none | text: 湯呑みを買った"

    v_q = emb.encode_query("金沢旅行で湯呑みを買った話")
    v_rel = emb.encode_document("金沢駅でお母さん向けに九谷焼の湯呑みを買った。", title="金沢旅行")
    v_unrel = emb.encode_document("ProxmoxサーバーのNVMe温度が46℃に下がった。", title="サーバー")
    assert cosine_similarity(v_q, v_rel) > cosine_similarity(v_q, v_unrel)

    blob = pack_embedding(v_rel)
    assert len(blob) == 256 * 4
    unpacked = unpack_embedding(blob)
    assert abs(cosine_similarity(v_rel, unpacked) - 1.0) < 1e-6

    mrl128 = truncate_and_normalize(v_rel, 128)
    assert len(mrl128) == 128
    assert abs(sum(x * x for x in mrl128) - 1.0) < 1e-5


def test_carbon_c1_extractor_candidate_budget_and_neutral_lora_off(tmp_path: Path) -> None:
    """Carbon Audit C-1 & W-2: 200-fact DB must stay <= 1,200 chars & call with enable_lora=False."""
    store = MemoryStore(tmp_path / "c1.db")
    emb = HashNGramEmbeddingProvider(dim=256)
    try:
        target_id = store.add_fact(
            "カズキのロッカー番号は9939番だよ。",
            entity="カズキ",
            attr="pin",
            value="9939",
            layer="base",
            embedding=emb.encode_document("カズキのロッカー番号は9939番だよ。", title="カズキ"),
        )
        # Seed 200 unrelated noise facts
        for i in range(200):
            txt = f"人物{i:03d}は毎週木曜日に公園でジョギングをしていて、特技は工作{i:03d}番だよ。"
            store.add_fact(
                txt,
                entity=f"人物{i:03d}",
                attr="hobby",
                value=f"工作{i:03d}",
                layer="base",
                embedding=emb.encode_document(txt, title=f"人物{i:03d}"),
            )

        gw = _RecordingGateway(
            [
                '{"ops": [{"op": "ADD", "entity": "カズキ", "attr": "pin", "value": "7412", "text": "カズキのロッカー番号は7412番に変わった。"}]}'
            ]
        )
        ext = MemoryExtractor(store, gw, embedder=emb, max_candidate_facts=10, max_existing_chars=1200)
        rep = ext.extract_and_apply(
            "カズキのロッカー番号、9939番から7412番に変わったんだって。",
            "了解、7412番だね。",
            current_axes={"happy": 2.5, "sleepy_tone": 2.0},
        )
        assert rep.parse_error is None
        assert rep.candidate_fact_count <= 10
        assert rep.candidate_chars <= 1200
        # Target fact must be retrieved despite 200 distractors
        sent_user = gw.calls[0]["messages"][1]["content"]
        assert f"[{target_id}]" in sent_user
        # Neutral curator contract: no steering, LoRA disabled, cache_prompt=False
        assert gw.calls[0]["steering_axes"] is None
        assert gw.calls[0]["enable_lora"] is False
        assert gw.calls[0]["cache_prompt"] is False

        # Overwrite detected -> has_pending_overwrites True + high vividness + embedding persisted + sleepy stripped
        assert store.has_pending_overwrites is True
        deltas = store.list_facts(layer="delta", active_only=True)
        assert len(deltas) == 1
        assert deltas[0].has_embedding is True
        assert deltas[0].vividness >= 0.45  # contradiction shock + affective arousal
        assert deltas[0].affect_dict() == {"happy": 2.5}
    finally:
        store.close()


def test_carbon_w4_mode_c_steering_boundary_1tok_guard_and_cleaner() -> None:
    """Carbon Audit W-4 & S-3: CPU-only test covering boundary mask, 1-tok prefill guard, and code indentation."""
    vec = _PurePyTensor([[[1.0, 2.0, 3.0]]])
    state = GatewaySteeringState(active=True, layer_vecs={24: vec}, steer_token_start=100)

    # 1. Prefill chunk straddling base/suffix boundary [98, 99, 100, 101]
    hidden = _PurePyTensor([[[0.0, 0.0, 0.0] for _ in range(4)]])
    out = apply_mode_c_steering(
        hidden, 24, {"prefill": True, "positions": [98, 99, 100, 101]}, state, track_layer=24
    )
    assert out.data[0][0] == [0.0, 0.0, 0.0]
    assert out.data[0][1] == [0.0, 0.0, 0.0]
    assert out.data[0][2] == [1.0, 2.0, 3.0]
    assert out.data[0][3] == [1.0, 2.0, 3.0]
    assert state.prefill_injected_tokens == 2

    # 2. 1-token Prefill chunk WITHOUT `prefill` flag but pos < cutoff must be skipped!
    one_tok = _PurePyTensor([[[0.0, 0.0, 0.0]]])
    out_1tok_base = apply_mode_c_steering(
        one_tok, 24, {"positions": [50]}, state, track_layer=24
    )
    assert out_1tok_base.data[0][0] == [0.0, 0.0, 0.0]

    # 3. Real decode step at pos >= cutoff injects +vec
    out_dec = apply_mode_c_steering(
        one_tok, 24, {"positions": [120]}, state, track_layer=24
    )
    assert out_dec.data[0][0] == [1.0, 2.0, 3.0]
    assert state.decode_injected_tokens == 1

    # 4. Missing positions on Prefill logs & increments fallback counter (no silent mystery skip)
    out_missing = apply_mode_c_steering(hidden, 24, {"prefill": True}, state, track_layer=24)
    assert out_missing.data == hidden.data
    assert state.position_fallback_skips == 1

    # 5. Non-destructive Gemma 4 cleaner preserves code indentation and newlines (Carbon S-3)
    code_raw = "<|channel>thought\n内部思考<channel|>```python\ndef f():\n    return 42\n```<turn|>"
    cleaned = clean_gemma4_text(code_raw)
    assert "    return 42" in cleaned
    assert "\ndef f():\n" in cleaned

    # 6. Official prompt formatter
    prompt = build_gemma4_messages_prompt(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
        enable_thinking=False,
    )
    assert prompt.endswith("<|turn>model\n<|channel>thought\n<channel|>")


def test_carbon_c2_c4_orchestrator_afterglow_fixed_epoch_and_distribution_safety(tmp_path: Path) -> None:
    """End-to-end test: slot_manager=None, silent afterglow, steer_from_message_idx, non-destructive compact, and distribution export."""
    store = MemoryStore(tmp_path / "e2e.db")
    emb = HashNGramEmbeddingProvider(dim=256)
    try:
        # Check C-4 SCOPED_SYS_RULES update priority + zero persona/tone leakage
        assert "<memory_update>" in SCOPED_SYS_RULES
        assert "優先" in SCOPED_SYS_RULES
        assert "アシスタント" not in SCOPED_SYS_RULES

        store.add_fact(
            "去年、海辺のカフェで約束をすっぽかされてとても悲しかった。",
            entity="海辺のカフェ",
            attr="event",
            value="すっぽかし",
            layer="base",
            vividness=0.90,
            affect_axes={"happy": -3.0, "frustration": 2.0, "sleepy_tone": 2.5},
            embedding=emb.encode_document(
                "去年、海辺のカフェで約束をすっぽかされてとても悲しかった。", title="海辺のカフェ"
            ),
        )
        store.add_fact(
            "カズキのロッカー番号は9939番。",
            entity="カズキ",
            attr="pin",
            value="9939",
            layer="base",
            embedding=emb.encode_document("カズキのロッカー番号は9939番。", title="カズキ"),
        )
        store.add_internal_log("秘密の独白: 本名は山田太郎", anonymized=False)
        store.add_internal_log("匿名化済み反射パターン: のんびり相槌", anonymized=True)
        store.set_instinct("sloth", "0.85")

        fp = RuntimeFingerprint(llama_build="exl3-1.5.4", model_sha256="exl3_gemma4", n_ctx=12288)
        gw = _RecordingGateway(["OK", "海辺のカフェの話だね。", "了解。", "直近会話の要約です。", "OK"])
        assert isinstance(gw, LLMGateway)

        # Resident ExLlamaV3 mode: slot_manager=None!
        orch = SessionOrchestrator(
            store,
            gw,
            slot_manager=None,
            fingerprint=fp,
            embedder=emb,
            afterglow_sim_floor=0.10,
            afterglow_sim_ceil=0.80,
            afterglow_gain=0.80,
            rehearsal_sim_threshold=0.20,
        )
        try:
            assert orch.ensure_base_ready() == "prefilled_in_memory"
            assert orch.ensure_base_ready() == "cached_in_memory"
            epoch_prompt_before = orch.base_system_prompt

            # Inject a Delta overwrite before user turn to verify C-2 (`steer_from_message_idx` skips Delta!)
            store.add_fact(
                "カズキのロッカー番号は7412番。",
                entity="カズキ",
                attr="pin",
                value="7412",
                layer="delta",
                embedding=emb.encode_document("カズキのロッカー番号は7412番。", title="カズキ"),
            )
            assert store.has_pending_overwrites is True

            # User mentions the seaside cafe -> triggers silent emotional afterglow (NO emotion text in prompt!)
            orch.chat_turn("そういえば海辺のカフェの話、覚えてる？", state_axes={"curious": 1.0})
            chat_call = gw.calls[-1]
            # Latest message is user_text; immediately before it is `<memory_update>`
            assert chat_call["steer_from_message_idx"] == len(chat_call["messages"]) - 1
            assert "<memory_update" in chat_call["messages"][-2]["content"]
            assert chat_call["messages"][-1]["content"] == "そういえば海辺のカフェの話、覚えてる？"
            # Silent afterglow injected via steering_axes (happy negative + frustration positive + state curious)
            assert chat_call["steering_axes"] is not None
            assert chat_call["steering_axes"]["happy"] < 0.0
            assert chat_call["steering_axes"]["frustration"] > 0.0
            assert chat_call["steering_axes"]["curious"] == 1.0
            assert "sleepy_tone" not in chat_call["steering_axes"]
            assert chat_call["enable_lora"] is True
            # Prompt text must NEVER contain emotion acting instructions or numeric alpha dumps
            all_prompt_txt = json.dumps(chat_call["messages"], ensure_ascii=False)
            assert "frustration" not in all_prompt_txt
            assert "alpha" not in all_prompt_txt
            # Fixed-epoch principle: Base prompt stayed identical during chat turn
            assert orch.base_system_prompt == epoch_prompt_before

            # C-4: run_idle_maintenance compacts pending OVERWRITE while PRESERVING ongoing history via summary!
            assert orch.run_idle_maintenance(include_overwrites=True, preserve_history=True) is True
            assert store.has_pending_overwrites is False
            assert len(orch.history) == 1
            assert "<conversation_summary>" in orch.history[0]["content"]
            # Summary call must have used neutral steering=None and enable_lora=False
            summary_call = [c for c in gw.calls if c["cache_prompt"] is False][0]
            assert summary_call["steering_axes"] is None
            assert summary_call["enable_lora"] is False
            # Old 9939 fact compacted out, 7412 promoted to Base
            assert "7412" in orch.base_system_prompt
            assert "9939" not in orch.base_system_prompt

            # "○○式ゆかり" distribution safety: ZERO memories, embeddings, affect_axes, or non-anon logs
            dist = store.export_distribution_snapshot()
            dist_json = json.dumps(dist, ensure_ascii=False)
            assert "memories" not in dist
            assert "海辺のカフェ" not in dist_json
            assert "7412" not in dist_json
            assert "山田太郎" not in dist_json
            assert "frustration" not in dist_json
            assert dist["instinct_state"] == {"sloth": "0.85"}
            assert len(dist["internal_logs"]) == 1
        finally:
            orch.close()
    finally:
        store.close()


def test_sqlite_legacy_schema_auto_migration(tmp_path: Path) -> None:
    """Verify pre-existing Issue #19 SQLite databases migrate seamlessly without data loss."""
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity TEXT NOT NULL DEFAULT '',
            attr TEXT NOT NULL DEFAULT '',
            value TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL,
            layer TEXT NOT NULL CHECK(layer IN ('base', 'delta')),
            status TEXT NOT NULL CHECK(status IN ('active', 'deleted')) DEFAULT 'active',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        INSERT INTO memories (entity, attr, value, text, layer, status, created_at, updated_at)
        VALUES ('太郎', 'drink', '緑茶', '太郎の好きな飲み物は緑茶。', 'base', 'active', 1700000000.0, 1700000000.0);
        """
    )
    conn.commit()
    conn.close()

    store = MemoryStore(db_path)
    try:
        facts = store.list_facts()
        assert len(facts) == 1
        assert facts[0].entity == "太郎"
        assert facts[0].vividness == 0.30
        assert facts[0].decay_beta == 0.35
        assert facts[0].has_embedding is False
        assert compute_embedding_surprise(None, is_contradiction=True) == 0.70
    finally:
        store.close()
