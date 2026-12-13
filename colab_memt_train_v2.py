"""MYN MemTv2 Step 3 Re-Smoke (250 steps) on Gemma 4 12B Global 8 layers.

Uses backbone pretrained Q_nope / K_nope / V_nat + low-rank LoRA deltas + pre-o_proj mixing,
with high-diversity dataset v2 (no 12-word shortcut).
"""

import inspect
import json
import math
import random
import time

import torch
import torch.nn.functional as F
import transformers
from eval_metrics import compute_delta_swap, summarize_eval
from memt_v2_block import GLOBAL_LAYERS, Gemma4MemTv2Manager, MemTv2Config
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MID = "google/gemma-4-12B-it"
TRAIN_PATH = "/content/train_10k.jsonl"
SPOT_PATH = "/content/spot_20.jsonl"
OUT_JSON = "/content/memt_v2_smoke_result.json"
OUT_WEIGHTS = "/content/memt_v2_gemma4_smoke.pt"

TOTAL_STEPS = 250
LR = 3.0e-4
WARMUP = 25
LAMBDA_DISTILL = 1.0
LAMBDA_WGATE = 0.5
POS_WEIGHT = 8.0


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


t0 = time.time()
print("Loading:", MID, "transformers=", transformers.__version__, flush=True)
tok = AutoTokenizer.from_pretrained(MID)
tmpl_sig = inspect.signature(tok.apply_chat_template)
HAS_THINKING = "enable_thinking" in tmpl_sig.parameters

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)", flush=True)

if vram_gb >= 35.0:
    model = AutoModelForCausalLM.from_pretrained(
        MID, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    compute_dt = torch.bfloat16
else:
    compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dt,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MID, quantization_config=bnb_cfg, device_map={"": 0}, attn_implementation="sdpa"
    )

for p in model.parameters():
    p.requires_grad = False
model.eval()
model.gradient_checkpointing_enable()
model.config.use_cache = False
dev = next(model.parameters()).device

tf_layers = model.model.language_model.layers if hasattr(model.model, "language_model") else model.model.layers

memt_cfg = MemTv2Config()
memt = Gemma4MemTv2Manager(memt_cfg).to(device=dev, dtype=compute_dt)
n_params = sum(p.numel() for p in memt.parameters())
print(f"MemTv2 params: {n_params:,} | state_fp16={memt_cfg.state_bytes_fp16 / (1024**2):.1f} MiB", flush=True)

stop_ids = [tok.eos_token_id]
turn_id = tok.convert_tokens_to_ids("<turn|>")
if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in stop_ids:
    stop_ids.append(turn_id)


def render(msgs: list[dict], add_gen: bool) -> str:
    kw = {"tokenize": False, "add_generation_prompt": add_gen}
    if HAS_THINKING:
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, **kw)


@torch.no_grad()
def compute_backbone_qkv(attn_mod, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract pretrained position-free q_nope [B,T,Q,D], k_nope [B,T,G,D], v_nat [B,T,G,D] from Gemma 4 Global attn."""
    bsz, seq_len, _ = h.shape
    q_heads, g_heads, d = memt_cfg.num_q_heads, memt_cfg.num_kv_heads, memt_cfg.head_dim
    q = attn_mod.q_proj(h).view(bsz, seq_len, q_heads, d)
    if hasattr(attn_mod, "q_norm") and attn_mod.q_norm is not None:
        q = attn_mod.q_norm(q)
    k = attn_mod.k_proj(h).view(bsz, seq_len, g_heads, d)
    k_normed = attn_mod.k_norm(k) if (hasattr(attn_mod, "k_norm") and attn_mod.k_norm is not None) else k
    if hasattr(attn_mod, "v_proj") and attn_mod.v_proj is not None:
        v = attn_mod.v_proj(h).view(bsz, seq_len, g_heads, d)
    else:
        v = k  # Gemma 4 Global layer k_eq_v=True
    if hasattr(attn_mod, "v_norm") and attn_mod.v_norm is not None:
        v = attn_mod.v_norm(v)
    return q.detach(), k_normed.detach(), v.detach()


def encode_context_with_mask(ctx_text: str, value_spans: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    if not ctx_text:
        return torch.zeros((1, 0), dtype=torch.long, device=dev), torch.zeros((1, 0, 1), dtype=torch.float32, device=dev)
    full_str = render([{"role": "user", "content": ctx_text}], add_gen=False)
    ctx_offset = full_str.find(ctx_text)
    enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    mask = [0.0] * len(ids)
    if ctx_offset >= 0 and value_spans:
        shifted = [(ctx_offset + s, ctx_offset + e) for s, e in value_spans]
        for i, (ts, te) in enumerate(offsets):
            if te <= ts:
                continue
            for vs, ve in shifted:
                if ts < ve and te > vs:
                    mask[i] = 1.0
                    break
    return (
        torch.tensor([ids], dtype=torch.long, device=dev),
        torch.tensor([mask], dtype=torch.float32, device=dev).unsqueeze(-1),
    )


def extract_context_features(ctx_ids: torch.Tensor) -> dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    captured: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    handles = []

    def make_pre(idx: int):
        def _hook(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None).detach()
            _, k_nope, v_nat = compute_backbone_qkv(mod, h)
            captured[idx] = (h, k_nope, v_nat)
        return _hook

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
    try:
        with torch.no_grad():
            model(input_ids=ctx_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


def extract_teacher_pre_o(ctx_text: str, q_text: str, ans_text: str) -> dict[int, torch.Tensor]:
    """Capture teacher's pre-o_proj attention output on query+answer tokens (full context)."""
    msgs = []
    if ctx_text:
        msgs.append({"role": "user", "content": ctx_text})
        msgs.append({"role": "assistant", "content": "了解、覚えたよ。"})
    msgs.append({"role": "user", "content": q_text})
    ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
    full_ids = torch.tensor(
        [tok(render(msgs, add_gen=True), add_special_tokens=False)["input_ids"] + ans_ids],
        dtype=torch.long,
        device=dev,
    )
    q_only_len = len(tok(render([{"role": "user", "content": q_text}], add_gen=True), add_special_tokens=False)["input_ids"]) + len(ans_ids)

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_pre_o(idx: int):
        def _hook(_mod, args):
            captured[idx] = args[0][:, -q_only_len:, :].detach()
        return _hook

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_pre_o(idx)))
    try:
        with torch.no_grad():
            model(input_ids=full_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured


def commit_episode(ctx_text: str, value_spans: list[list[int]]) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    states = memt.init_states(1, dev, compute_dt)
    ctx_ids, target_mask = encode_context_with_mask(ctx_text, value_spans)
    if ctx_ids.shape[1] == 0:
        return states, torch.tensor(0.0, device=dev)
    feats = extract_context_features(ctx_ids)
    w_losses = []
    pw = torch.tensor([POS_WEIGHT], device=dev)
    for idx in GLOBAL_LAYERS:
        h, k_nope, v_nat = feats[idx]
        new_s, eta_logits = memt.blocks[str(idx)].commit(h, k_nope, v_nat, states[idx])
        states[idx] = new_s
        w_losses.append(F.binary_cross_entropy_with_logits(eta_logits.float(), target_mask.expand_as(eta_logits).float(), pos_weight=pw))
    return states, torch.stack(w_losses).mean()


def run_student_recall(
    q_text: str,
    ans_text: str,
    states: dict[int, torch.Tensor],
    teacher_pre_o: dict[int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    p_ids = tok(render([{"role": "user", "content": q_text}], add_gen=True), add_special_tokens=False)["input_ids"]
    ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
    f_ids = p_ids + ans_ids
    p_len = len(p_ids)
    ids_t = torch.tensor([f_ids], dtype=torch.long, device=dev)
    labels = torch.tensor([[-100] * p_len + ans_ids], dtype=torch.long, device=dev)

    q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    distill_losses: list[torch.Tensor] = []
    handles = []

    def make_attn_pre(idx: int):
        def _pre(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            q_nope, _, _ = compute_backbone_qkv(mod, h)
            q_cache[idx] = (h, q_nope)
        return _pre

    def make_o_pre(idx: int):
        def _pre_o(_mod, args):
            attn_pre_o = args[0]
            h, q_nope = q_cache[idx]
            mixed = memt.blocks[str(idx)].read_and_mix(h, q_nope, attn_pre_o, states[idx])
            if teacher_pre_o is not None and idx in teacher_pre_o:
                t_ref = teacher_pre_o[idx]
                if t_ref.shape[1] == mixed.shape[1]:
                    distill_losses.append(F.mse_loss(mixed.float(), t_ref.float()))
            return (mixed,) + args[1:]
        return _pre_o

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True))
        handles.append(tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx)))
    try:
        out = model(input_ids=ids_t, labels=labels, use_cache=False)
        lm_loss = out.loss
        first_logp = float(F.log_softmax(out.logits[0, p_len - 1].float(), dim=-1)[f_ids[p_len]].item())
    finally:
        for h in handles:
            h.remove()

    distill = torch.stack(distill_losses).mean() if distill_losses else torch.tensor(0.0, device=dev)
    return lm_loss, distill, first_logp


@torch.no_grad()
def eval_delta_swap(spot_rows: list[dict]) -> float:
    memt.eval()
    non_empty = [r for r in spot_rows if r["context"] and not r["abstain"]]
    cached = [commit_episode(r["context"], r["value_spans"])[0] for r in non_empty]
    lp_c, lp_s = [], []
    n = len(non_empty)
    for i, r in enumerate(non_empty):
        _, _, lc = run_student_recall(r["query"], r["answer"], cached[i])
        _, _, ls = run_student_recall(r["query"], r["answer"], cached[(i + 1) % n])
        lp_c.append(lc)
        lp_s.append(ls)
    return compute_delta_swap(lp_c, lp_s)


@torch.no_grad()
def eval_spot_generate(spot_rows: list[dict]) -> tuple[dict, list[dict]]:
    memt.eval()
    out_rows = []
    for r in spot_rows:
        st, _ = commit_episode(r["context"], r["value_spans"])
        cur_ids = tok(render([{"role": "user", "content": r["query"]}], add_gen=True), add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        q_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        handles = []

        def make_attn_pre(idx: int):
            def _pre(mod, args, kwargs):
                h = kwargs.get("hidden_states", args[0] if args else None)
                q_nope, _, _ = compute_backbone_qkv(mod, h)
                q_cache[idx] = (h, q_nope)
            return _pre

        def make_o_pre(idx: int):
            def _pre_o(_mod, args):
                h, q_nope = q_cache[idx]
                mixed = memt.blocks[str(idx)].read_and_mix(h, q_nope, args[0], st[idx])
                return (mixed,) + args[1:]
            return _pre_o

        for idx in GLOBAL_LAYERS:
            handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_attn_pre(idx), with_kwargs=True))
            handles.append(tf_layers[idx].self_attn.o_proj.register_forward_pre_hook(make_o_pre(idx)))
        gen_toks = []
        try:
            for _ in range(18):
                logits = model(input_ids=cur_ids, use_cache=False).logits
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                if tid in stop_ids:
                    break
                gen_toks.append(tid)
                cur_ids = torch.cat([cur_ids, nxt], dim=1)
        finally:
            for h in handles:
                h.remove()
        pred = tok.decode(gen_toks, skip_special_tokens=True).strip()
        out_rows.append({"id": r["id"], "category": r["category"], "answer": r["answer"], "abstain": r["abstain"], "pred": pred})
    return summarize_eval(out_rows), out_rows


train_rows = load_jsonl(TRAIN_PATH)
spot_rows = load_jsonl(SPOT_PATH)
ds0 = eval_delta_swap(spot_rows)
sp0_sum, _ = eval_spot_generate(spot_rows)
print(f"[Step 0] delta_swap={ds0:+.4f} | spot-20={sp0_sum['hits']}/{sp0_sum['total']} ({sp0_sum['acc']*100:.1f}%)", flush=True)

opt = torch.optim.AdamW(memt.parameters(), lr=LR, weight_decay=0.01)
history = [{"step": 0, "delta_swap": ds0, "spot_acc": sp0_sum["acc"]}]

rng = random.Random(20261208)
order = list(range(len(train_rows)))
rng.shuffle(order)

memt.train()
GA = 2
running = {"lm": 0.0, "distill": 0.0, "wgate": 0.0, "cnt": 0}
for step in range(1, TOTAL_STEPS + 1):
    if step <= WARMUP:
        cur_lr = LR * (step / WARMUP)
    else:
        prog = (step - WARMUP) / max(1, TOTAL_STEPS - WARMUP)
        cur_lr = LR * 0.1 + 0.9 * LR * 0.5 * (1.0 + math.cos(math.pi * prog))
    for g in opt.param_groups:
        g["lr"] = cur_lr

    opt.zero_grad()
    for micro in range(GA):
        row = train_rows[order[((step - 1) * GA + micro) % len(order)]]
        t_pre_o = extract_teacher_pre_o(row["context"], row["query"], row["answer"])
        states, wgate_loss = commit_episode(row["context"], row["value_spans"])
        lm_loss, distill_loss, _ = run_student_recall(row["query"], row["answer"], states, teacher_pre_o=t_pre_o)
        loss = (lm_loss + LAMBDA_DISTILL * distill_loss + LAMBDA_WGATE * wgate_loss) / GA
        loss.backward()
        running["lm"] += float(lm_loss.detach())
        running["distill"] += float(distill_loss.detach())
        running["wgate"] += float(wgate_loss.detach())
        running["cnt"] += 1

    torch.nn.utils.clip_grad_norm_(memt.parameters(), 1.0)
    opt.step()

    if step % 25 == 0:
        c = max(1, running["cnt"])
        print(
            f"[Step {step:3d}/{TOTAL_STEPS}] lr={cur_lr:.2e} "
            f"lm={running['lm']/c:.4f} distill={running['distill']/c:.4f} wgate={running['wgate']/c:.4f}",
            flush=True,
        )
        running = {"lm": 0.0, "distill": 0.0, "wgate": 0.0, "cnt": 0}

    if step % 50 == 0:
        ds = eval_delta_swap(spot_rows)
        print(f"  >>> [Eval Step {step}] delta_swap={ds:+.4f}", flush=True)
        history.append({"step": step, "delta_swap": ds})
        memt.train()

sp_end_sum, sp_end_rows = eval_spot_generate(spot_rows)
history[-1]["spot_acc"] = sp_end_sum["acc"]
print(f"[Final Step {TOTAL_STEPS}] spot-20={sp_end_sum['hits']}/{sp_end_sum['total']} ({sp_end_sum['acc']*100:.1f}%) | by_cat={json.dumps(sp_end_sum['by_category'], ensure_ascii=False)}", flush=True)
for r in sp_end_rows[:8]:
    print(f"   ex [{r['category']}]: ans={r['answer']!r} pred={r['pred']!r}", flush=True)

torch.save({"cfg": memt_cfg.__dict__, "state_dict": memt.state_dict()}, OUT_WEIGHTS)
res = {
    "model": MID,
    "architecture": "MemTv2 (backbone Q/K/V + LoRA deltas + pre-o_proj mix)",
    "total_steps": TOTAL_STEPS,
    "n_memt_params": n_params,
    "history": history,
    "spot_step0": sp0_sum,
    "spot_final": sp_end_sum,
    "spot_final_rows": sp_end_rows,
    "elapsed_sec": round(time.time() - t0, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("DONE! Saved", OUT_JSON, OUT_WEIGHTS, "elapsed=", res["elapsed_sec"], "s", flush=True)
