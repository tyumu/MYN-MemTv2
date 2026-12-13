"""MYN MemT Step 3: Self-distillation smoke test on Gemma 4 12B (Global 8 layers).

Trains Gemma4NativeMemoryBlock on GLOBAL_LAYERS = [5, 11, 17, 23, 29, 35, 41, 47]
using 3-term loss (LM CE + Attention Distill MSE + Write-Gate BCE with value_spans)
and evaluates delta-swap at steps [0, 50, 100, 150, 200, 250] + spot-20 at step 0 & 250.
"""

import inspect
import json
import math
import random
import time

import torch
import torch.nn.functional as F
import transformers
from memt_block import GLOBAL_LAYERS, Gemma4MemTManager, MemTConfig
from eval_metrics import compute_delta_swap, summarize_eval
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MID = "google/gemma-4-12B-it"
TRAIN_PATH = "/content/train_10k.jsonl"
SPOT_PATH = "/content/spot_20.jsonl"
OUT_JSON = "/content/memt_smoke_result.json"
OUT_WEIGHTS = "/content/memt_gemma4_smoke.pt"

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

# Locate transformer layers
if hasattr(model, "model") and hasattr(model.model, "language_model"):
    tf_layers = model.model.language_model.layers
elif hasattr(model, "model") and hasattr(model.model, "layers"):
    tf_layers = model.model.layers
else:
    raise RuntimeError("Could not find transformer layers on model")

memt_cfg = MemTConfig(hidden_size=3840, num_channels=4, mem_dim=128, target_layers=GLOBAL_LAYERS)
memt = Gemma4MemTManager(memt_cfg).to(device=dev, dtype=compute_dt)
n_memt_params = sum(p.numel() for p in memt.parameters())
print(f"MemT params: {n_memt_params:,} | state_fp16={memt_cfg.state_bytes_fp16 / (1024**2):.1f} MiB", flush=True)

stop_ids = [tok.eos_token_id]
turn_id = tok.convert_tokens_to_ids("<turn|>")
if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in stop_ids:
    stop_ids.append(turn_id)


def render(msgs: list[dict], add_gen: bool) -> str:
    kw = {"tokenize": False, "add_generation_prompt": add_gen}
    if HAS_THINKING:
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, **kw)


def encode_context_with_mask(ctx_text: str, value_spans: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode context and map character-level value_spans to token-level binary Write-Gate mask."""
    if not ctx_text:
        empty_ids = torch.zeros((1, 0), dtype=torch.long, device=dev)
        empty_mask = torch.zeros((1, 0, 1), dtype=torch.float32, device=dev)
        return empty_ids, empty_mask
    full_str = render([{"role": "user", "content": ctx_text}], add_gen=False)
    ctx_offset = full_str.find(ctx_text)
    enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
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


def extract_context_hidden(ctx_ids: torch.Tensor) -> dict[int, torch.Tensor]:
    """Run frozen base model on context (no_grad) and capture self_attn input hidden states."""
    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_pre(idx: int):
        def _hook(_mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            captured[idx] = h.detach()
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


def extract_teacher_attn_and_logits(ctx_text: str, q_text: str, ans_text: str) -> tuple[dict[int, torch.Tensor], int]:
    """Run frozen teacher (context + query + answer) in no_grad and capture Global self_attn outputs on query+answer."""
    msgs = []
    if ctx_text:
        msgs.append({"role": "user", "content": ctx_text})
        msgs.append({"role": "assistant", "content": "了解、覚えたよ。"})
    msgs.append({"role": "user", "content": q_text})
    full_prompt = render(msgs, add_gen=True)
    ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
    full_ids_list = tok(full_prompt, add_special_tokens=False)["input_ids"] + ans_ids

    q_only_prompt = render([{"role": "user", "content": q_text}], add_gen=True)
    q_only_len = len(tok(q_only_prompt, add_special_tokens=False)["input_ids"]) + len(ans_ids)
    full_ids = torch.tensor([full_ids_list], dtype=torch.long, device=dev)

    captured: dict[int, torch.Tensor] = {}
    handles = []

    def make_post(idx: int):
        def _hook(_mod, _args, output):
            out_t = output[0] if isinstance(output, tuple) else output
            captured[idx] = out_t[:, -q_only_len:, :].detach()
        return _hook

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_hook(make_post(idx)))
    try:
        with torch.no_grad():
            model(input_ids=full_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return captured, q_only_len


def commit_episode(ctx_text: str, value_spans: list[list[int]]) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Commit context into MemT states and return (states, wgate_loss)."""
    states = memt.init_states(1, dev, compute_dt)
    ctx_ids, target_mask = encode_context_with_mask(ctx_text, value_spans)
    if ctx_ids.shape[1] == 0:
        return states, torch.tensor(0.0, device=dev)
    h_ctx = extract_context_hidden(ctx_ids)
    w_losses = []
    pw = torch.tensor([POS_WEIGHT], device=dev)
    for idx in GLOBAL_LAYERS:
        new_s, w_logits = memt.blocks[str(idx)].commit(h_ctx[idx], states[idx])
        states[idx] = new_s
        t_mask = target_mask.expand_as(w_logits)
        w_losses.append(F.binary_cross_entropy_with_logits(w_logits.float(), t_mask.float(), pos_weight=pw))
    return states, torch.stack(w_losses).mean()


def run_student_recall(
    q_text: str,
    ans_text: str,
    states: dict[int, torch.Tensor],
    teacher_attns: dict[int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Forward query+answer WITHOUT context, injecting MemT readouts on Global 8 layers."""
    prompt_str = render([{"role": "user", "content": q_text}], add_gen=True)
    p_ids = tok(prompt_str, add_special_tokens=False)["input_ids"]
    ans_ids = tok(ans_text, add_special_tokens=False)["input_ids"] + [stop_ids[-1]]
    f_ids = p_ids + ans_ids
    p_len = len(p_ids)
    ids_t = torch.tensor([f_ids], dtype=torch.long, device=dev)
    labels = torch.tensor([[-100] * p_len + f_ids[p_len:]], dtype=torch.long, device=dev)

    h_inputs: dict[int, torch.Tensor] = {}
    distill_losses: list[torch.Tensor] = []
    handles = []

    def make_pre(idx: int):
        def _pre(_mod, args, kwargs):
            h_inputs[idx] = kwargs.get("hidden_states", args[0] if args else None)
        return _pre

    def make_post(idx: int):
        def _post(_mod, _args, output):
            out_t = output[0] if isinstance(output, tuple) else output
            mem_out = memt.blocks[str(idx)].read(h_inputs[idx], states[idx])
            new_out = out_t + mem_out
            if teacher_attns is not None and idx in teacher_attns:
                t_ref = teacher_attns[idx]
                if t_ref.shape[1] == new_out.shape[1]:
                    distill_losses.append(F.mse_loss(new_out.float(), t_ref.float()))
            if isinstance(output, tuple):
                return (new_out,) + output[1:]
            return new_out
        return _post

    for idx in GLOBAL_LAYERS:
        handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
        handles.append(tf_layers[idx].self_attn.register_forward_hook(make_post(idx)))

    try:
        out = model(input_ids=ids_t, labels=labels, use_cache=False)
        lm_loss = out.loss
        # First answer token log-prob for delta-swap
        first_ans_tok = f_ids[p_len]
        first_logp = float(F.log_softmax(out.logits[0, p_len - 1].float(), dim=-1)[first_ans_tok].item())
    finally:
        for h in handles:
            h.remove()

    distill = torch.stack(distill_losses).mean() if distill_losses else torch.tensor(0.0, device=dev)
    return lm_loss, distill, first_logp


@torch.no_grad()
def eval_delta_swap(spot_rows: list[dict]) -> float:
    memt.eval()
    non_empty = [r for r in spot_rows if r["context"] and not r["abstain"]]
    cached_states = []
    for r in non_empty:
        st, _ = commit_episode(r["context"], r["value_spans"])
        cached_states.append(st)
    lp_corr, lp_swap = [], []
    n = len(non_empty)
    for i, r in enumerate(non_empty):
        _, _, lc = run_student_recall(r["query"], r["answer"], cached_states[i])
        _, _, ls = run_student_recall(r["query"], r["answer"], cached_states[(i + 1) % n])
        lp_corr.append(lc)
        lp_swap.append(ls)
    return compute_delta_swap(lp_corr, lp_swap)


@torch.no_grad()
def eval_spot_generate(spot_rows: list[dict]) -> tuple[dict, list[dict]]:
    memt.eval()
    out_rows = []
    for r in spot_rows:
        st, _ = commit_episode(r["context"], r["value_spans"])
        p_str = render([{"role": "user", "content": r["query"]}], add_gen=True)
        cur_ids = tok(p_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
        h_inputs: dict[int, torch.Tensor] = {}
        handles = []

        def make_pre(idx: int):
            def _pre(_mod, args, kwargs):
                h_inputs[idx] = kwargs.get("hidden_states", args[0] if args else None)
            return _pre

        def make_post(idx: int):
            def _post(_mod, _args, output):
                out_t = output[0] if isinstance(output, tuple) else output
                new_out = out_t + memt.blocks[str(idx)].read(h_inputs[idx], st[idx])
                return (new_out,) + output[1:] if isinstance(output, tuple) else new_out
            return _post

        for idx in GLOBAL_LAYERS:
            handles.append(tf_layers[idx].self_attn.register_forward_pre_hook(make_pre(idx), with_kwargs=True))
            handles.append(tf_layers[idx].self_attn.register_forward_hook(make_post(idx)))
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
print(f"Loaded train={len(train_rows)}, spot={len(spot_rows)}", flush=True)

# Baseline (step 0)
ds0 = eval_delta_swap(spot_rows)
sp0_sum, sp0_rows = eval_spot_generate(spot_rows)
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
    # Linear warmup + cosine decay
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
        t_attns, _ = extract_teacher_attn_and_logits(row["context"], row["query"], row["answer"])
        states, wgate_loss = commit_episode(row["context"], row["value_spans"])
        lm_loss, distill_loss, _ = run_student_recall(row["query"], row["answer"], states, teacher_attns=t_attns)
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
for r in sp_end_rows[:6]:
    print(f"   ex [{r['category']}]: ans={r['answer']!r} pred={r['pred']!r}", flush=True)

torch.save({"cfg": memt_cfg.__dict__, "state_dict": memt.state_dict()}, OUT_WEIGHTS)
res = {
    "model": MID,
    "total_steps": TOTAL_STEPS,
    "n_memt_params": n_memt_params,
    "history": history,
    "spot_step0": sp0_sum,
    "spot_final": sp_end_sum,
    "spot_final_rows": sp_end_rows,
    "elapsed_sec": round(time.time() - t0, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2)
print("DONE! Saved", OUT_JSON, OUT_WEIGHTS, "elapsed=", res["elapsed_sec"], "s", flush=True)
