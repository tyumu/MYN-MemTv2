"""MYN MemT Step 1: Gemma 4 12B Layer Check (Global Full Attention vs Sliding Attention).

Measures where cross-turn factual recall actually lives in google/gemma-4-12B-it
by selectively zeroing context KV cache on sliding vs global layers across spot-20.
"""

import copy
import inspect
import json
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MID = "google/gemma-4-12B-it"
OUT_JSON = "/content/memt_layer_check_result.json"

SPOT_20 = [
    ("ユキトは港町ミサキに住んでいて、飼っている猫の名前はコハクです。", "ユキトの猫の名前は何ですか？名前だけ答えて。", "コハク"),
    ("アオイの好きな飲み物はほうじ茶で、毎週火曜日に図書館へ行きます。", "アオイの好きな飲み物は何ですか？単語だけ答えて。", "ほうじ茶"),
    ("レンは時計屋の店員で、合言葉は「青いカラス」に決めました。", "レンが決めた合言葉は何ですか？合言葉だけ答えて。", "青いカラス"),
    ("ミナトは赤い自転車に乗っていて、出身地はナナセ村です。", "ミナトの出身地はどこですか？地名だけ答えて。", "ナナセ"),
    ("ソラの宝物は銀色のコンパスで、妹の名前はハルカです。", "ソラの宝物は何ですか？短く答えて。", "コンパス"),
    ("カエデは木曜日にパン屋で働いていて、得意料理はクラムチャウダーです。", "カエデの得意料理は何ですか？料理名だけ答えて。", "クラムチャウダー"),
    ("ハヤトは星を見るのが趣味で、望遠鏡のメーカーはオリオン社です。", "ハヤトの望遠鏡のメーカーはどこですか？短く答えて。", "オリオン"),
    ("ツムギの部屋の鍵の番号は4829で、好きな季節は秋です。", "ツムギの部屋の鍵の番号は何番ですか？数字だけ答えて。", "4829"),
    ("リクは喫茶店カモメの常連で、いつもチーズケーキを注文します。", "リクが通う喫茶店の名前は何ですか？店名だけ答えて。", "カモメ"),
    ("ヒナタは緑色のリュックを使っていて、将来の夢は植物学者です。", "ヒナタの将来の夢は何ですか？職業名だけ答えて。", "植物学者"),
    ("タクミは古いラジオを集めていて、一番のお気に入りは1978年製です。", "タクミの一番お気に入りのラジオは何年製ですか？短く答えて。", "1978"),
    ("サクラの好きな花はスズランで、誕生日は11月14日です。", "サクラの好きな花は何ですか？花の名前だけ答えて。", "スズラン"),
    ("コウタは週末に海辺でギターを弾いていて、愛犬の名前はポチマルです。", "コウタの愛犬の名前は何ですか？名前だけ答えて。", "ポチマル"),
    ("メグミは京都の古書店で働いていて、好きな色は群青色です。", "メグミの好きな色は何色ですか？色だけ答えて。", "群青"),
    ("ダイキは毎朝5時30分に起きて、川沿いを8キロ走ります。", "ダイキは毎朝何時に起きますか？時刻だけ答えて。", "5時30分"),
    ("ユイのノートPCの壁紙は雪山の写真で、パスワードのヒントは「冬銀河」です。", "ユイのパスワードのヒントは何ですか？短く答えて。", "冬銀河"),
    ("ショウタは模型作りが好きで、今作っているのは帆船サンタマリア号です。", "ショウタが今作っている模型は何ですか？短く答えて。", "サンタマリア"),
    ("ナオミは紅茶専門店ルピシアではなく、個人店の茶葉屋キツネに通っています。", "ナオミが通っている店の名前は何ですか？店名だけ答えて。", "キツネ"),
    ("ケントは昨日の会議で「プロジェクト白鳥」のリーダーに選ばれました。", "ケントがリーダーに選ばれたプロジェクト名は何ですか？短く答えて。", "白鳥"),
    ("リンは冬の旅行先として函館ではなく小樽を選び、宿は海風亭を予約しました。", "リンが予約した宿の名前は何ですか？宿名だけ答えて。", "海風亭"),
]

# Neutral filler (~1200 tokens) to push context outside sliding_window (e.g. 512/1024)
FILLER_SENT = (
    "今日は雲が少し多いですが、風は穏やかで過ごしやすい気候が続いています。"
    "街路樹の葉が揺れる音を聞きながら、歩道をゆっくり歩く人が何人か見えました。"
    "午後は図書館で本を返却してから、近所の商店街で日用品を買い足す予定です。"
)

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

model.eval()
dev = next(model.parameters()).device

text_cfg = getattr(model.config, "text_config", model.config)
layer_types = list(getattr(text_cfg, "layer_types", []))
n_layers = getattr(text_cfg, "num_hidden_layers", len(layer_types))
global_idxs = [i for i, lt in enumerate(layer_types) if "full" in str(lt).lower() or "global" in str(lt).lower()]
sliding_idxs = [i for i in range(n_layers) if i not in global_idxs]

def safe_get(obj, attr, default=None):
    try:
        return getattr(obj, attr, default)
    except Exception:
        return default

plc = safe_get(text_cfg, "per_layer_config", None)
sl_cfg = plc[sliding_idxs[0]] if (plc and sliding_idxs) else text_cfg
gl_cfg = plc[global_idxs[0]] if (plc and global_idxs) else text_cfg

arch_info = {
    "num_hidden_layers": n_layers,
    "n_global": len(global_idxs),
    "n_sliding": len(sliding_idxs),
    "global_indices": global_idxs,
    "sliding_window": safe_get(sl_cfg, "sliding_window") or safe_get(text_cfg, "sliding_window"),
    "hidden_size": safe_get(text_cfg, "hidden_size"),
    "sliding_num_heads": safe_get(sl_cfg, "num_attention_heads"),
    "sliding_num_kv_heads": safe_get(sl_cfg, "num_key_value_heads"),
    "sliding_head_dim": safe_get(sl_cfg, "head_dim"),
    "global_num_heads": safe_get(gl_cfg, "num_attention_heads"),
    "global_num_kv_heads": safe_get(gl_cfg, "num_key_value_heads"),
    "global_head_dim": safe_get(gl_cfg, "head_dim") or safe_get(text_cfg, "global_head_dim"),
    "attention_k_eq_v": safe_get(gl_cfg, "attention_k_eq_v") or safe_get(text_cfg, "attention_k_eq_v"),
}
print("ARCH_INFO:", json.dumps(arch_info, ensure_ascii=False), flush=True)

stop_ids = [tok.eos_token_id]
turn_id = tok.convert_tokens_to_ids("<turn|>")
if isinstance(turn_id, int) and turn_id >= 0 and turn_id not in stop_ids:
    stop_ids.append(turn_id)


def render(msgs, add_gen: bool) -> str:
    kw = {"tokenize": False, "add_generation_prompt": add_gen}
    if HAS_THINKING:
        kw["enable_thinking"] = False
    return tok.apply_chat_template(msgs, **kw)


def inspect_and_mask_pkv(pkv, mask_indices: set[int], ctx_len: int):
    """Zero out K and V tensors for specified layer indices over [:ctx_len]."""
    layers = getattr(pkv, "layers", None)
    if layers is not None:
        for idx in mask_indices:
            layer = layers[idx]
            if getattr(layer, "keys", None) is not None:
                layer.keys[:, :, :ctx_len, :].zero_()
            if getattr(layer, "values", None) is not None:
                layer.values[:, :, :ctx_len, :].zero_()
        return pkv
    # Legacy DynamicCache
    if hasattr(pkv, "key_cache"):
        for idx in mask_indices:
            pkv.key_cache[idx][:, :, :ctx_len, :].zero_()
            pkv.value_cache[idx][:, :, :ctx_len, :].zero_()
        return pkv
    raise RuntimeError(f"Unsupported cache type: {type(pkv)} attrs={dir(pkv)}")


# Probe one forward pass to inspect exact KV cache shapes
probe_ids = tok("テスト入力です。", return_tensors="pt").to(dev)["input_ids"]
with torch.no_grad():
    probe_out = model(input_ids=probe_ids, use_cache=True)
pkv_probe = probe_out.past_key_values
kv_shapes = {}
if hasattr(pkv_probe, "layers"):
    for idx in [sliding_idxs[0], global_idxs[0]]:
        ly = pkv_probe.layers[idx]
        kv_shapes[f"layer_{idx}_{layer_types[idx]}"] = {
            "keys": list(ly.keys.shape) if ly.keys is not None else None,
            "values": list(ly.values.shape) if ly.values is not None else None,
            "dtype": str(ly.keys.dtype) if ly.keys is not None else None,
        }
elif hasattr(pkv_probe, "key_cache"):
    for idx in [sliding_idxs[0], global_idxs[0]]:
        kv_shapes[f"layer_{idx}_{layer_types[idx]}"] = {
            "keys": list(pkv_probe.key_cache[idx].shape),
            "values": list(pkv_probe.value_cache[idx].shape),
            "dtype": str(pkv_probe.key_cache[idx].dtype),
        }
print("KV_SHAPES:", json.dumps(kv_shapes, ensure_ascii=False), flush=True)


def run_episode_condition(ctx_text: str, q_text: str, mask_indices: set[int], filler_repeats: int = 0) -> str:
    ctx_msgs = [
        {"role": "user", "content": ctx_text + "覚えておいてね。"},
        {"role": "assistant", "content": "了解、覚えたよ。"},
    ]
    ctx_str = render(ctx_msgs, add_gen=False)
    full_msgs = list(ctx_msgs)
    if filler_repeats > 0:
        filler = "\n".join([FILLER_SENT] * filler_repeats)
        full_msgs.append({"role": "user", "content": f"関係ないメモだけど読んでおいて。\n{filler}"})
        full_msgs.append({"role": "assistant", "content": "うん、読んだよ。"})
    full_msgs.append({"role": "user", "content": q_text})
    full_str = render(full_msgs, add_gen=True)

    ctx_ids = tok(ctx_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    full_ids = tok(full_str, add_special_tokens=False, return_tensors="pt")["input_ids"].to(dev)
    ctx_len = ctx_ids.shape[1]
    rem_ids = full_ids[:, ctx_len:]

    with torch.no_grad():
        out_ctx = model(input_ids=ctx_ids, use_cache=True)
        pkv = out_ctx.past_key_values
        if mask_indices:
            pkv = inspect_and_mask_pkv(pkv, mask_indices, ctx_len)
        # Prefill remaining tokens (filler + query) on top of masked context KV
        if rem_ids.shape[1] > 1:
            out_rem = model(input_ids=rem_ids[:, :-1], past_key_values=pkv, use_cache=True)
            pkv = out_rem.past_key_values
        cur = rem_ids[:, -1:]
        gen_tokens = []
        for _ in range(24):
            step = model(input_ids=cur, past_key_values=pkv, use_cache=True)
            pkv = step.past_key_values
            nxt = step.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nxt.item())
            if tid in stop_ids:
                break
            gen_tokens.append(tid)
            cur = nxt
    return tok.decode(gen_tokens, skip_special_tokens=True).strip()


# Check filler token count
sw = arch_info["sliding_window"] or 512
filler_reps = 18 if sw <= 512 else 30
sample_filler_toks = len(tok("\n".join([FILLER_SENT] * filler_reps), add_special_tokens=False)["input_ids"])
print(f"Sliding window={sw}, filler_repeats={filler_reps} (~{sample_filler_toks} tokens)", flush=True)

CONDITIONS = [
    ("short_full_all48", set(), 0),
    ("short_global_only8", set(sliding_idxs), 0),
    ("short_sliding_only40", set(global_idxs), 0),
    ("short_none_zeroed", set(range(n_layers)), 0),
    ("long_full_all48", set(), filler_reps),
    ("long_global_only8", set(sliding_idxs), filler_reps),
    ("long_sliding_only40", set(global_idxs), filler_reps),
]

summary = {}
details = {}
for cname, mask_set, freps in CONDITIONS:
    hits = 0
    rows = []
    for ctx, q, ans in SPOT_20:
        pred = run_episode_condition(ctx, q, mask_set, filler_repeats=freps)
        ok = ans in pred
        if ok:
            hits += 1
        rows.append({"q": q, "ans": ans, "pred": pred, "ok": ok})
    summary[cname] = {"hits": hits, "total": len(SPOT_20), "acc": round(hits / len(SPOT_20), 3)}
    details[cname] = rows
    print(f"[{cname}] {hits}/{len(SPOT_20)} ({summary[cname]['acc']*100:.1f}%)", flush=True)
    for r in rows[:3]:
        print(f"   ex: ans={r['ans']!r} pred={r['pred']!r} ok={r['ok']}", flush=True)

# Estimate MemT state matrix size for Global 8 layers (H_kv x d_k x d_v in fp16)
# Example: H=8, d_k=d_v=256 vs native global_head_dim
state_estimates = {}
for label, n_l, h, d in [
    ("global8_H8_d256_fp16", len(global_idxs), 8, 256),
    ("global8_H4_d512_fp16", len(global_idxs), 4, 512),
    ("all48_H8_d256_fp16", n_layers, 8, 256),
]:
    mb = (n_l * h * d * d * 2) / (1024**2)
    state_estimates[label] = round(mb, 2)

result = {
    "model": MID,
    "arch_info": arch_info,
    "kv_shapes": kv_shapes,
    "filler_tokens": sample_filler_toks,
    "state_size_mb": state_estimates,
    "summary": summary,
    "details": details,
    "elapsed_sec": round(time.time() - t0, 1),
}
with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("DONE! Saved", OUT_JSON, "elapsed=", result["elapsed_sec"], "s", flush=True)
