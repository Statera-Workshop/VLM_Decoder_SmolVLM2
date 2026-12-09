"""train_vqa.py - SoC-VQA convergence run for a transformers VLM (resumable, pause-safe).

Data : synthworld Level-1 scenes generated on the fly. train worlds 1,000,000+k (k<10,000, 7 questions each),
       test worlds 2,000,000+k (k<200 -> 1,400 questions). Same question families as tensor test Z0.
Train: LoRA r=16 (bf16 base) or full fine-tune with fp32 master weights + bf16 autocast. AdamW wd=0,
       warm-up 100 steps then constant LR [Unified]. Effective batch = micro x accum.
Eval : exact match every --eval_every steps on the first --eval_n test questions; full 1,400 at the short
       budget and at the end (budget_<step>.json). Step 0 = zero-shot baseline (Delta reference).
Pause: SIGTERM -> finish current step, save ckpt_last, exit 143. Rerun the same command to resume.
"""
from __future__ import annotations
import argparse, json, math, os, re, signal, sys, time, random
from pathlib import Path
import numpy as np
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthworld import World

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--mode", choices=["lora", "full"], default="lora")
ap.add_argument("--seed", type=int, default=777)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--short", type=int, default=1000, help="short budget = checkpoint of the same run (constant LR)")
ap.add_argument("--micro", type=int, default=2)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--lr", type=float, default=None, help="default: 2e-4 LoRA, 2e-5 full")
ap.add_argument("--gc", action="store_true")
ap.add_argument("--img", type=int, default=384)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--eval_n", type=int, default=280)
ap.add_argument("--final_n", type=int, default=1400)
ap.add_argument("--save_every", type=int, default=250)
ap.add_argument("--n_train_worlds", type=int, default=10000)
A = ap.parse_args()
LR = A.lr or (2e-4 if A.mode == "lora" else 2e-5)
EFF = A.micro * A.accum

BASE = Path(os.environ.get("VQ_BASE", Path.home() / "VLA_Wave1"))
OUT = BASE / "runs" / A.name; OUT.mkdir(parents=True, exist_ok=True)
if (OUT / "final.json").exists():
    print(f"SKIP {A.name} (final.json exists)"); sys.exit(0)
stop = False
def on_term(*_):
    global stop; stop = True; print("SIGTERM -> will save and pause after this step", flush=True)
signal.signal(signal.SIGTERM, on_term); signal.signal(signal.SIGINT, on_term)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.bfloat16 if dev.type == "cuda" else torch.float32
random.seed(A.seed); np.random.seed(A.seed); torch.manual_seed(A.seed)

from transformers import AutoProcessor, AutoModelForImageTextToText
from huggingface_hub import snapshot_download, HfApi
if os.path.isdir(A.model):          # local test model
    class _I: sha = "local"
    info, local = _I(), A.model
else:
    info = HfApi().model_info(A.model)
    local = snapshot_download(A.model, revision=info.sha)
proc = AutoProcessor.from_pretrained(local)
LOAD_DT = torch.float32 if A.mode == "full" else DT
model = AutoModelForImageTextToText.from_pretrained(local, dtype=LOAD_DT).to(dev)
ENCDEC = bool(getattr(model.config, "is_encoder_decoder", False)) or model.config.model_type == "florence2"
NESTED = any(x in type(proc).__name__ for x in ("Idefics", "SmolVLM"))
if NESTED and hasattr(proc, "image_processor") and hasattr(proc.image_processor, "do_image_splitting"):
    proc.image_processor.do_image_splitting = False
tok = proc.tokenizer
tok.padding_side = "right" if ENCDEC else "left"
END = next((t for t in ("<|im_end|>", "<end_of_utterance>") if t in tok.get_vocab()), tok.eos_token or "")
STOP_IDS = sorted({i for i in (tok.convert_tokens_to_ids(END) if END else None, tok.eos_token_id) if isinstance(i, int)})
LEAD = {i for i in (getattr(model.generation_config, "decoder_start_token_id", None), tok.bos_token_id) if isinstance(i, int)}
from contextlib import nullcontext
AC = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (A.mode == "full" and dev.type == "cuda") else nullcontext

# ---------------- data
def qa_of(world_seed, fam_idx):
    w = World(world_seed, size=A.img)
    q = w.vqa()[fam_idx]
    return Image.fromarray(w.rgb), q["q"], q["a"], q["family"], q["relational"]
N_TRAIN = A.n_train_worlds * 7
_perm_cache = {}
def train_item_fast(pos):
    ep, r = divmod(pos, N_TRAIN)
    if ep not in _perm_cache:
        _perm_cache.clear(); _perm_cache[ep] = np.random.default_rng(A.seed * 1000 + ep).permutation(N_TRAIN)
    k = int(_perm_cache[ep][r]); return qa_of(1_000_000 + k // 7, k % 7)
TEST = [(2_000_000 + i // 7, i % 7) for i in range(A.final_n)]

def norm(s):
    s = s.strip().lower().split("\n")[0]
    s = re.sub(r"^(the|a|an)\s+", "", s); s = re.sub(r"[.!?,]", "", s).strip()
    return s
PALI = model.config.model_type == "paligemma"
HAS_TMPL = bool(getattr(proc, "chat_template", None))
def prompt_text(q):
    if ENCDEC:
        return q
    if PALI:
        return f"answer en {q}"                    # PaliGemma task prefix (processor adds image tokens, BOS, "\n")
    if not HAS_TMPL:
        return q + " Answer with one word.\n"
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + " Answer with one word."}]}]
    return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
def enc(texts, imgs):
    kw = dict(text=texts, images=[[im] for im in imgs] if NESTED else imgs, return_tensors="pt", padding=True)
    return {k: v.to(dev) for k, v in proc(**kw).items()}
def make_batch(items):
    imgs = [s[0] for s in items]
    if ENCDEC:
        b = enc([s[1] for s in items], imgs)
        lab = tok([s[2] for s in items], return_tensors="pt", padding=True).input_ids
        lab[lab == tok.pad_token_id] = -100; b["labels"] = lab.to(dev); return b
    if PALI:   # prefix-LM: answer as `suffix` -> causal over the answer, prompt masked in the labels
        kw = dict(text=[prompt_text(s[1]) for s in items], images=imgs, suffix=[s[2] for s in items], return_tensors="pt", padding=True)
        return {k: v.to(dev) for k, v in proc(**kw).items()}
    P = [prompt_text(s[1]) for s in items]
    F = [p + ((" " if p.rstrip().endswith(":") else "") + s[2]) + END for p, s in zip(P, items)]
    b = enc(F, imgs)
    lab = b["input_ids"].clone(); lab[:] = -100
    for i, (p, s) in enumerate(zip(P, items)):
        lp = enc([p], [s[0]])["input_ids"].shape[1]; lf = enc([F[i]], [s[0]])["input_ids"].shape[1]
        na = lf - lp; lab[i, -na:] = b["input_ids"][i, -na:]
    b["labels"] = lab; return b
def decode_answer(ids):
    ids = ids.tolist()
    while ENCDEC and ids and ids[0] in LEAD: ids = ids[1:]
    for j, t in enumerate(ids):
        if t in STOP_IDS: ids = ids[:j]; break
    return tok.decode(ids, skip_special_tokens=True)
def generate(items, max_new=8):
    bb = enc([prompt_text(s[1]) for s in items], [s[0] for s in items])
    with torch.no_grad(), AC():
        g = model.generate(**bb, max_new_tokens=max_new, do_sample=False, eos_token_id=STOP_IDS, pad_token_id=tok.pad_token_id)
    if not ENCDEC: g = g[:, bb["input_ids"].shape[1]:]
    return [decode_answer(x) for x in g]
def evaluate(n):
    model.eval(); fam, rel, ok_all, ex = {}, {True: [0, 0], False: [0, 0]}, 0, []
    for i in range(0, n, 4):
        items = [qa_of(*t) for t in TEST[i:min(i + 4, n)]]
        for s, t in zip(items, generate(items)):
            ok = norm(t) == norm(s[2]) or norm(t).split(" ")[0] == norm(s[2])
            ok_all += ok; fam.setdefault(s[3], [0, 0]); fam[s[3]][0] += ok; fam[s[3]][1] += 1
            rel[s[4]][0] += ok; rel[s[4]][1] += 1
            if len(ex) < 6: ex.append((s[2], t))
    model.train()
    return {"em": round(ok_all / n, 4), "n": n, "correct": int(ok_all),
            "per_family": {k: round(a / b, 3) for k, (a, b) in fam.items()},
            "relational": round(rel[True][0] / max(rel[True][1], 1), 3),
            "nonrelational": round(rel[False][0] / max(rel[False][1], 1), 3), "examples": ex}

# ---------------- trainable set
if A.gc:
    model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"): model.enable_input_require_grads()
if A.mode == "lora":
    from peft import LoraConfig, get_peft_model
    tm = r"^(?!.*(vision|visual|image|patch|davit)).*\.(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|fc1|fc2)$"
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=tm))
trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
opt = torch.optim.AdamW([p for _, p in trainable], lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100))

from safetensors.torch import save_file, load_file
def save_params(d):
    d.mkdir(parents=True, exist_ok=True)
    save_file({n: p.detach().contiguous().cpu() for n, p in trainable}, str(d / "trainable.safetensors"))
    (d / "meta.json").write_text(json.dumps({"model": A.model, "revision": info.sha, "mode": A.mode, "lora_r": 16 if A.mode == "lora" else None,
                                             "n_params": sum(p.numel() for _, p in trainable)}, indent=1))
def save_ckpt(step, hist):
    d = OUT / "ckpt_tmp"; save_params(d)
    torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "hist": hist,
                "rng": {"torch": torch.get_rng_state(), "np": np.random.get_state(), "py": random.getstate(),
                        "cuda": torch.cuda.get_rng_state_all() if dev.type == "cuda" else None}}, d / "state.pt")
    last = OUT / "ckpt_last"
    if last.exists():
        import shutil; shutil.rmtree(last)
    d.rename(last)

step, hist = 0, []
if (OUT / "ckpt_last" / "state.pt").exists():
    sd = load_file(str(OUT / "ckpt_last" / "trainable.safetensors"))
    with torch.no_grad():
        for n, p in trainable: p.copy_(sd[n].to(p.device))
    st = torch.load(OUT / "ckpt_last" / "state.pt", weights_only=False)
    opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); step, hist = st["step"], st["hist"]
    torch.set_rng_state(st["rng"]["torch"]); np.random.set_state(st["rng"]["np"]); random.setstate(st["rng"]["py"])
    if dev.type == "cuda" and st["rng"]["cuda"] is not None: torch.cuda.set_rng_state_all(st["rng"]["cuda"])
    print(f"RESUME {A.name} from step {step}", flush=True)

meta = {"name": A.name, "model": A.model, "revision": info.sha, "mode": A.mode, "seed": A.seed, "lr": LR, "eff_batch": EFF,
        "micro": A.micro, "accum": A.accum, "steps": A.steps, "short": A.short, "gc": A.gc,
        "trainable_params": sum(p.numel() for _, p in trainable), "dtypes": sorted({str(p.dtype) for _, p in trainable})}
(OUT / "run_meta.json").write_text(json.dumps(meta, indent=1))
print("META", json.dumps(meta), flush=True)

def log_eval(step, loss):
    r = evaluate(A.eval_n); r.update(step=step, train_loss=loss); hist.append(r)
    (OUT / "curve.json").write_text(json.dumps(hist, indent=1))
    print(f"step {step}: eval_em={r['em']} rel={r['relational']} nonrel={r['nonrelational']} train_loss={loss} ex={r['examples'][:3]}", flush=True)
def budget_eval(step):
    r = evaluate(A.final_n); r["step"] = step
    (OUT / f"budget_{step:06d}.json").write_text(json.dumps(r, indent=1)); save_params(OUT / f"step_{step:06d}")
    print(f"BUDGET step {step}: em={r['em']} rel={r['relational']} nonrel={r['nonrelational']} per_family={r['per_family']}", flush=True)

model.train()
if step == 0 and not hist:
    log_eval(0, None)          # zero-shot / untrained baseline
t0, run_loss = time.time(), []
while step < A.steps:
    opt.zero_grad(set_to_none=True); tot = 0.0
    for a in range(A.accum):
        items = [train_item_fast(step * EFF + a * A.micro + j) for j in range(A.micro)]
        with AC():
            loss = model(**make_batch(items)).loss / A.accum
        loss.backward(); tot += float(loss)
    torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
    opt.step(); sched.step(); step += 1; run_loss.append(tot)
    if not math.isfinite(tot):
        print(f"NONFINITE loss at step {step} (recorded, continuing)", flush=True)
    if step % 20 == 0:
        print(f"step:{step} loss:{np.mean(run_loss[-20:]):.4f} lr:{sched.get_last_lr()[0]:.2e} sps:{20 / (time.time() - t0):.2f}", flush=True); t0 = time.time()
    if step % A.eval_every == 0:
        log_eval(step, round(float(np.mean(run_loss[-A.eval_every:])), 5))
    if step in (A.short, A.steps):
        budget_eval(step)
    if step % A.save_every == 0 or stop or step == A.steps:
        save_ckpt(step, hist)
    if stop:
        sys.exit(143)
(OUT / "final.json").write_text(json.dumps({"name": A.name, "steps": step, "finished": time.strftime("%F %T")}, indent=1))
print(f"FINAL {A.name} steps={step}")
