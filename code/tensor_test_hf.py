"""tensor_test_hf.py - PAI-SG tensor test for transformers VLMs (Florence-2, SmolVLM2, Qwen3.5 ...).

T0 env | T1 provenance | T2 strict load | T3 shape/dtype | T4 numeric | T5 update (LoRA or full)
T6 determinism + batch consistency | T7 GPU bf16 vs CPU fp32 greedy | T8 latency/memory
T9 checkpoint save->restore bit-exact | G4 overfit 16 samples | Z0 zero-shot VQA on synthworld (Delta baseline)
usage: python tensor_test_hf.py --name smolvlm2_500m --model HuggingFaceTB/SmolVLM2-500M-Video-Instruct
"""
from __future__ import annotations
import argparse, json, os, sys, time, math, hashlib, platform, re, traceback, tempfile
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
ap.add_argument("--mode", choices=["lora", "full", "none"], default="lora", help="trainable set for T5/T8/G4")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--gc", action="store_true", help="gradient checkpointing")
ap.add_argument("--img", type=int, default=384)
ap.add_argument("--overfit_steps", type=int, default=300)
ap.add_argument("--overfit_lr", type=float, default=None)
ap.add_argument("--zs", type=int, default=70, help="zero-shot questions (10 worlds x 7 families)")
ap.add_argument("--no_cpu_ref", action="store_true")
ap.add_argument("--out", default=os.path.join(os.environ.get("VQ_BASE", str(Path.home() / "VLA_Wave1")), "tensor_tests"))
A = ap.parse_args()

R = {"name": A.name, "model": A.model, "args": vars(A), "items": {}, "time": time.strftime("%F %T")}
def rec(k, status, **kw):
    R["items"][k] = {"status": status, **kw}
    print(f"[{k}] {status} " + " ".join(f"{a}={b}" for a, b in kw.items() if not isinstance(b, (list, dict)))[:500], flush=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DT = torch.bfloat16 if dev.type == "cuda" else torch.float32
torch.manual_seed(777)

def norm(s):
    s = s.strip().lower().split("\n")[0]
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[.!?,]", "", s).strip()
    return s

try:
    import transformers
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from huggingface_hub import snapshot_download, HfApi

    env = dict(python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
               cuda=torch.cuda.is_available())
    if dev.type == "cuda":
        env["gpu"] = torch.cuda.get_device_name(0)
    rec("T0_env", "PASS" if dev.type == "cuda" else "INFO", **env)

    # ---- T1 provenance
    info = HfApi().model_info(A.model)
    lic = None
    try:
        lic = info.card_data.get("license") if info.card_data else None
    except Exception:
        pass
    local = snapshot_download(A.model, revision=info.sha)
    shas = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(Path(local).glob("*.safetensors"))}
    rec("T1_provenance", "PASS" if info.sha and shas else "FAIL", revision=info.sha, license=lic, safetensors=shas)

    # ---- T2 strict load
    proc = AutoProcessor.from_pretrained(local)
    LOAD_DT = torch.float32 if A.mode == "full" else DT     # full fine-tune keeps fp32 master weights
    model, linfo = AutoModelForImageTextToText.from_pretrained(local, dtype=LOAD_DT, output_loading_info=True)
    model.to(dev)
    miss, unex, mism = linfo.get("missing_keys", []), linfo.get("unexpected_keys", []), linfo.get("mismatched_keys", [])
    n_total = sum(p.numel() for p in model.parameters())
    rec("T2_strict_load", "PASS" if not miss and not unex and not mism else "FAIL", n_missing=len(miss),
        n_unexpected=len(unex), n_mismatched=len(mism), missing=list(miss)[:30], unexpected=list(unex)[:30],
        params_total=n_total, model_type=model.config.model_type)
    ENCDEC = bool(getattr(model.config, "is_encoder_decoder", False)) or model.config.model_type == "florence2"
    NESTED = any(x in type(proc).__name__ for x in ("Idefics", "SmolVLM"))
    if NESTED and hasattr(proc, "image_processor") and hasattr(proc.image_processor, "do_image_splitting"):
        proc.image_processor.do_image_splitting = False   # 384px synthetic images: one tile (8 GB)
    from contextlib import nullcontext
    AC = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if (A.mode == "full" and dev.type == "cuda") else nullcontext
    def M(m, b):
        with AC():
            return m(**b)
    tok = proc.tokenizer
    tok.padding_side = "right" if ENCDEC else "left"   # enc-dec: right-pad encoder text; decoder-only: left-pad
    END = next((t for t in ("<|im_end|>", "<end_of_utterance>") if t in tok.get_vocab()), tok.eos_token or "")
    # stop generation at the end-of-turn token used in training targets (not only the tokenizer eos)
    STOP_IDS = sorted({i for i in (tok.convert_tokens_to_ids(END) if END else None, tok.eos_token_id) if isinstance(i, int)})
    LEAD = {i for i in (getattr(model.generation_config, "decoder_start_token_id", None), tok.bos_token_id) if isinstance(i, int)}
    def decode_answer(ids):
        ids = ids.tolist()
        while ENCDEC and ids and ids[0] in LEAD:   # enc-dec output starts with decoder_start/bos
            ids = ids[1:]
        for j, t in enumerate(ids):
            if t in STOP_IDS:
                ids = ids[:j]; break
        return tok.decode(ids, skip_special_tokens=True)
    R["stop_ids"] = STOP_IDS

    # ---- synthetic samples
    samples = []
    for i in range(400):
        w = World(900_000 + i, size=A.img)
        for qa in w.vqa():
            samples.append((Image.fromarray(w.rgb), qa["q"], qa["a"], qa["family"]))
    PALI = model.config.model_type == "paligemma"
    HAS_TMPL = bool(getattr(proc, "chat_template", None))
    def prompt_text(q):
        if ENCDEC:
            return q
        if PALI:
            return f"answer en {q}"          # PaliGemma task prefix; the processor adds image tokens, BOS and "\n"
        if not HAS_TMPL:
            return q + " Answer with one word.\n"
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + " Answer with one word."}]}]
        return proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    def enc(texts, imgs):
        kw = dict(text=texts, images=[[im] for im in imgs] if NESTED else imgs, return_tensors="pt", padding=True)
        return {k: v.to(dev) for k, v in proc(**kw).items()}
    prefix_ok = []
    def make_batch(items):
        imgs = [s[0] for s in items]
        if ENCDEC:
            b = enc([s[1] for s in items], imgs)
            lab = tok([s[2] for s in items], return_tensors="pt", padding=True).input_ids
            lab[lab == tok.pad_token_id] = -100
            b["labels"] = lab.to(dev)
            return b
        if PALI:   # prefix-LM: the answer goes in `suffix` -> causal over the answer, labels masked on the prefix
            kw = dict(text=[prompt_text(s[1]) for s in items], images=imgs, suffix=[s[2] for s in items],
                      return_tensors="pt", padding=True)
            return {k: v.to(dev) for k, v in proc(**kw).items()}
        P = [prompt_text(s[1]) for s in items]
        F = [p + ((" " if p.rstrip().endswith(":") else "") + s[2]) + END for p, s in zip(P, items)]
        b = enc(F, imgs)
        lab = b["input_ids"].clone(); lab[:] = -100
        for i, (p, s) in enumerate(zip(P, items)):
            lp = enc([p], [s[0]])["input_ids"].shape[1]
            lf = enc([F[i]], [s[0]])["input_ids"].shape[1]
            na = lf - lp
            prefix_ok.append(bool(torch.equal(enc([F[i]], [s[0]])["input_ids"][0, :lp].cpu(), enc([p], [s[0]])["input_ids"][0].cpu())))
            lab[i, -na:] = b["input_ids"][i, -na:]
        b["labels"] = lab
        return b
    batch = make_batch(samples[:A.batch])

    # ---- T3 shape / T4 numeric
    model.eval()
    with torch.no_grad():
        out = M(model, batch)
    V = out.logits.shape[-1]
    ok3 = out.logits.dim() == 3 and out.logits.shape[0] == A.batch and out.logits.dtype in (DT, torch.float32)
    rec("T3_shape", "PASS" if ok3 else "FAIL", logits=tuple(out.logits.shape), dtype=str(out.logits.dtype),
        encoder_decoder=ENCDEC, prompt_prefix_stable=all(prefix_ok) if prefix_ok else None)
    L0 = float(out.loss)
    rec("T4_numeric", "PASS" if math.isfinite(L0) and L0 < math.log(V) and torch.isfinite(out.logits).all() else "FAIL",
        loss=round(L0, 4), ln_V=round(math.log(V), 3))

    # ---- T6 determinism + batch consistency
    with torch.no_grad():
        o1 = M(model, batch).logits.float(); o2 = M(model, batch).logits.float()
        b1 = make_batch(samples[:1]); s1 = M(model, b1).logits.float()
    d_rep = (o1 - o2).abs().max().item()
    # last position logits of sample 0 alone vs in batch (left padded -> last position aligned)
    pos = 0 if ENCDEC else -1   # enc-dec: first decoder position (labels right padded); decoder-only: last (left padded)
    d_bat = (s1[0, pos] - o1[0, pos]).abs().max().item()
    same_top = int(s1[0, pos].argmax()) == int(o1[0, pos].argmax())
    rec("T6_consistency", "PASS" if d_rep == 0 and same_top and d_bat <= 1.0 else "FAIL",
        repeat_max_diff=d_rep, batch_vs_single_max_diff=round(d_bat, 4), same_argmax=same_top,
        note="bf16 logits (~|30|): padding diff tolerance 1.0 and identical argmax")

    # ---- generation helper + Z0 zero-shot (Delta baseline, fixed questions)
    def generate(items, m=model, device=dev, max_new=8):
        bb = enc([prompt_text(s[1]) for s in items], [s[0] for s in items]) if device == dev else None
        if bb is None:
            kw = dict(text=[prompt_text(s[1]) for s in items], images=[[s[0]] for s in items] if NESTED else [s[0] for s in items],
                      return_tensors="pt", padding=True)
            bb = dict(proc(**kw))
        with torch.no_grad():
            with AC():
                g = m.generate(**bb, max_new_tokens=max_new, do_sample=False, eos_token_id=STOP_IDS,
                               pad_token_id=tok.pad_token_id)
        if not ENCDEC:
            g = g[:, bb["input_ids"].shape[1]:]
        return g, [decode_answer(x) for x in g]
    zs = samples[-A.zs:]
    correct, fam = 0, {}
    for i in range(0, len(zs), 4):
        chunk = zs[i:i + 4]
        _, texts = generate(chunk)
        for s, t in zip(chunk, texts):
            ok = norm(t) == norm(s[2]) or norm(t).split(" ")[0] == norm(s[2])
            correct += ok; fam.setdefault(s[3], [0, 0]); fam[s[3]][0] += ok; fam[s[3]][1] += 1
    rec("Z0_zeroshot", "INFO", exact_match=round(correct / len(zs), 3), n=len(zs),
        per_family={k: round(a / b, 2) for k, (a, b) in fam.items()}, example=texts[:3])

    # ---- T8a inference latency (batch 1, 8 new tokens)
    lat = []
    for i in range(12):
        if dev.type == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); generate(samples[:1])
        if dev.type == "cuda": torch.cuda.synchronize()
        if i >= 2: lat.append(time.perf_counter() - t)
    lat.sort(); infer_peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None

    # ---- T7 GPU bf16 vs CPU fp32 greedy
    if not A.no_cpu_ref and dev.type == "cuda":
        g_gpu, t_gpu = generate(samples[:2])
        mc = AutoModelForImageTextToText.from_pretrained(local, dtype=torch.float32).eval()
        kw = dict(text=[prompt_text(s[1]) for s in samples[:2]],
                  images=[[s[0]] for s in samples[:2]] if NESTED else [s[0] for s in samples[:2]], return_tensors="pt", padding=True)
        bb = dict(proc(**kw))
        with torch.no_grad():
            gc_ = mc.generate(**bb, max_new_tokens=8, do_sample=False)
        if not ENCDEC:
            gc_ = gc_[:, bb["input_ids"].shape[1]:]
        t_cpu = [tok.decode(x, skip_special_tokens=True) for x in gc_]
        n = min(g_gpu.shape[1], gc_.shape[1])
        agree = (g_gpu[:, :n].cpu() == gc_[:, :n]).float().mean().item() if n else 0.0
        rec("T7_reference", "PASS" if agree >= 0.95 else "INFO", token_agreement=round(agree, 3), gpu=t_gpu, cpu=t_cpu)
        del mc
    else:
        rec("T7_reference", "INFO", note="skipped")

    if A.mode == "none":
        rec("T8_resource", "INFO", infer_latency_ms=round(1000 * lat[len(lat) // 2], 1),
            infer_peak_GiB=round(infer_peak, 3) if infer_peak else None)
        raise SystemExit
    # ---- free inference tensors before training phases (8 GB)
    del out, o1, o2, s1
    if dev.type == "cuda": torch.cuda.empty_cache()
    # ---- trainable set
    if A.gc:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    if A.mode == "lora":
        from peft import LoraConfig, get_peft_model
        tm = r"^(?!.*(vision|visual|image|patch|davit)).*\.(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj|fc1|fc2)$"
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=tm))
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    else:
        trainable = [(n, p) for n, p in model.named_parameters()]
        for _, p in trainable: p.requires_grad_(True)
    n_tr = sum(p.numel() for _, p in trainable)
    frozen = [(n, p) for n, p in model.named_parameters() if not p.requires_grad]
    before_t = {n: p.detach().to("cpu", copy=True) for n, p in trainable}
    before_f = {n: p.detach().to("cpu", copy=True) for n, p in frozen}
    opt = torch.optim.AdamW([p for _, p in trainable], lr=1e-4 if A.mode == "full" else 1e-3, weight_decay=0.0)
    model.train()
    if dev.type == "cuda": torch.cuda.reset_peak_memory_stats()
    for _ in range(2):   # 2 steps: LoRA B is zero-init, A receives gradient only from step 2
        opt.zero_grad(set_to_none=True)
        M(model, batch).loss.backward(); opt.step()
    train_peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else None
    unchanged = [n for n, p in trainable if torch.equal(before_t[n], p.detach().cpu())]
    pd = dict(trainable)
    zero_g = [n for n in unchanged if pd[n].grad is None or float(pd[n].grad.abs().sum()) == 0.0]
    lost = [f"{n}|{pd[n].dtype}|g={float(pd[n].grad.float().norm()):.2e}" for n in unchanged if n not in zero_g]
    fchg = [n for n, p in frozen if not torch.equal(before_f[n], p.detach().cpu())]
    rec("T5_update", "PASS" if not lost and not fchg else "FAIL", mode=A.mode, params_trainable=n_tr,
        n_unchanged=len(unchanged), n_zero_grad_structural=len(zero_g), zero_grad=zero_g[:40],
        n_lost_update=len(lost), lost_update=lost[:40], n_frozen_changed=len(fchg),
        trainable_dtypes=sorted({str(p.dtype) for _, p in trainable}))
    del before_t, before_f
    rec("T8_resource", "PASS" if (train_peak is None or train_peak <= 7.0) else "FAIL",
        infer_latency_ms=round(1000 * lat[len(lat) // 2], 1), infer_peak_GiB=round(infer_peak, 3) if infer_peak else None,
        train_peak_GiB=round(train_peak, 3) if train_peak else None, batch=A.batch, gc=A.gc)

    # ---- T9 checkpoint save -> perturb -> restore -> identical logits
    from safetensors.torch import save_file, load_file
    model.eval()
    with torch.no_grad():
        ref = M(model, batch).logits.float()
    sd = {n: p.detach().contiguous().cpu() for n, p in trainable}
    tmpf = Path(tempfile.mkdtemp()) / "ckpt.safetensors"
    save_file(sd, str(tmpf))
    with torch.no_grad():
        for _, p in trainable: p.add_(torch.randn_like(p) * 0.01)
        pert = M(model, batch).logits.float()
        loaded = load_file(str(tmpf))
        for n, p in trainable: p.copy_(loaded[n].to(p.device))
        back = M(model, batch).logits.float()
    d_back = (back - ref).abs().max().item(); d_pert = (pert - ref).abs().max().item()
    rec("T9_ckpt_restore", "PASS" if d_back == 0 and d_pert > 0 else "FAIL", restored_max_diff=d_back,
        perturbed_max_diff=round(d_pert, 4), file_MB=round(tmpf.stat().st_size / 2**20, 1))

    # ---- G4 overfit 16 samples (loss ratio mandatory, exact match INFO)
    del ref, pert, back, sd, loaded
    if dev.type == "cuda": torch.cuda.empty_cache()
    model.train()
    ov = samples[:16]
    bs = [make_batch(ov[i:i + A.batch]) for i in range(0, 16, A.batch)]
    losses = []
    # same recipe as train_vqa.py: AdamW wd=0, LoRA 2e-4 / full 1e-4, grad-norm clip 1.0, fresh optimizer
    g4_lr = A.overfit_lr or (2e-4 if A.mode == "lora" else 1e-4)
    opt = torch.optim.AdamW([p for _, p in trainable], lr=g4_lr, weight_decay=0.0)
    for s in range(A.overfit_steps):
        opt.zero_grad(set_to_none=True)
        l = M(model, bs[s % len(bs)]).loss; l.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0); opt.step(); losses.append(float(l))
    model.eval()
    if dev.type == "cuda": torch.cuda.empty_cache()
    texts = []
    for i in range(0, len(ov), 4):
        texts += generate(ov[i:i + 4])[1]
    em = np.mean([norm(t) == norm(s[2]) or norm(t).split(" ")[0] == norm(s[2]) for s, t in zip(ov, texts)])
    f, l = np.mean(losses[:8]), np.mean(losses[-8:])
    rec("G4_overfit", "PASS" if l < 0.3 * f else "FAIL", first8=round(float(f), 4), last8=round(float(l), 4),
        train_exact_match=round(float(em), 3), steps=A.overfit_steps, lr=g4_lr,
        curve=[round(float(np.mean(losses[i:i + 10])), 4) for i in range(0, len(losses), max(10, len(losses) // 8))],
        examples=[(s[2], t) for s, t in list(zip(ov, texts))[:6]])
except SystemExit:
    pass
except Exception as e:
    rec("EXCEPTION", "FAIL", error=repr(e), tb=traceback.format_exc()[-3000:])
    print(traceback.format_exc())

mand = ["T1_provenance", "T2_strict_load", "T3_shape", "T4_numeric", "T6_consistency"]
if A.mode != "none":
    mand += ["T5_update", "T8_resource", "T9_ckpt_restore", "G4_overfit"]
fails = [k for k in mand if R["items"].get(k, {}).get("status") != "PASS"] + (["EXCEPTION"] if "EXCEPTION" in R["items"] else [])
R["verdict"] = "PASS" if not fails else "FAIL"; R["fails"] = fails
Path(A.out).mkdir(parents=True, exist_ok=True)
p = Path(A.out) / f"{A.name}.json"; p.write_text(json.dumps(R, indent=1, default=str))
print(f"TENSOR TEST {A.name}: {R['verdict']} fails={fails} -> {p}")
sys.exit(0 if not fails else 1)
