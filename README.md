# VLM_Decoder_SmolVLM2

**SmolVLM2 256M / 500M fine-tuned on synthetic VQA - tensor test and convergence (PAI-SG VLM/VLA Wave 1)**

Part of the *Physical AI* reference series of the **Statera Working Group** (PAI-SG VLM/VLA Wave 1). VLM repository of the VLM/VLA Wave 1 comparison in [Benchmark_VLM_VLA_Integrity](https://github.com/Statera-Workshop/Benchmark_VLM_VLA_Integrity).

## Architecture

Decoder-only: SigLIP vision encoder, pixel-shuffle connector, SmolLM2 language decoder (`SmolVLMForConditionalGeneration`). The 500M model is the backbone of SmolVLA.

## Setup

Ubuntu, one RTX 4070 Laptop GPU (8 GB), Python 3.12, PyTorch 2.10+, LeRobot 0.7.0, transformers 5.22 (exact versions in `code/requirements.lock.txt`). Every job runs from a pause-safe single-GPU queue (`code/vq.sh`).

**SoC-VQA** (generated, `code/synthworld.py`): 384 x 384 Level-1 scenes, 7 question families with exact answers (count, exist, color, shape - non-relational; left/right, nearest, farthest - relational), one-word answers, exact match after lower-casing. Train: 10,000 scenes x 7 questions sampled on the fly; test: 200 unseen scenes x 7 = 1,400 questions (the first 280 every 100 steps, all 1,400 at the budgets). Training: `code/train_vqa.py`, effective batch 8, AdamW (wd 0), 100 warm-up steps then constant LR (LoRA 2e-4, full 2e-5), grad-norm clip 1.0, 3,000 steps; the 1,000-step budget is the checkpoint of the same run. Generation stops at the end-of-turn token used in training.

**Tensor test** (`code/tensor_test_lerobot.py`, `code/tensor_test_hf.py`) - run before any training: T0 environment, T1 provenance (Hub revision, SHA-256, licence), T2 strict load (no missing / unexpected keys), T3 output shapes and dtype, T4 finite loss / gradients, T5 one optimiser step changes every trainable parameter and no frozen one (unchanged ones are split into *zero gradient = structural* and *non-zero gradient but no change = lost update*), T6 determinism and batch consistency, T7 GPU bf16 vs CPU fp32 greedy output, T8 latency and peak memory (training peak <= 7 GB), T9 checkpoint save -> perturb -> restore bit-exact (VLM), G1 dataset counts, G4 overfit a fixed small batch (loss <= 0.3 x start), Z0 zero-shot exact match on the synthetic VQA (VLM, the Delta reference).

## Results (SoC-VQA, mean of seeds; range in brackets)

| Model | Fine-tuning | Seeds | Zero-shot (step 0) | Exact match, 1,000 steps | Exact match, 3,000 steps (range) | Relational | Non-relational | Delta (3,000 - zero-shot) | Peak on the 280-question curve (step) | Drop after peak |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLM2-256M | full, fp32 master + bf16 autocast | 3 | 0.329 | 0.752 (0.043) | 0.831 (0.012) | 0.735 | 0.902 | +0.502 | 0.849 (2433) | 0.019 |
| SmolVLM2-500M | LoRA r=16 (language model), base bf16 | 3 | 0.511 | 0.795 (0.027) | 0.856 (0.007) | 0.760 | 0.928 | +0.345 | 0.875 (2667) | 0.014 |

Exact match per question family at 3,000 steps:

| Model | count | exist | color | shape | leftright | nearest | farthest |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLM2-256M | 0.750 | 0.995 | 0.937 | 0.928 | 0.910 | 0.567 | 0.728 |
| SmolVLM2-500M | 0.855 | 0.998 | 0.913 | 0.943 | 0.903 | 0.648 | 0.728 |

**Finding.** SmolVLM2-256M: zero-shot 0.329 -> 0.831 after 3,000 steps (relational 0.735, non-relational 0.902); SmolVLM2-500M: zero-shot 0.511 -> 0.856 after 3,000 steps (relational 0.760, non-relational 0.928). Relational questions stay below non-relational ones for every model.

### Tensor test

| Test | Verdict | T0 | T1 | T2 | T3 | T4 | T5 | T6 | T7 | T8 | T9 | G1 | G4 | Train peak GiB | Zero-shot EM | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `smolvlm2_256m_v3` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 4.792 | 0.329 |  |
| `smolvlm2_500m_v2` | **PASS** | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | - | PASS | 1.498 | 0.514 |  |

## Weights

Release **v1.0** (6 files, SHA-256 in `SHA256SUMS.txt`): `socvqa_smolvlm2_256m_full_3000_s777.safetensors`, `socvqa_smolvlm2_256m_full_3000_s778.safetensors`, `socvqa_smolvlm2_256m_full_3000_s779.safetensors`, `socvqa_smolvlm2_500m_lora_3000_s777.safetensors`, `socvqa_smolvlm2_500m_lora_3000_s778.safetensors`, `socvqa_smolvlm2_500m_lora_3000_s779.safetensors`. LoRA files hold only the adapter tensors; full fine-tunes hold every parameter (fp32). The base model id, Hub revision and adapter settings are in the safetensors metadata.

```python
from safetensors import safe_open; from safetensors.torch import load_file
f = 'socvqa_smolvlm2_256m_full_3000_s777.safetensors'
meta = safe_open(f, 'pt').metadata()          # base_model, revision, mode, lora_* settings
from transformers import AutoModelForImageTextToText; from peft import LoraConfig, get_peft_model
m = AutoModelForImageTextToText.from_pretrained(meta['base_model'], revision=meta['revision'])
if meta['mode'] == 'lora':
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=meta['lora_target_modules']))
sd = load_file(f); params = dict(m.named_parameters())
assert set(sd) <= set(params); [params[k].data.copy_(v) for k, v in sd.items()]
```

**Licence.** Code and documentation of this repository: Apache-2.0 (`LICENSE`, `NOTICE`). The fine-tuned weights follow the base model's licence (`licenses/MODEL_LICENSES.md`).

## Run

```bash
bash code/setup_env.sh
python code/tensor_test_hf.py --name smolvlm2_256m --model HuggingFaceTB/SmolVLM2-256M-Video-Instruct --mode full
python code/train_vqa.py --name vqa_smolvlm2_256m_s777 --model HuggingFaceTB/SmolVLM2-256M-Video-Instruct --mode full --seed 777 --steps 3000 --short 1000
```
Exact settings of every run: `results/runs/<run>/run_meta.json`.
