# Third-party code and data

No third-party source code is copied into this repository. The models are loaded with **transformers 5.22**
(Apache-2.0) and adapted with **PEFT** LoRA (Apache-2.0); the scripts in `code/` call them unchanged.

| Component | Source | Licence |
| --- | --- | --- |
| Model implementations, processors | huggingface/transformers 5.22 | Apache-2.0 (`licenses/transformers_LICENSE.txt`) |
| LoRA | huggingface/peft | Apache-2.0 (`licenses/peft_LICENSE.txt`) |
| Base model weights | see `licenses/MODEL_LICENSES.md` | per model card |

**Data.** SoC-VQA is generated locally by `code/synthworld.py`; nothing is downloaded or redistributed.
**Weights.** The released files are fine-tunes (LoRA adapters or full parameters) of the base models above and follow their licences.
