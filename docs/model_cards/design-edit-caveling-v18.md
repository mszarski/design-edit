---
base_model: mszarski/design-edit-caveling-v17
library_name: transformers
license: apache-2.0
tags:
  - design-edit
  - grpo
  - multimodal
  - caveling-2
  - nvfp4
  - mxfp8
---

# mszarski/design-edit-caveling-v18

Standalone **native NVFP4 + MXFP8** (`model-00001-of-00001.safetensors` = 18.185 GiB) UI design-editing model.
Post-trained from [`mszarski/design-edit-caveling-v17`](https://huggingface.co/mszarski/design-edit-caveling-v17) with
1-epoch concise STaR SFT + 10-step multimodal GRPO (`--beta 0.0`, zero LLM judge) on the `--seed 18`
`mszarski/design-edits-v18-pool` curriculum (deep `v3_pattern_copy` + `system_audit` + anchors). Only the 168 BF16
attention projections changed; every NVFP4/MXFP8 expert, vision and MTP tensor is bit-identical to v17.

GGUF build (llama.cpp / Apple Silicon / LM Studio): [`mszarski/design-edit-caveling-v18-GGUF`](https://huggingface.co/mszarski/design-edit-caveling-v18-GGUF).

## Checkpoint selection (dev + heldout only; test splits untouched until lock)

| candidate | RL heldout k=4 | eval_v3 dev pass_geo | eval_v2.2 dev pass_geo |
| :--- | :---: | :---: | :---: |
| v17 (+syntax normalizer) | 0.732 | 0.875 | 0.949 |
| v18 SFT | 0.745 | 0.830 | 0.965 |
| v18 GRPO ck5 | 0.743 | 0.784 | 0.955 |
| **v18 GRPO ck10 (this model)** | 0.736 | **0.886** | 0.955 |
| v18 ck10 + WARP λ=0.5 | 0.718 | 0.773 | 0.944 |

## Test results (graded once, after lock; `--revise-rounds 1 --review-image --review-geometry --retry-invalid 2`)

| benchmark (n) | v17 | **v18** | v15 Gemma 4 31B (62 GB) | paired v18 − v17 [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| eval_v2.2 test (200) pass_geo | 0.955 | **0.980** | 0.935 | +0.025 [+0.000, +0.055] (+6/−1) |
| eval_v3 test (88) pass_geo | 0.886 | 0.875 | 0.875 | −0.011 [−0.080, +0.057] (+4/−5) |
| eval_v4 test | see `mszarski/design-edits-eval-v4` | | | |

Honest read: v18 is a small, significant-at-the-boundary gain on eval_v2.2 and a statistical tie on eval_v3.
`v3_pattern_copy` (the targeted skill) rose 0.667 → 0.778 on eval_v3 test (n=9, not significant).

## Verified runtimes (eval_v3 dev smoke, `scripts/smoke_patch_endpoint.py`)

| runtime | patches apply | pass checks |
| :--- | :---: | :---: |
| `vllm serve` (no `--adapter`) | 4/4 | 3/4 |
| llama.cpp b12950 `llama-server --jinja`, NVFP4 GGUF | 4/4 | 3/4 |
| llama.cpp b12950 `llama-server --jinja`, Q4_K_M GGUF | 4/4 | 3/4 |

## Run locally

```bash
docker run --gpus all --ipc=host -p 8000:8000 -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:nightly --model mszarski/design-edit-caveling-v18 --trust-remote-code --max-model-len 24576
```

## Reproduce

```bash
python3 scripts/build_v18_pattern_copy.py --seed 18          # pool
python3 -u scripts/run_caveling_v18.py                       # rollouts -> SFT -> GRPO -> dev gating
python3 scripts/launch_caveling_v18_export.py                # native merge + vLLM + GGUF + llama.cpp verify
```
