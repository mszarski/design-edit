"""Export a post-trained Caveling-2-Mini / Inkling-2 LoRA checkpoint as a standalone 19.5 GB native NVFP4+MXFP8 model."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from design_edit.lora import merge_inkling_native_safetensors

MODEL_CARD_TEMPLATE = """---
base_model: {base}
library_name: transformers
license: apache-2.0
tags:
  - design-edit
  - grpo
  - multimodal
  - inkling-2
  - caveling-2
  - nvfp4
  - mxfp8
---

# {repo_id}

Standalone **19.53 GB native NVFP4 + MXFP8** multimodal UI design-editing model post-trained from [`{base}`](https://huggingface.co/{base}) via zero-judge two-turn visual self-review **GRPO** (`{adapter}`).

## Key Properties & Local Runnability

- **Zero weight bloat (`19.53 GB` safetensors, `18.24 GiB` VRAM in `vLLM`):** Only the `168` native BF16 decoder attention projections (`24` layers × `7` projections) were updated via LoRA (`r=32, alpha=64`) and merged back in FP32→BF16 using `merge_inkling_native_safetensors()`. All `1,130` NVFP4/MXFP8 routed expert, router, loop-controller, vision encoder, `mtp.safetensors`, and `tiktoken/tokenizer.model` files remain **bit-for-bit identical** to `{base}`.
- **100% Zero-Judge Verifiable RL:** Trained on screen-disjoint two-turn (`first`, `review_repair`, `review_confirm`, `review_revert`) episodes with side-by-side `BEFORE | AFTER` `#id`-badged diff PNGs, deterministic DSL + design-system checks, and `4px` headless-Chromium geometry checks (`0` external LLM judge calls).

## Benchmark Results (`--revise-rounds 1 --review-image --review-geometry`)

| Benchmark | Split (`n`) | `caveling_base` (0-shot) | **`{repo_id}`** | `v15` Gemma 4 31B (`62 GB` BF16) |
| :--- | :---: | :---: | :---: | :---: |
| **`eval_v2.2`** | `dev` (`198`) `pass_geo` | `0.919` (`0` geo) | **`0.934` (`0` geo)** | **0.944** (`0` geo) |
| **`eval_v2.2`** | **`test` (`200`) `det_pass` / `pass_geo`** | `0.950` / `0.940` | **`0.965` / `0.955`** | `0.940` / `0.935` |
| **`eval_v2.2`** | **Full (`398`) `det_pass` / `pass_geo`** | `0.935` / `0.930` | **`0.950` / `0.945`** | `0.942` / `0.940` |
| **`eval_v3`** | `dev` (`88`) `pass_geo` | `0.830` (`0` geo) | **`0.852` (`0` geo)** | **0.932** (`0` geo) |
| **`eval_v3`** | **`test` (`88`) `pass_geo` (`v3_multi_step`)** | `0.750` (`0.875`) | **`0.761` (`1.000`)** | **0.875** (`0.812`) |
| **`eval_v3`** | **Full (`176`) `pass_geo` (`geo_issue`)** | `0.790` (`0/176`) | **`0.807` (`0/176`)** | **0.903** (`0/176`) |
| **RL `heldout`** | `k=4`, `T=1.0` (`109` prompts) | `0.679 ± 0.056` | **`0.732 ± 0.052`** | — |

## Running Locally

### 1. Local NVIDIA GPU (`24 GB+` RTX 3090 / 4090 / 5090 via `vLLM`)
Loads directly in **`17.64 GiB` VRAM** with native NVFP4/MXFP8 kernels:

```bash
docker run --gpus all --ipc=host -p 8000:8000 \\
  -v ~/.cache/huggingface:/root/.cache/huggingface \\
  vllm/vllm-openai:cu130-nightly-x86_64 \\
  --model {repo_id} \\
  --trust-remote-code --max-model-len 24576
```

### 2. Apple Silicon Mac (`32 GB+` Unified Memory via `MLX`)
Convert or load with `mlx-vlm` (`4-bit` / `6-bit` MLX quantization preserves the merged BF16 attention updates while keeping `~3.2B` active parameters per loop):

```bash
pip install -U mlx-vlm
python -m mlx_vlm.convert \\
  --hf-path {repo_id} \\
  --mlx-path ./caveling-v16-mlx-4bit -q --q-bits 4
```

### 3. Cross-Platform Local (`llama.cpp` / GGUF on Metal, Vulkan, CUDA, CPU)
Export to `Q4_K_M` (`~18–20 GB`) or `Q8_0` (`~33 GB`) for `llama-server`:

```bash
python llama.cpp/convert_hf_to_gguf.py ./caveling-v16 --outfile caveling-v16-q4_k_m.gguf --outtype q4_k_m
llama-server -m caveling-v16-q4_k_m.gguf -c 24576 --jinja
```

### 4. `design_edit` Two-Turn Visual Self-Review Evaluation

```bash
python3 scripts/eval_model.py \\
  --dataset mszarski/design-edits-eval-v3 \\
  --model {repo_id} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry
```
"""


def verify_merged_checkpoint(out_dir: Path) -> dict[str, float]:
    st_main = out_dir / "model-00001-of-00001.safetensors"
    required = [
        st_main,
        out_dir / "config.json",
        out_dir / "hf_quant_config.json",
        out_dir / "chat_template.jinja",
        out_dir / "tokenizer.json",
        out_dir / "tiktoken" / "tokenizer.model",
    ]
    missing = [str(p.relative_to(out_dir)) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Merged checkpoint at {out_dir} is missing required files: {missing}")
    main_gb = st_main.stat().st_size / (1024**3)
    if not (15.0 <= main_gb <= 21.5):
        raise ValueError(f"Expected native ~19.5 GB NVFP4+MXFP8 safetensors, got {main_gb:.2f} GB")
    total_gb = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file()) / (1024**3)
    return {"main_safetensors_gb": round(main_gb, 3), "total_repo_gb": round(total_gb, 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="caveman-so/caveling-2-mini")
    ap.add_argument("--adapter", required=True, help="Comma-separated <repo>/<subfolder> adapter spec(s)")
    ap.add_argument("--output-repo", default="mszarski/design-edit-caveling-v16")
    ap.add_argument("--out-dir", default="/tmp/caveling_v16_merged")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()

    specs = [s.strip() for s in args.adapter.split(",") if s.strip()]
    out_path = Path(args.out_dir)
    merge_inkling_native_safetensors(args.base, specs, out_dir=str(out_path))
    card = MODEL_CARD_TEMPLATE.format(base=args.base, repo_id=args.output_repo, adapter=args.adapter)
    (out_path / "README.md").write_text(card)
    stats = verify_merged_checkpoint(out_path)
    print(f"Verified standalone native checkpoint at {out_path}: {stats}", flush=True)

    if not args.no_upload:
        from huggingface_hub import HfApi, create_repo

        token = os.environ.get("HF_TOKEN")
        create_repo(args.output_repo, repo_type="model", private=not args.public, exist_ok=True, token=token)
        api = HfApi(token=token)
        api.upload_folder(
            folder_path=str(out_path),
            repo_id=args.output_repo,
            repo_type="model",
            commit_message=f"Export native 19.5 GB NVFP4+MXFP8 checkpoint merged from {args.adapter}",
        )
        print(f"Uploaded standalone native checkpoint -> https://huggingface.co/{args.output_repo}", flush=True)


if __name__ == "__main__":
    main()
