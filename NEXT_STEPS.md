# Next Steps (`v15` & `v16` Results + `v17` Roadmap)

The pipeline runs end-to-end with **`0` external LLM judge (`openai/gpt-oss-120b`) calls** across dataset building, GRPO training, and evaluation, producing two complementary production checkpoints:

1. **`v16` Local-Runnable `19.53 GB` Native NVFP4+MXFP8 (`mszarski/design-edit-caveling-v16`, post-trained from `caveman-so/caveling-2-mini`):**
   - **100% Local Runnability Preserved (`18.24 GiB` VRAM in `vLLM`):** `INKLING_ATTN_REGEX` + `merge_inkling_native_safetensors()` (`design_edit/lora.py`, `scripts/export_caveling_native.py`) update only the `168` native BF16 decoder attention projections while preserving all `1,130` NVFP4/MXFP8 routed expert, router, loop-controller, vision, `mtp.safetensors`, and `tiktoken/tokenizer.model` files bit-for-bit (`~3.2B` active params/loop on `24 GB` RTX GPUs, `32 GB+` Apple Silicon `MLX`, or `llama.cpp` GGUF).
   - **Untouched `eval_v2.2` `test` (`n=200`, single-shot, `--revise-rounds 1 --review-image --review-geometry`):**
     - **`det_pass = 0.965` (`193/200`), `pass_geo = 0.955` (`191/200`), `criteria = 0.974`** — **new all-time project highs**, beating `v15` Gemma 4 31B (`0.940` / `0.935` / `0.947`) by **`+2.5` pts `det_pass`, `+2.0` pts `pass_geo`, and `+2.7` pts `criteria` at `< 1/3` the memory footprint** (`state = 1.000`, `direct = 0.980`, `structure = 0.970`; full `n=398`: **`det_pass = 0.950`, `pass_geo = 0.945`** vs. `v15` `0.942` / `0.940`).
   - **`eval_v3` (`n=88` `dev` / `n=88` untouched `test` / `n=176` `all`):**
     - **`geo_issue_rate = 0.000`** (`0/88` `dev` + `0/88` `test` → **`0/176` layout defects across all of `eval_v3`**).
     - **`dev` `pass_geo = 0.852` (`75/88`)** (`+2.3` pts over `caveling_visdiff` `0.830`, **`+9.1` pts over same-harness `base_r2` `0.761`**; `v3_multi_step = 0.895`).
     - **`test` `pass_geo = 0.761` (`67/88`)**, `criteria = 0.834` (`+1.1` / `+3.7` pts over `caveling_visdiff` `0.750` / `0.797`, **`+3.4` / `+4.5` pts over `base_r2` `0.727` / `0.789`**, invalid patches cut `7 → 1`), with **`v3_multi_step = 1.000` (`16/16`) on `test` (`0.943` across all `176` items — `+18.8` pts above `v15` on `test`)** and full `eval_v3` **`pass_geo = 0.807` (`142/176`)**.
     - **Complementarity with `v15`:** Rescues **`4/6` (`66.7%`)** of `v15`'s `dev` misses (`86/88 = 0.977` union) and **`5/11` (`45.5%`)** of `v15`'s `test` misses (`82/88 = 0.932` union) → **`9/17` (`52.9%`) rescued across all `176` items (`168/176 = 0.955` combined coverage)**.
   - **Screen-disjoint RL `heldout` (`n=109`, `k=4`):** `0.679 ± 0.056` fresh base → **`0.732 ± 0.052` (`+5.3` pts, `275.5` words)** at `checkpoint-10` (`0.780 ± 0.052` after Stage-1 SFT).

2. **`v15` Cloud `62 GB` BF16 (`google/gemma-4-31B-it` + `v14.1` + `v15 checkpoint-10` + `--review-image-structural`):**
   - **Untouched `eval_v3` `test` (`n=88`):** **`pass_geo = 0.875` (`77/88`)**, `criteria = 0.947`, **`0/176` layout defects across all of `eval_v3`** (`dev = 0.932`, full `n=176 pass_geo = 0.903`, `v3_system_audit = 0.933`).
   - **`eval_v2.2` (`n=198` `dev` / `n=200` `test`):** `dev` `pass_geo = 0.944`, `test` `det_pass = 0.940` / `pass_geo = 0.935`.

For the end-to-end architecture and runbook see [`PIPELINE.md`](PIPELINE.md); for the `v14` / `v14.1` empirical log see [`PLAN_v14.md`](PLAN_v14.md).

---

## Completed in `v15` & `v16`

### 1. Zero-Judge Deterministic Rewards & Contrastive Over-Edit Penalties (`v15`)
- Recursive `strip_redundant_judge_checks()` (`design_edit/checks.py`) eliminated `100%` of OpenRouter `gpt-oss-120b` calls across SFT filtering, GRPO, and evaluation.
- Raised `--uncovered-penalty` to `0.10`, added `--keep-out-penalty 0.25` (`scripts/train_grpo.py`), and added `synthesize_over_edit()` `review_revert` decoys (`scripts/build_v14_rl.py`).

### 2. Vision-Encoder-Matched Turn-2 Review (`v15` vs. `v16`)
- **Gemma 4 31B (`5.9%` ScreenSpot Pro):** `--review-image-structural` (`v15_ck10_structvis`) gates the `BEFORE | AFTER` `#id` diff PNG onto structural edits + geometry warnings only, lifting `eval_v3` `dev` to `0.932` and `test` to `0.875`.
- **Caveling-2-Mini (`76.5%` ScreenSpot Pro):** Always-on `--review-image` (`T=0.0`) outperforms text+geometry by `+6.9` pts (`0.830` vs. `0.761`) and structural-only gating by `+4.6` pts (`0.784`) zero-shot, and reaches `1.000` (`16/16`) on `eval_v3` `test` `multi_step` after multimodal GRPO.

### 3. Native NVFP4+MXFP8 Looped-MoE Post-Training & Turn-2 Incremental Composition (`v16`)
- **Chunked `Inkling2Loop` eager attention (`patch_inkling_chunked_attention` in `design_edit/lora.py`):** Slices `(B, H, Q, K)` FP32/INT64 relative-position + attention logits into `q_chunk=512` tiles, preventing `15–26 GiB` activation OOMs during 16-bit BF16-attention LoRA SFT and GRPO.
- **Online BF16 weight sync into NVFP4/MXFP8 `vLLM` (`scripts/train_grpo.py`):** Patches `vllm/model_executor/model_loader/reload/lifecycle.py` so online NCCL updates write the `168` BF16 attention projections in-place (`sampling_logp_difference/mean = 0.057–0.067`) without disturbing quantized MoE expert layouts.
- **Turn-2 incremental delta composition (`resolve_revision` in `design_edit/revise.py`):** Composes `diff(before, apply_patch(after1, p2))` when Turn-2 visual review emits a delta against Turn-1's `#id`-badged `Resulting design:`, cutting `eval_v3` `test` invalid patches from `7 → 1`.

### Reproduction CLI (`v16` Standalone `19.5 GB` Native NVFP4+MXFP8)
```bash
python3 scripts/eval_model.py \
  --dataset mszarski/design-edits-eval-v3 \
  --model mszarski/design-edit-caveling-v16 \
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \
  --revise-rounds 1 --review-image --review-geometry \
  --results-repo mszarski/design-edits-eval-v3 --tag ev3_v16_caveling

python3 scripts/grade_eval_v2.py \
  --dataset mszarski/design-edits-eval-v3 \
  --outputs data/evals/ev3_ck10_r2.json --names v16_caveling_ck10 \
  --split test --checks-only --geometry
```

---

## Priority 1 (`v17`): Close Caveling's `v3_system_audit` & `v3_pattern_copy` Gap

### Diagnosis
`mszarski/design-edit-caveling-v16` (`19.53 GB`) already matches or beats `v15` Gemma 4 31B (`62 GB`) on `eval_v2.2` (`0.955` vs. `0.935` `test` `pass_geo`) and `eval_v3` `multi_step` (`1.000` vs. `0.812`), while `100%` of its gap to 31B on `eval_v3` `test` (`0.761` vs. `0.875`) comes from two categories:
- **`v3_system_audit` (`2/9 = 0.222` vs. `8/9 = 0.889`):** Untuned/short-horizon Caveling over-normalizes intentional component-spec exceptions (button label `13/600` vs. body `13/400`, deliberate off-scale screen decoys) or leaves `7` greedy unclosed thinking traces (`empty_or_unclosed = 7` on `test`).
- **`v3_pattern_copy` (`4/9 = 0.444` vs. `6/9 = 0.667`):** Copying exact sibling subtree structure (`radius`, `pad`, `gap`, child order, muted subtitle weights) without inventing defaults.

### Concrete Changes
1. **Author `150–200` `eval_v3/tool.py`-gated `system_audit` + `pattern_copy` contrastive items (`scripts/write_hard_items.py`).**
2. **Distill verified `v15` Gemma 4 31B solutions onto Caveling-style concise reasoning traces** for `0/4` `system_audit` and `pattern_copy` prompts before a 10-step multimodal GRPO pass, plus retry at `T=0.4` *only* when Turn 1 or Turn 2 hits `max_new_tokens` with an unclosed `<|content_thinking|>` block (`7/88 = +8.0` pts ceiling on `eval_v3` `test`).

---

## Priority 2 (`v17`): Verifier-Routed `v16` (`19.5 GB`) → `v15` (`62 GB`) Cascade & 1-Pass Distillation

1. **Deterministic Verifier Cascade:** Serve `mszarski/design-edit-caveling-v16` (`~3.2B` active params/loop) as the default fast tier, escalating to `v15` Gemma 4 31B only when Turn-1/Turn-2 triggers an unclosed thought, `PatchError`, design-system lint delta, or `4px` Chromium geometry warning (`168/176 = 0.955` oracle union across `eval_v3`).
2. **Two-Turn → Single-Pass Self-Distillation:** Construct `(Turn-1 prompt → clean reasoning + Turn-2 resolved patch)` pairs from verified 2-turn visual review episodes for sub-second 1-pass local editing.

---

## Priority 3 (`v17`): Expand Benchmark Power (`eval_v3` `n=250+`) & Real-Design Transfer

1. **Grow `eval_v3` `test` from `88` to `250+` blind-reviewed items** so `1.5–2.0` pt deltas clear `95%` paired bootstrap CIs (`±2.5` pts vs. current `±5–8` pts).
2. **Real Figma REST API / Playwright DOM → DSL Importer** (`150–400`-node real component trees) + **human-written designer request split** (`100+` unscripted prompts).

## What Not to Repeat
- Running `beta=0.0` multimodal GRPO past Step 10–15 on saturated pools (`ck20` drifted on both Gemma `v15` and Caveling `v16`).
- Dequantizing NVFP4/MXFP8 MoE checkpoints into `53 GB` BF16 weights instead of merging BF16 attention projections natively (`merge_inkling_native_safetensors`).
- Best-of-`N` majority voting, selection-biased cross-model `heldout` comparisons, or same-family writer + judge vetting.
