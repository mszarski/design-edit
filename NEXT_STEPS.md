# Next Steps (`v15`–`v17` Results + `v18` Roadmap)

The pipeline runs end-to-end with **`0` external LLM judge (`openai/gpt-oss-120b`) calls** across dataset building, STaR rationalization, GRPO training, and evaluation, producing two complementary production checkpoints:

1. **`v17` Local-Runnable `19.53 GB` Native NVFP4+MXFP8 (`mszarski/design-edit-caveling-v17`, post-trained from `caveman-so/caveling-2-mini` via `mszarski/design-edit-caveling-v16`):**
   - **100% Local Runnability Preserved (`19.526 GB` / `18.185 GiB` safetensors, `18.24 GiB` VRAM in `vLLM`):** `INKLING_ATTN_REGEX` + `merge_inkling_native_safetensors()` (`design_edit/lora.py`, `scripts/export_caveling_native.py`) update only the `168` native BF16 decoder attention projections while preserving all `1,130` NVFP4/MXFP8 routed expert, router, loop-controller, vision, `mtp.safetensors`, and `tiktoken/tokenizer.model` files bit-for-bit (`~3.2B` active params/loop on `24 GB` RTX GPUs, `32 GB+` Apple Silicon `MLX`, or `llama.cpp` GGUF).
   - **Untouched `eval_v2.2` `test` (`n=200`, single-shot, `--revise-rounds 1 --review-image --review-geometry --retry-invalid 2`):**
     - **`det_pass = 0.975` (`195/200`), `pass_geo = 0.965` (`193/200`), `criteria = 0.978`** — **new all-time project highs**, beating `v15` Gemma 4 31B (`0.940` / `0.935` / `0.947`) by **`+3.5` pts `det_pass`, `+3.0` pts `pass_geo`, and `+3.1` pts `criteria` at `< 1/3` the memory footprint** (`consistency = 1.000`, `state = 0.982`, `goal = 0.971`, `structure = 0.970`, `direct = 0.961`; `dev pass_geo = 0.949` vs. `v15` `0.944`; full `n=398`: **`det_pass = 0.962`, `pass_geo = 0.957`** vs. `v15` `0.942` / `0.940`).
   - **`eval_v3` (`n=88` `dev` / `n=88` untouched `test` / `n=176` `all`):**
     - **`geo_issue_rate = 0.000`** (`0/88` `dev` + `0/88` `test` → **`0/176` layout defects across all of `eval_v3`**).
     - **`dev` `pass_geo = 0.875` (`77/88`), `criteria = 0.946`** (`+2.3` pts / `+6.0` pts over `v16` `0.852` / `0.886`, `+4.5` pts over `caveling_base` `0.830`; `v3_system_audit` doubled `0.333 → 0.667`, `v3_goal = 0.941`, `v3_structure = 0.952`).
     - **Untouched `test` `pass_geo = 0.864` (`76/88`), `criteria = 0.939`** (**`+10.3` pts `pass_geo` / `+10.5` pts `criteria` over `v16` `0.761` / `0.834`**, `95% CI [+0.023, +0.182]`, `+11/-2` paired — **closing `90%` of the gap to `62 GB` `v15` Gemma 4 31B's `0.875`, just `1` item apart on `n=88`**), with **`v3_system_audit` lifted `+55.6` pts (`0.222 → 0.778` on `test`, `0.267 → 0.733` overall)**, beating `v15` on `test` `v3_multi_step` (`0.938` vs. `0.812`) and `v3_goal` (`0.944` vs. `0.889`), and full `eval_v3` **`pass_geo = 0.869` (`153/176`), `criteria = 0.942`**.
     - **Complementarity with `v15`:** Solves **`10/17` (`58.8%`)** of `v15`'s misses across `eval_v3` (`7/11 = 63.6%` on `test`), lifting combined coverage to **`169/176 = 0.960`** (`85/88 = 0.966` `dev`, `84/88 = 0.955` `test`).
   - **Screen-disjoint RL `heldout` (`n=109`, `k=4`):** `0.778 ± 0.049` (`+10.0` pts over base, `225.5` words) at `v17_sft_ck10` (`\lambda = 1.0`) and `0.727 ± 0.055` (`269.5` words) at the `WARP` $\lambda = 0.5$ midpoint (`v17_sft_ck10_warp05`).

2. **`v15` Cloud `62 GB` BF16 (`google/gemma-4-31B-it` + `v14.1` + `v15 checkpoint-10` + `--review-image-structural`):**
   - **Untouched `eval_v3` `test` (`n=88`):** **`pass_geo = 0.875` (`77/88`)**, `criteria = 0.947`, **`0/176` layout defects across all of `eval_v3`** (`dev = 0.932`, full `n=176 pass_geo = 0.903`, `v3_system_audit = 0.933`).
   - **`eval_v2.2` (`n=198` `dev` / `n=200` `test`):** `dev` `pass_geo = 0.944`, `test` `det_pass = 0.940` / `pass_geo = 0.935`.

For the end-to-end architecture and runbook see [`PIPELINE.md`](PIPELINE.md); for the `v14` / `v14.1` empirical log see [`PLAN_v14.md`](PLAN_v14.md).

---

## Completed in `v17` (Closing Caveling's `eval_v3` Gap)

1. **Targeted Unclosed-Thought & Syntax Fallback Retry (`design_edit/revise.py`, `scripts/eval_model.py`):**
   - `needs_sampling_retry()` and `needs_revision_retry()` (`--retry-invalid 2 --retry-temperature 0.5 --retry-presence-penalty 0.1`) break `86.8%` (`33/38`) of `T=0.0` greedy node-enumeration loops on large `system_audit` DOMs without perturbing deterministic `T=0.0` generations.
2. **Restored Gemma-Starved `system_audit` / `pattern_copy` Pool + Contrastive Synthesis (`scripts/build_v17_audit_copy.py`):**
   - Rebuilt `mszarski/design-edits-v17-pool` (`1,415` screen-disjoint items: `320` `v3_system_audit`, `145` `v3_pattern_copy`, `140` `v2_consistency`, `810` anchors), expanding RL training focus `6.1×` on `system_audit` (`256` rows) and `3.1×` on `pattern_copy` (`171` rows).
3. **Concise STaR SFT + Overlong-Shaped Multimodal GRPO + `WARP` ($\lambda = 0.5$) Anchoring (`scripts/run_caveling_v17.py`):**
   - `--concise-hint` STaR SFT + 10-step SFT→GRPO (`--soft-max-tokens 2560 --overlong-penalty 0.15 --turn2-keep-out-penalty 0.35 --beta 0.0`) followed by `WARP` $\lambda = 0.5$ weight-space interpolation (`W_v16 + 0.5 * (Delta_W_sft + Delta_W_sft_grpo_ck10)`) swept #1 across both `dev` benchmarks with `0/286` layout bugs before single-shot `test` evaluation.

### Reproduction CLI (`v17` Standalone `19.53 GB` Native NVFP4+MXFP8)
```bash
python3 scripts/eval_model.py \
  --dataset mszarski/design-edits-eval-v3 \
  --model mszarski/design-edit-caveling-v17 \
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \
  --revise-rounds 1 --review-image --review-geometry \
  --retry-invalid 2 --retry-temperature 0.5 --retry-presence-penalty 0.1 \
  --results-repo mszarski/design-edits-eval-v3 --tag ev3_v17_caveling

python3 scripts/grade_eval_v2.py \
  --dataset mszarski/design-edits-eval-v3 \
  --outputs data/evals/ev3_v17_sft_ck10_warp05.json --names v17_caveling \
  --split test --checks-only --geometry
```

---

## Priority 1 (`v18`): Verifier-Routed `v17` (`19.5 GB`) → `v15` (`62 GB`) Cascade & 1-Pass Distillation

1. **Deterministic Verifier Cascade (`169/176 = 0.960` `eval_v3` union):** Serve `mszarski/design-edit-caveling-v17` (`18.2 GiB` VRAM, `~3.2B` active params/loop) as the primary local/cloud tier, escalating to `v15` Gemma 4 31B only when Turn 2 still leaves a `PatchError`, design-system lint violation, or `4px` Chromium geometry warning.
2. **Two-Turn → Single-Pass Self-Distillation:** Construct `(Turn-1 prompt → concise reasoning + Turn-2 resolved patch)` pairs from verified 2-turn `v17` episodes for sub-second 1-pass local editing without headless Chromium at inference time.

---

## Priority 2 (`v18`): Remaining `v3_pattern_copy` Edge Cases (`0.556` `test` / `0.667` `all`)

1. **Multi-Container Exemplar Copying:** Inspecting `dev`-only `pattern_copy` misses shows remaining errors cluster on copying nested icon/badge children alongside container `radius`/`pad`/`gap` tokens; add `100` multi-level nested card/row cloning items with explicit child-count and child-order checks.

---

## Priority 3 (`v18`): Expand Benchmark Power (`eval_v3` `n=250+`) & Real-Design Transfer

1. **Grow `eval_v3` `test` from `88` to `250+` blind-reviewed items** so `1.0–2.0` pt deltas (`76/88` vs. `77/88`) clear `95%` paired bootstrap CIs (`±2.5` pts vs. current `±6–8` pts).
2. **Real Figma REST API / Playwright DOM → DSL Importer** (`150–400`-node real component trees) + **human-written designer request split** (`100+` unscripted prompts).

## What Not to Repeat
- Running `--beta > 0` multimodal GRPO `ref_model` passes (`3×` slower step time than `--beta 0.0` + `WARP` weight-space interpolation).
- Filtering smaller-model RL pools using a larger model's `always-solved` mask (`v14-rl-pool` dropped `214` `system_audit`/`pattern_copy` items Caveling still needed).
- Running `beta=0.0` multimodal GRPO past Step 10–15 on saturated pools, best-of-`N` majority voting, selection-biased cross-model `heldout` comparisons, or dequantizing NVFP4/MXFP8 MoEs into `53 GB` BF16 checkpoints.
