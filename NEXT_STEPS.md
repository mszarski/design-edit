# Next Steps (`v15` Results & Post-`v15` Roadmap)

With **`v15 ck10 + --review-image-structural`** (`mszarski/design-edit-grpo-gemma-v14-1/adapter,mszarski/design-edit-grpo-gemma-v15-visdiff-mirror/checkpoint-10` on `google/gemma-4-31B-it`), the entire pipeline runs with **`0` external LLM judge (`openai/gpt-oss-120b`) calls** across dataset building, GRPO training, and evaluation, while eliminating rendered layout defects across the entire `eval_v3` benchmark:
- **Untouched `eval_v3` `test` (`n=88`, single-shot, `--revise-rounds 1 --review-geometry --review-image-structural`):**
  - **`pass_geo = 0.875`** (`77/88` — **new all-time best on `eval_v3` `test`**, `+1.1` pts `[-0.045, +0.068]` over both `v14.1 ck20_review` `0.864` and `plain Gemma + review` `0.864`, `+8.0` pts over `Qwen 3.8 27B + review` `0.795`, and `+25.0` pts over `v13` `0.625`).
  - **`geo_issue_rate = 0.000`** (`0/88` on `test` **and** `0/88` on `dev` → **`0/176` layout defects across all of `eval_v3`**, vs. `2/88 = 0.023` on `v14.1 ck20_review`).
  - **`criteria` (`det_score`) = `0.947`** (new all-time best on `eval_v3` `test`), `det_pass = 0.875`, `propagate = 0.944` (`+16.6` pts over `plain Gemma + review` `0.778`), `structure = 0.944`.
  - **Full `eval_v3` (`n=176`):** **`pass_geo = 0.903` (`159/176`)** vs. `v14.1 ck20_review` `0.881` (`155/176`, **`+2.2` pts**) and `plain Gemma + review` `0.886` (`156/176`, **`+1.7` pts**).
- **`eval_v3` `dev` (`n=88`):** **`det_pass = 0.932` (`82/88`)**, **`pass_geo = 0.932`** (`+3.4` pts over `v14.1 ck20_review` `0.898`, `+2.3` pts over `plain Gemma + review` `0.909`), `criteria = 0.961`, `system_audit = 1.000`, `pattern_copy = 1.000`, `structure = 0.952`.
- **`eval_v2.2` (`n=198` `dev` / `n=200` untouched `test`):** `dev` **`det_pass = 0.944` / `pass_geo = 0.944`** (`0/198` layout defects, `structure = 1.000`, `consistency = 1.000`); `test` **`det_pass = 0.940` / `pass_geo = 0.935`** (clears the `≥ 0.93` concrete-edit gate, `consistency = 1.000`, `structure = 0.970`).
- **Screen-disjoint RL `heldout` (`n=101`, `k=4`):** `0.641` clean base → `0.683` (`v14.1 ck20`) → **`0.686 ± 0.067`** (`v15 ck10`, `+4.5` pts over clean base, `375.5` median thinking words).

For the current end-to-end architecture and runbook see [`PIPELINE.md`](PIPELINE.md); for the `v14` / `v14.1` empirical log see [`PLAN_v14.md`](PLAN_v14.md).

---

## Priority 1 (Completed in `v15`): Zero-Judge Deterministic Rewards & Contrastive Over-Edit Penalties

### Diagnosis
Pushing `lr` from `1e-5` (`ck20`, `kl ≈ 0.0007`) to `4e-5` (`ck30`, `kl ≈ 0.0038`) nearly doubled single-turn `heldout` gains (`+4.2` → **`+7.9` pts**, `95%` CI `[+0.020, +0.141]`) and lifted `v3_structure` (`0.905 → 0.952`) and `eval_v2.2` `dev` (`0.934 → 0.944`). Yet two-turn `eval_v3 + review` `dev` fell (`0.909 → 0.830`) almost exclusively on **`keep_out` (`nXX props changed`)**: during Turn 2 (`"Check the result against the request and the design system"`), `--uncovered-penalty 0.03` in `scripts/train_grpo.py` was much smaller than the `+0.70` binary pass jump from catching a missed target node, so an aggressive policy learned to sweep neighboring siblings and "fix" deliberate off-scale screen decoys.

### Implemented in `v15`
1. **Zero-`gpt-oss-120b` Deterministic Checks (`design_edit/checks.py`, `scripts/train_grpo.py`):**
   - Recursive `strip_redundant_judge_checks()` removes all redundant `"judge"` markers (`55/55` in `train`, `2/2` nested in `heldout`), eliminating `100%` of external OpenRouter LLM judge calls during GRPO, trace filtering, and eval sweeps (`100%` reference pass, `100%` no-op `score=0.0`).
2. **Stricter Over-Edit Reward Shaping (`scripts/train_grpo.py`):**
   - Raised `--uncovered-penalty` from `0.03` to `0.10` and added `--keep-out-penalty 0.25` per disallowed `keep_out` mutation (`nXX props changed` / `deleted` / `children reordered`), making speculative Turn-2 sibling edits strictly negative EV.
3. **Balanced Contrastive Turn-2 RL Datasets (`scripts/build_v14_rl.py`):**
   - Added `synthesize_over_edit()` to generate `review_revert` decoy rows (`confirm_share=0.30`, `revert_share=0.20`).
   - Built and pushed **`mszarski/design-edits-v15-rl-gemma`** (text + `--review-geometry`) and **`mszarski/design-edits-v15-rl-gemma-vision`** (Gemma 4 Vision `BEFORE | AFTER` `#id` diffs + `--review-geometry`): `527` `train` rows (`273` `first`, `139` `review_repair`, `60` `review_confirm`, `55` `review_revert`) + `101` `heldout` rows, `0` `"judge"` tags.

---

## Priority 2 (Completed in `v15`): Multimodal Visual Review + Structural Turn-2 Gating (`--review-image-structural`)

### Diagnosis & Key Discovery
Zero-shot visual review experiments in [`PLAN_v14.md`](PLAN_v14.md) showed a modality split: rendered PNGs helped spatial/layout edits (`multi_step`, `structure`) while hurting pure token/color audits. Evaluating identical `v15 ck10` multimodal-GRPO weights across Turn-2 modes isolated why:
- **Always-image (`--review-image`, `v15_ck10_visdiff`):** `structure = 0.952`, `multi_step = 0.842`, `geo_issue_rate = 0.000`, but `goal = 0.765` (`det_pass = 0.875`) because minor visual scrutiny on pure `set` token/color edits triggered conservative tweaks.
- **Never-image (`--review-geometry`, `v15_ck10_revgeo`):** `system_audit = 1.000`, `goal = 0.882`, `propagate = 0.947`, `det_pass = 0.898`, but `multi_step = 0.789`, `structure = 0.905`, `geo_issue_rate = 0.011`.
- **Structural-gated visual diff (`--review-image-structural`, `v15_ck10_structvis`):** Attaches the side-by-side `BEFORE | AFTER` `#id` diff PNG in Turn 2 **if and only if** Turn 1 executed a structural operation (`insert`, `move`, `delete`, `duplicate`) or triggered a `4px` Playwright layout defect (`describe_new_issues`), while keeping pure `set` patches in crisp DSL text + `--review-geometry`. Live end-to-end evaluation jumped to **`det_pass = 0.932` / `pass_geo = 0.932` on `eval_v3` `dev`** (`0/88` layout bugs, `system_audit = 1.000`, `structure = 0.952`, `multi_step = 0.895`) and **`pass_geo = 0.875` (`0/88` layout bugs) on untouched `eval_v3` `test`**.

### Reproduction CLI (`v15_ck10_structvis`)
```bash
python3 scripts/eval_model.py \
  --model google/gemma-4-31B-it \
  --lora-repo mszarski/design-edit-grpo-gemma-v14-1/adapter,mszarski/design-edit-grpo-gemma-v15-visdiff-mirror/checkpoint-10 \
  --dataset mszarski/design-edits-eval-v3 --splits test \
  --backend vllm --tp 1 --thinking --revise-rounds 1 \
  --review-geometry --review-image-structural --max-soft-tokens 560 \
  --max-new-tokens 4096 --save-preds data/evals/ev3_v15_ck10_structvis.json

python3 eval_v3/grade_eval_v2.py data/evals/ev3_v15_ck10_structvis.json \
  --dataset mszarski/design-edits-eval-v3 --split test --checks-only --geometry
```

---

## Priority 3 (`v16`): Break the `0/8` Never-Solved Ceiling (`multi_step`, `pattern_copy`, `system_audit`)

### Diagnosis
Turn-2 self-review + multimodal GRPO now reaches `pass_geo = 0.903` (`159/176`) across `eval_v3` with `0/176` layout defects, leaving only `17` unsolved items across the entire `176`-item benchmark — concentrated in `0/8` never-solved prompts where on-policy GRPO receives zero positive reward signal:

### Concrete Changes
1. **Targeted contrastive hard authoring (`scripts/write_hard_items.py`):**
   - **Sibling / template `pattern_copy`:** Copying exact badge/chip/row subtree structure (`radius`, `pad`, `gap`, child ordering, and muted subtitle weights) from an existing sibling exemplar without inventing defaults (`test` `pattern_copy` is `6/9 = 0.667` vs. `1.000` on `dev`).
   - **Component spec vs. body type scale (`system_audit`):** Screens where primary/secondary button labels (`13/600`) or badges intentionally differ from body text (`13/400`), and items penalizing adding explicit `weight=` to text nodes that had none.
   - **Multi-container cascading state (`multi_step`):** Adding/removing items while simultaneously updating header counts, empty-state placeholders, and footer totals.
2. **Clean STaR guided traces strictly on `v3`-gated items (`scripts/sample_traces.py --hint` + `scripts/filter_traces.py --reject-hint-leak`):**
   - Run `--hint` **only on `0/8` items that passed `eval_v3/tool.py`'s full validator gate** (reference + alternative pass, no-op + trap fail, `4px` geometry clean), keeping median leak-free traces for a tiny warmup adapter before GRPO to convert `0/8` prompts into `sometimes-solved` prompts.

---

## Priority 4 (`v16`): Cut Latency & Serving Cost 3–5× (`26B-A4B` MoE & 1-Pass Distillation)

### Diagnosis
Production `v15` inference runs two sequential 31B dense reasoning turns (`--revise-rounds 1`, running multimodal vision encoding only on the ~`30–35%` of prompts with structural Turn-1 edits or geometry warnings).

### Concrete Changes
1. **Post-train `google/gemma-4-26B-A4B-it` (4B active MoE):**
   - `design_edit/lora.py` (`build_peft_config`) already targets Gemma 4 MoE's fused 3D `experts.gate_up_proj` and `experts.down_proj` parameters while freezing `.*router.*` and `vision_tower`.
   - Run Stage-1 median-trace SFT (`scripts/train_sft.py --match-inference-prompt`) on verified `v15_ck10_structvis` trajectories followed by two-turn multimodal GRPO (`scripts/train_grpo.py --vision`) to match 31B quality at **~4B active-parameter decoding speed**.
2. **Two-Turn → Single-Pass Self-Distillation:**
   - Construct `(Turn-1 prompt → clean reasoning + Turn-2 verified final patch)` trajectories on hard multi-step/audit items where Turn 2 caught a Turn-1 miss, then run light LoRA SFT + single-turn GRPO for latency-constrained 1-pass serving.

---

## Priority 5 (`v16`): Expand Benchmark Power (`eval_v3` `n=250+`) & Real-Design Transfer

### Concrete Changes
1. **Grow `eval_v3` `test` from `88` to `250+` items (`eval_v3/build_workflow.js`, `eval_v3/tool.py`):**
   - At `n=88`, paired bootstrap 95% CIs span `±4.5–6.0` pts (`+1.1` pts is `[-0.045, +0.068]`). Authoring and blind-reviewing ~`160` additional screen-disjoint test items cuts paired noise below `±2.5` pts so `1.5–2.0` pt improvements are statistically decisive.
2. **Real Figma / DOM Trees (Importer + Held-Out Eval):**
   - Build a Figma REST API (and/or Playwright DOM) → DSL converter to test and train on real-world component trees (`150–400` nodes, generic `"Frame 42"` layer names, nested auto-layout wrappers, and mixed local overrides).
3. **Human-Written Request Split:**
   - Collect `100+` unscripted designer edit requests on real/realistic screens as an eval-only split to verify zero inflation from LLM-written phrasing.

---

## `v15` Go / No-Go Gate Outcomes

- **`heldout` (`k=4`, `T=1.0`):** `+4.5` pts (`0.686` vs. `0.641` clean base) with `think_words_median = 375.5` (`+4.2%` vs. `360.5` plain Gemma — well within `±25%`).
- **`eval_v3` `dev` (`--revise-rounds 1 --review-geometry --review-image-structural`):** **PASSED** — `det_pass = 0.932` (`≥ 0.93`), `pass_geo = 0.932` (`≥ 0.91`, `0/88` layout bugs), `v3_system_audit = 1.000` (`≥ 0.833`).
- **`eval_v2.2` `dev` (`--revise-rounds 1 --review-geometry --review-image-structural`):** **PASSED** — `det_pass = 0.944` / `pass_geo = 0.944` (`+1.5` pts `pass_geo` over `v14.1 ck20_review`, `0/198` layout bugs, `structure = 1.000`).
- **Untouched `test` (`eval_v3` `n=88` & `eval_v2.2` `n=200`, single-shot):** **`eval_v3` `test` `pass_geo = 0.875` (`0/88` layout bugs, `criteria = 0.947` — both new all-time highs; full `eval_v3` `n=176` `pass_geo = 0.903`)**; **`eval_v2.2` `test` `det_pass = 0.940` / `pass_geo = 0.935`** (above the `≥ 0.93` gate).

## What Not to Repeat
- Running more RL steps on already-saturated prompt pools without new `sometimes-solved` coverage.
- Best-of-`N` majority voting (`design_edit/vote.py`) — remaining misses are systematic, not sampling noise.
- Comparing different base models on a `heldout` split conditioned on one model's `sometimes-solved` items.
- Same-family item authoring + judging (e.g., `DeepSeek` judging `DeepSeek`).
