# Next Steps (`v15` Roadmap — Post-`v14.1`)

With `v14.1 ck20 + 1 review` (`mszarski/design-edit-grpo-gemma-v14-1/adapter` on `google/gemma-4-31B-it`), all `v12–v14` regressions are resolved:
- **Untouched `eval_v3` `test` (`n=88`, 1 review round):** **`0.886`** (`78/88`, `pass_geo = 0.864`, `557` median thinking words, `new_lint = 0.0341`) — `+25.0` pts over `v13` (`0.636`), `+12.5` pts over single-pass plain Gemma (`0.761`), `+7.9` pts over `Qwen 3.8 27B + review` (`0.807`), and `+1.1` pts over `plain Gemma + review` (`0.875`).
- **Untouched `eval_v2.2` `test` (`n=200`, 1 review round):** **`0.955`** (`191/200`, `pass_geo = 0.945`, `structure = 1.000`, `consistency = 1.000`, `direct = 0.980`).
- **Screen-disjoint RL `heldout` (`n=101`, `k=4`):** `0.641` clean base → **`0.683`** (`+4.2` pts at `ck20`, `lr=1e-5`) → **`0.720`** (`+7.9` pts at `ck30`, `lr=4e-5`).

For the current end-to-end architecture and runbook see [`PIPELINE.md`](PIPELINE.md); for the `v14` / `v14.1` empirical log see [`PLAN_v14.md`](PLAN_v14.md).

---

## Priority 1: Capture `ck30`'s `+7.9` pt RL Gain Without Turn-2 Over-Editing (Highest Immediate ROI)

### Diagnosis
Pushing `lr` from `1e-5` (`ck20`, `kl ≈ 0.0007`) to `4e-5` (`ck30`, `kl ≈ 0.0038`) nearly doubled single-turn `heldout` gains (`+4.2` → **`+7.9` pts**, `95%` CI `[+0.020, +0.141]`) and lifted `v3_structure` (`0.905 → 0.952`) and `eval_v2.2` `dev` (`0.934 → 0.944`). Yet two-turn `eval_v3 + review` `dev` fell (`0.909 → 0.830`) almost exclusively on **`keep_out` (`nXX props changed`)**: during Turn 2 (`"Check the result against the request and the design system"`), `--uncovered-penalty 0.03` in `scripts/train_grpo.py` is much smaller than the `+0.70` binary pass jump from catching a missed target node, so an aggressive policy learns to sweep neighboring siblings and "fix" deliberate off-scale screen decoys.

### Concrete Changes (Implemented in `v15`)
1. **Zero-`gpt-oss-120b` Deterministic Checks (`design_edit/checks.py`, `scripts/train_grpo.py`):**
   - Recursive `strip_redundant_judge_checks()` removes all redundant `"judge"` markers (`55/55` in `train`, `2/2` nested in `heldout`), eliminating `100%` of external OpenRouter LLM judge calls during GRPO, trace filtering, and eval sweeps (`100%` reference pass, `100%` no-op `score=0.0`).
2. **Stricter Over-Edit Reward Shaping (`scripts/train_grpo.py`):**
   - Raised `--uncovered-penalty` from `0.03` to `0.10` and added `--keep-out-penalty 0.25` per disallowed `keep_out` mutation (`nXX props changed` / `deleted` / `children reordered`), making speculative Turn-2 sibling edits strictly negative EV.
3. **Balanced Contrastive Turn-2 RL Datasets (`scripts/build_v14_rl.py`):**
   - Added `synthesize_over_edit()` to generate `review_revert` decoy rows (`confirm_share=0.30`, `revert_share=0.20`).
   - Built and pushed **`mszarski/design-edits-v15-rl-gemma`** (text + `--review-geometry`) and **`mszarski/design-edits-v15-rl-gemma-vision`** (Gemma 4 Vision `BEFORE | AFTER` `#id` diffs + `--review-geometry`): `527` `train` rows (`273` `first`, `139` `review_repair`, `60` `review_confirm`, `55` `review_revert`) + `101` `heldout` rows, `0` `"judge"` tags.

---

## Priority 2: Break the `0/8` Never-Solved Ceiling (`multi_step`, `structure`, `system_audit`)

### Diagnosis
Turn-2 self-review already harvests most of base Gemma's `1/8..7/8` self-consistency distribution (`0.761 → 0.875` zero-shot), and on-policy GRPO gets zero positive signal on prompts where `0/8` rollouts pass (`21` `eval_v3` items fail across all evaluated models). Those remaining failures are systematic convention and layout-math gaps rather than sampling noise:

### Concrete Changes
1. **Targeted contrastive hard authoring (`scripts/write_hard_items.py`):**
   - **Component spec vs. body type scale (`system_audit`):** Screens where primary/secondary button labels (`13/600`) or badges intentionally differ from body text (`13/400`), and items penalizing adding explicit `weight=` to text nodes that had none.
   - **Explicit flex & pixel arithmetic (`multi_step`, `structure`):** Merging, splitting, or re-nesting sibling cards/columns while recomputing container `w`, `gap`, and `pad` so `pass_geo` doesn't lose `2.2` pts (`0.886 → 0.864`) to `4px` overflow/clipping in `design_edit/geometry.py`.
   - **Implied state propagation (`propagate`, `goal`):** Updating dependent counters, summary totals, or selection badges whenever list items are added, deleted, or toggled.
2. **Clean STaR guided traces strictly on `v3`-gated items (`scripts/sample_traces.py --hint` + `scripts/filter_traces.py --reject-hint-leak`):**
   - Earlier rationalization (`v13`) gained little (`+0.2 ± 2.5`) because noisy `v2.1` references taught arbitrary choices.
   - Running `--hint` **only on `0/8` items that passed `eval_v3/tool.py`'s full validator gate** (reference + alternative pass, no-op + trap fail, `4px` geometry clean), keeping median leak-free traces for a tiny warmup adapter before GRPO, converts `0/8` prompts into `sometimes-solved` prompts that GRPO can reinforce.

---

## Priority 3: Cut Latency & Serving Cost 3–5× (`26B-A4B` MoE & 1-Pass Distillation)

### Diagnosis
Production `v14.1` inference runs **two sequential 31B dense reasoning turns** (`--revise-rounds 1`, ~`557` median thinking words total). Single-pass `ck20` scores `0.773` vs. `0.886` with review (`-11.3` pts).

### Concrete Changes
1. **Post-train `google/gemma-4-26B-A4B-it` (4B active MoE):**
   - `design_edit/lora.py` (`build_peft_config`) already targets Gemma 4 MoE's fused 3D `experts.gate_up_proj` and `experts.down_proj` parameters while freezing `.*router.*`.
   - Run Stage-1 median-trace SFT (`scripts/train_sft.py --match-inference-prompt`) on verified `v14.1 ck20 + review` trajectories (lifting `26B-A4B`'s zero-shot `0.85` patch validity above `0.98`), followed by two-turn GRPO (`scripts/train_grpo.py`). Goal: match 31B quality at **~4B active-parameter decoding speed**.
2. **Two-Turn → Single-Pass Self-Distillation:**
   - Construct `(Turn-1 prompt → clean reasoning + Turn-2 verified final patch)` trajectories on hard multi-step/audit items where Turn 1 missed an instance and Turn 2 caught it, then run light LoRA SFT + single-turn GRPO to close the `0.773 → 0.886` single-pass gap for latency-constrained deployments.

---

## Priority 4: Train Multimodal Visual Review Jointly in Two-Turn RL

### Diagnosis
Zero-shot visual review experiments in [`PLAN_v14.md`](PLAN_v14.md) showed a consistent split: passing rendered before/after PNGs in Turn 2 lifted **`multi_step` by `+12` pts (`0.794 → 0.912`)** across every test, but hurt `system_audit` (`0.867 → 0.600`) and `structure` because the untuned model couldn't read exact hex/px tokens off a screenshot and impulsively "polished" unrequested visual details.

### Concrete Changes & Zero-Shot `eval_v3` `dev` (`n=88`) Ablation
- **Symbolic rendered layout feedback (implemented — `--review-geometry`):** `geometry.Renderer.describe_new_issues` + `revise.review_message(..., renderer=...)` inject exact Chromium pixel overflow/clip/overlap deltas into Turn-2 review. Zero-shot on `ck20` (`ck20_revgeo`), **`geo_issue_rate` drops from `0.011` to `0.000` (`0/88` layout defects)** with **`0.0` net `pass_geo` loss (`0.898` vs. `0.898`)** and zero regression across `goal`, `multi_step`, `pattern_copy`, `propagate`, and `system_audit`.
- **Side-by-side `BEFORE | AFTER` `#id` visual diff (implemented — `--review-image` / `--vision`):** `render.to_diff_html` + `geometry.Renderer.diff_screenshot` render zero-layout-shift `#nXX` pill overlays on changed `AFTER` nodes (`max_soft_tokens=560`, `image`-before-`text` ordering per Gemma 4 Vision). Zero-shot on text-trained `ck20` (`ck20_visdiff`), the visual diff **fixes two `v3_structure` `keep_out` failures (`a1i15`, `a2i10`)** that neither `ck20_review` nor `ck20_revgeo` solved, keeps `system_audit = 0.833` and `geo_issue_rate = 0.000`, while over-conservatively reverting legitimate cascading/consistency badges on `4` items (`+2/-5` before multimodal RL calibration).
- **4-Way `eval_v3` `dev` (`n=88`, `--checks-only --geometry`) Summary:**
  - `gemma_review` (plain Gemma 4 31B + text review): `det_pass = 0.920`, `geo_issue_rate = 0.011`, `pass_geo = 0.909`, `system_audit = 0.667`
  - `ck20_review` (`v14.1 ck20` + text review): `det_pass = 0.909`, `geo_issue_rate = 0.011`, `pass_geo = 0.898`, `system_audit = 0.833`
  - `ck20_revgeo` (`v14.1 ck20` + `--review-geometry`): `det_pass = 0.898`, **`geo_issue_rate = 0.000`**, **`pass_geo = 0.898`**, `system_audit = 0.833`
  - `ck20_visdiff` (`v14.1 ck20` + Gemma 4 Vision diff, zero-shot pre-RL): `det_pass = 0.875`, **`geo_issue_rate = 0.000`**, `pass_geo = 0.875`, `system_audit = 0.833` (`+2` `keep_out` structure wins / `-5` uncalibrated badge reverts)
- **Next Execution Step — Short Multimodal GRPO Calibration (`15–20` steps from `ck20` on `1× H200`):**
  - Fine-tune from `mszarski/design-edit-grpo-gemma-v14-1` (`adapter`) on `mszarski/design-edits-v15-rl-gemma-vision` with `--vision --max-soft-tokens 560 --geometry --uncovered-penalty 0.10 --keep-out-penalty 0.25 --lr 2e-5 --max-steps 20` (keeping `vision_tower` frozen via `lora.build_peft_config`) so the policy calibrates `review_confirm` vs. `review_revert` on `#id` badges while preserving `geo_issue_rate = 0.000`.

---

## Priority 5: Expand Benchmark Power (`eval_v3` `n=250+`) & Real-Design Transfer

### Concrete Changes
1. **Grow `eval_v3` `test` from `88` to `250+` items (`eval_v3/build_workflow.js`, `eval_v3/tool.py`):**
   - At `n=88`, paired bootstrap 95% CIs span `±4.5–6.0` pts (`+3/−2` separates `0.886` from `0.875`). Authoring and blind-reviewing ~`160` additional screen-disjoint test items cuts paired noise below `±2.5` pts so `2`-point improvements are statistically decisive.
2. **Real Figma / DOM Trees (Importer + Held-Out Eval):**
   - Every screen in `eval_v2.2` and `eval_v3` is LLM-authored (`45–110` nodes) with clean semantic names. Build a Figma REST API (and/or Playwright DOM) → DSL converter to test and train on real-world component trees (`150–400` nodes, generic `"Frame 42"` layer names, nested auto-layout wrappers, and mixed local overrides).
3. **Human-Written Request Split:**
   - Collect `100+` unscripted designer edit requests on real/realistic screens as an eval-only split to verify zero inflation from LLM-written phrasing.

---

## Proposed `v15` Go / No-Go Gates (Select Strictly on `dev`, Report Once on `test`)

- **`heldout` (`k=4`, `T=1.0`):** `≥ +7.0` pts over clean `k=4` base sample, with `think_words_median` within `±25%` of plain Gemma.
- **`eval_v3` `dev` (`--revise-rounds 1`, `--geometry`):** `det_pass ≥ 0.93` and `pass_geo ≥ 0.91`, with zero drop on `v3_system_audit` (`≥ 0.833`) and `keep_out` failure rate `≤` plain Gemma + review.
- **`eval_v2.2` `dev` (`--revise-rounds 1`, `--geometry`):** `det_pass ≥ 0.945` (no regression on concrete/local edits).
- **Untouched `eval_v3` `test` target:** **`≥ 0.92` `pass` / `≥ 0.90` `pass_geo`** (statistically significant paired win over `plain Gemma + review`).

## What Not to Repeat
- Running more RL steps on already-saturated prompt pools without new `sometimes-solved` coverage.
- Best-of-`N` majority voting (`design_edit/vote.py`) — remaining misses are systematic, not sampling noise.
- Comparing different base models on a `heldout` split conditioned on one model's `sometimes-solved` items.
- Same-family item authoring + judging (e.g., `DeepSeek` judging `DeepSeek`).
