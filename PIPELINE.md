# End-to-End Pipeline & Agent Playbook (`design_edit`)

This document explains how the entire **data generation → verification → trace sampling → SFT → two-turn review RL (GRPO) → evaluation** pipeline works, how every file and dataset schema fits together, **what went wrong across rounds v1–v14 (and why)**, and the exact commands and gates needed for another agent to reproduce or adapt the recipe from scratch.

For the chronological experiment log see [`README.md`](README.md) and [`PLAN_v14.md`](PLAN_v14.md); for the short domain-general summary see [`RECIPE.md`](RECIPE.md); for the post-`v14.1` roadmap see [`NEXT_STEPS.md`](NEXT_STEPS.md).

---

## 1. System Architecture & Dataflow

The task is **(design system, UI design tree, natural-language request) → minimal edit patch**. The model never rewrites the whole document; it emits line-oriented patch operations that are deterministically parsed, applied to the tree, rendered in headless Chromium, and graded on their **resulting effect**.

```mermaid
flowchart TD
    subgraph S0["Stage 0: Representation & Evaluation (Build First)"]
        DSL["design_edit/schema.py: Node Tree + DSL + Patch Ops + diff()"]
        DS["design_edit/design_system.py: Seeded Scales, Colors, States"]
        CONV["eval_v3/CONVENTIONS.md + SPEC.md"]
        GATE["eval_v3/tool.py: Validator Gate (Ref + Alt Pass, No-Op + Trap Fail)"]
        EV3["eval_v3/build_eval_v3.py: Screen-Disjoint Dev/Test Benchmark"]
        DSL --> GATE
        DS --> GATE
        CONV --> GATE
        GATE --> EV3
    end

    subgraph S1["Stage 1: Training Prompt Pool"]
        PROC["generator.py + edits.py + build_dataset.py + paraphrase.py"]
        REAL["recheck_train_real.py: Concrete Realistic Items Re-Gated under v2.2"]
        HARD["write_hard_items.py: Multi-Step / Propagate / Audit / Pattern-Copy / Goal"]
        VET["Cross-Family Check-vs-Judge Audit (Flagged Items Fixed by Blind Reviewer)"]
        POOL["build_v14_train.py: Balanced Hard + Concrete Pool (--max-concrete-ratio 1.0)"]
        PROC --> POOL
        REAL --> POOL
        HARD --> VET --> POOL
    end

    subgraph S2["Stage 2: Rollout Sampling & Dataset Construction"]
        SAMP["sample_traces.py: Gemma 4 31B IT (Thinking On, k=8, skip_special_tokens=False)"]
        FILT["filter_traces.py: Optional SFT Rows (Median Trace, Capped Confirm Ratio)"]
        RLB["build_v14_rl.py: Screen-Disjoint Train/Heldout + Turn-1 & Turn-2 Review Prompts"]
        POOL --> SAMP
        SAMP --> FILT
        SAMP --> RLB
    end

    subgraph S3["Stage 3: Training (gemma-trainer + Unsloth / TRL)"]
        SFT["train_sft.py (Optional): LoRA/QLoRA on Structured reasoning_content + content"]
        GRPO["train_grpo.py: GRPO with Checks + DS-Aware Lint + 4px Geometry + Subjective Judge"]
        FILT -.-> SFT
        RLB --> GRPO
        SFT -.-> GRPO
    end

    subgraph S4["Stage 4: Checkpoint Selection & Final Evaluation"]
        HELD["score_heldout.py: Held-Out Solve Rate + Thinking Length Gate"]
        EVAL["eval_model.py (--revise-rounds 1) + grade_eval_v2.py (--geometry) + compare.py"]
        GRPO --> HELD --> EVAL
        EV3 --> EVAL
    end
```

### Stage-by-Stage Pipeline Walkthrough (Data Generation → Training → Evaluation)

1. **Representation & Seeded Design Systems (`schema.py`, `design_system.py`, `prompts.py`):**
   - UI screens (`frame`, `text`, `rect`, `image`) serialize into a compact 1-line-per-node indented DSL with stable node IDs (`frame#n10 "Card" layout=col w=360 gap=16 pad=24 fill=#FFFFFF`).
   - Models output only 5 deterministic patch ops (`set`, `unset`, `delete`, `move`, `insert`). `apply_patch` applies them to `before`, and `diff(before, after)` derives canonical reference patches by construction.
   - Each screen is paired with a seeded `design_system` string defining brand/danger/surface/text hex tokens, `(size/weight)` type scales, spacing scales, corner radii, and component states (`primary`/`secondary`/`disabled` buttons, active/inactive tabs), giving state and audit requests exact ground truth.
2. **Grading Primitives & Benchmark Gate (`checks.py`, `rewards.py`, `render.py`, `geometry.py`, `eval_v3/tool.py`):**
   - **Structural checks (`grade_checks`):** Keep-in checks verify target properties, newly created nodes (`new_node` with `after`/`before` adjacency and `text_or_name` matching), deletions, sibling order, equality (`same`), counts, and `any`/`all` alternative branches; keep-out (`allowed`) and `uncovered_changes` penalize any unrequested edit, reorder, deletion, or child insertion outside allowed nodes. Scores are renormalized against the no-op (`before` scores `0.0`).
   - **Design-system lint (`new_lint_issues`):** Reads each item's `design_system` to enforce contrast and type/spacing/radius scales while exempting `pattern_copy` clones that intentionally match pre-existing off-system elements.
   - **Rendered `4px` geometry (`geometry.py`):** Renders `before` and `after` to Flexbox HTML in headless Chromium (~20 ms/design) and flags newly introduced `clip`, sibling `overlap`, `text_overflow`, and `offscreen` layout bugs.
   - **Validator gate (`eval_v3/tool.py`):** Every benchmark and hard training item must prove that its reference passes, at least one distinct alternative passes, the unedited screen fails, and at least one plausible wrong trap patch fails `grade_checks`.
3. **Disjoint Training Pool Generation & Cross-Family Vetting (`generator.py`, `recheck_train_real.py`, `write_hard_items.py`, `build_v14_train.py`):**
   - Combines fast procedural forward + reverse-repair edits (`seeds 0..19999`), concrete realistic screens re-gated under `v2.2` conventions (`seeds 100000+`), and LLM-authored hard large-screen items (`seeds 60000+`, 45–110 nodes across 40 training-only screen types disjoint from `eval_v2.2` `9000+` and `eval_v3` `50000+`).
   - Automated hard items are vetted by sampling `k=4` base answers and comparing `grade_checks` against a **cross-family** LLM judge (`openai/gpt-oss-120b` judging `DeepSeek-V4.1-Flash`-authored items); ~15–20% disagreement items are repaired or rejected by a blind reviewer agent.
   - `build_v14_train.py` caps easy concrete items (`--max-concrete-ratio 1.0`) so short-thought local edits cannot dilute multi-step reasoning.
4. **Rollout Sampling & Two-Turn RL Dataset Construction (`sample_traces.py`, `filter_traces.py`, `build_v14_rl.py`, `revise.py`):**
   - `sample_traces.py` draws `k=8` thinking rollouts per prompt from `google/gemma-4-31B-it` (`T=1.0`, `4096` max tokens, `skip_special_tokens=False` to preserve `<channel|>` token `101`).
   - For smaller/MoE bases whose zero-shot syntax validity is <85%, `filter_traces.py --select median --max-confirm-ratio 0.25` builds inference-matched SFT traces (`train_sft.py`); for `Gemma 4 31B-it` (>95% valid), training goes straight to GRPO.
   - `build_v14_rl.py` drops `8/8` always-solved prompts, `0/8` never-solved prompts, and geometry-broken references, splits **by screen** into `train` (`436`) and `heldout` (`101`), and pairs Turn-1 `first` prompts with Turn-2 `review_repair` (flawed Turn-1 patch + `revise.review_message`) and `review_confirm` (passing Turn-1 patch + `review_message`) conversations so RL optimizes the exact 2-turn inference loop.
5. **GRPO Training (`train_grpo.py`, `lora.py`):**
   - Runs token-level DAPO/GRPO (`loss_type="dapo"`) with `lora.build_peft_config` targeting only the 7 decoder linear projections (`vision_tower`/`audio_tower` excluded; 3D `experts.*` targeted and `.*router.*` frozen on `26B-A4B` MoE), supporting either **1× H200 Unsloth 4-bit QLoRA** (`--unsloth`) or **2× H200 vLLM-server rollout mode** (`--vllm-server`).
   - `schema.split_reasoning` splits completions on raw token IDs (`<channel|>` `101` or `</think>`), returning `""` on unclosed thoughts.
   - Reward (`--reward checks --geometry --judge-subjective`) scores `-0.5` on invalid/DSL-violating patches and `0.7 * passed + 0.3 * score - 0.03 * uncovered - 0.05 * new_geo_issues` on valid patches (blocking `passed` on any new `4px` geometry defect, and calling cached parallel `openai/gpt-oss-120b` on `{"judge": ...}` criteria), with `--mask-truncated`, `beta=0.01`, `lr=1e-5` cosine schedule, `max_grad_norm=0.5`, and 16 prompts × 8 rollouts per step.
6. **Gated Checkpoint Selection & Single-Shot Test Evaluation (`run_v14_1_eval_sweep.py`, `score_heldout.py`, `eval_model.py`, `grade_eval_v2.py`):**
   - Checkpoints are materialized (`materialize_ckpts.py`), evaluated at `--max-new-tokens 8192 --max-model-len 20480 --revise-rounds 1`, and gated strictly on clean `k=4` `heldout` (`≥ +4.0` pts, thinking length within `±25%`) plus `eval_v3` `dev` and `eval_v2.2` `dev`.
   - Only the single locked `dev` winner (`ck20`) is scored once on untouched `eval_v3` `test` and `eval_v2.2` `test` with paired bootstrap 95% confidence intervals.

### Core Modules (`design_edit/`)

| Module | Responsibility |
| :--- | :--- |
| `design_edit/schema.py` | Node tree (`frame`, `text`, `rect`, `image`), 1-line-per-node indented DSL (`serialize` / `parse`), 5 patch ops (`set`, `unset`, `delete`, `move`, `insert`), `apply_patch`, canonical `diff(a, b)`, `strip_fences`, and `split_reasoning` (token-ID and delimiter splitting for `<channel\|>` and `</think>`). |
| `design_edit/design_system.py` | Deterministic `sample_design_system(seed)` and `render_design_system(ds)` defining brand/danger/neutral hex tokens, `(size/weight)` type scales, spacing scales, corner radii, and button/tab states so vague state requests ("disable Save", "make Delete destructive") have unambiguous ground truth. |
| `design_edit/prompts.py` | `SYSTEM_PROMPT` specifying exact DSL properties and enum values (`layout=row\|col`, `align=start\|end\|center\|stretch`, `justify=start\|end\|center\|between` — explicitly preventing CSS `space-between` hallucinations). |
| `design_edit/checks.py` | Machine-verifiable grading (`grade_checks`): **keep-in** conditions (`node`, `new_node` with `after`/`before`, `deleted`, `exists`, `order`, `same`, `count`, `any`, `all`, plus `{"judge": ...}` markers), **keep-out** (`allowed` node IDs — flagging deleted, moved, prop-changed, reordered, or newly-inserted children outside `allowed`), and `uncovered_changes` (changes on existing nodes that no check mentions). Score is renormalized against the unedited design so a no-op always scores `0.0`. |
| `design_edit/rewards.py` | Effect-based reference scoring (`change_facts`, `fact_f1`, `relax` rules, `alts`), spatial `placement_violations`, design-system-aware `lint(doc, ds_text)`, and `new_lint_issues(before, after, ds_text)` (which exempts newly inserted `pattern_copy`/`duplicate` clones that match pre-existing off-system values on the screen). |
| `design_edit/render.py` & `geometry.py` | Renders DSL trees to Flexbox HTML in headless Chromium (Playwright), detects **newly introduced** layout defects (`clip`, `overlap`, `text_overflow`, `offscreen`) at a `4px` tolerance (`TOL = 4.0`), and formats exact pixel-overflow deltas via `describe_new_issues` / `format_issue_details`. |
| `design_edit/revise.py` | Constructs the Turn-2 self-review user message (`review_message`): applies the model's Turn-1 patch and shows plain-English `describe_changes(before, after)` + optional rendered Chromium pixel diagnostics (`--review-geometry`) + `serialize(after)` (or the exact `PatchError` if invalid), asking the model to confirm or emit a corrected complete patch relative to the original design. |
| `design_edit/lora.py` | `gemma-trainer` compliant PEFT `build_peft_config` (scoping to the 7 decoder linear layers, excluding frozen `vision_tower`/`audio_tower`, and targeting 3D `experts.*` while freezing `.*router.*` on `26B-A4B` MoE), `build_bnb_config`, `load_unsloth_model` (`FastVisionModel`), `stop_token_ids` (including `<turn\|>`), and `fp32`-safe multi-adapter `merge_adapter`. |

---

## 2. Seed Ranges & Data Schemas (Preventing Contamination)

Every screen generator and design-system sampler is seeded. **Never overlap seed ranges across train, dev, and test:**

| Split / Dataset | Seed Range | Screen Size | Purpose |
| :--- | :--- | :--- | :--- |
| Procedural v1–v9 (`build_dataset.py`) | Train `0..19999`, Test `1000000+` | 12–30 nodes | Fast coverage of all 5 patch ops and basic properties. |
| `eval_v2` / `eval_v2.2` | `9000+` | 15–45 nodes | Realistic LLM-written screens, 5 edit kinds, blind-reviewed (`dev` 198 / `test` 200). |
| `eval_v3` (`eval_v3/build_eval_v3.py`) | `50000+` | 45–110 nodes (median 83) | Hard multi-step, propagate, structure, pattern-copy, goal, and system-audit benchmark (`dev` 88 / `test` 88, disjoint screen types from train). |
| Hard training (`write_hard_items.py`) | `60000+` | 45–110 nodes | Disjoint `TRAIN_SCREENS` list (`40` app types not in `eval_v2` or `eval_v3`). |
| Realistic training (`train_real`) | `100000+` | 15–45 nodes | Concrete realistic items re-graded under `CONVENTIONS.md` (`recheck_train_real.py`). |

### Canonical Dataset Row Schema (`.jsonl` / Hub Dataset)
Every training and evaluation row shares this superset of columns (unused fields default to `""` or `"[]"`):
- `prompt`: `[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Design system:\n...\n\nDesign:\n...\n\nRequest: ..."}]` (for Turn-2 review rows, `prompt` appends `[{"role": "assistant", "content": turn1_patch}, {"role": "user", "content": review_message}]`).
- `completion`: `[{"role": "assistant", "content": patch_or_trace}]`.
- `before`, `after`: Serialized DSL strings before and after the reference patch.
- `design_system`: Rendered design-system string (**must be preserved through `select_columns` into RL and check grading**).
- `instruction`: Raw user request string.
- `kind`: Edit category (e.g., `v3_goal`, `v3_multi_step`, `v3_propagate`, `v3_structure`, `v3_system_audit`, `v3_pattern_copy`).
- `criteria`: JSON list of human/LLM-gradable rubric strings, ending with `"Nothing unrelated to the request changes."`
- `checks`: JSON list of deterministic check dicts (`design_edit/checks.py`).
- `allowed`: JSON list of existing node IDs that valid solutions may modify/delete/reorder/insert into.
- `screen`, `item_id`, `turn` (`"first"`, `"review_repair"`, `"review_confirm"`), `base_solve_rate`.

---

## 3. Reproducible Step-by-Step Runbook (From Scratch)

### Step 0: Verify Local Unit Tests First
Before spending a dollar on API calls or GPUs, verify the DSL, diff, checks, lint, geometry, reasoning splitter, and LoRA builders:
```bash
pytest tests/ -q
```

### Step 1: Build & Audit the Hard Evaluation Benchmark First (`eval_v3`)
Never train before locking a trustworthy, blind-reviewed benchmark:
1. Read [`eval_v3/SPEC.md`](eval_v3/SPEC.md) and [`eval_v3/CONVENTIONS.md`](eval_v3/CONVENTIONS.md).
2. Author screens (`screens/<sid>.dsl` + `screens/<sid>.json` with `ds_seed` in `50000+`) and proposals (`proposals/<iid>.json`) using `eval_v3/tool.py`:
   ```bash
   python eval_v3/tool.py screen s01
   python eval_v3/tool.py save s01_01
   ```
   **What `tool.py save` enforces:**
   - Screen has 35–120 nodes, unique IDs, valid DSL keys/hex colors/numeric values.
   - Checks contain no unknown/inert keys (`checks.check_problems`) and never hardcode IDs of newly created nodes (`id_and_text_problems`).
   - Reference patch **and at least one distinct alternative patch** apply cleanly, change the document, and pass `grade_checks(..., ds)`.
   - Unedited `before` design fails at least one check.
   - At least one plausible wrong **trap** patch applies cleanly and **fails** the deterministic checks (`caught_by="checks"`).
3. Have a **separate, blind reviewer agent** (never shown model outputs) attempt its own valid alternative answer on each item via `tool.py try`, fix overly narrow `checks` or missing `allowed` IDs, and approve via `tool.py approve`.
4. Package into a screen-disjoint `dev` / `test` dataset:
   ```bash
   python eval_v3/build_eval_v3.py --work data/eval_v3_work --out data/eval_v3.jsonl --push <org>/design-edits-eval-v3
   ```

### Step 2: Establish the Untuned Base + Review Baseline
Screen candidate `-it` reasoning checkpoints on `eval_v3` **with `--revise-rounds 1`** (the text review loop adds **+12.6 pts** zero-shot on Gemma 4 31B and must be part of both baseline and final inference):
```bash
hf jobs uv run --flavor h200 --timeout 2h --secrets HF_TOKEN scripts/eval_model.py \
    --dataset <org>/design-edits-eval-v3 --model google/gemma-4-31B-it \
    --vllm --revise-rounds 1 --max-new-tokens 4096 --max-model-len 12288 \
    --results-repo <org>/design-edit-evals --tag gemma4_base_rev1

python scripts/grade_eval_v2.py --dataset data/eval_v3.jsonl \
    --outputs eval_test_gemma4_base_rev1.json --names gemma4_base_rev1 --geometry
```
Record `pass`, `pass_geo`, `think_words_median`, and `patch_lines_median` separately on `dev` and `test`.

### Step 3: Generate & Vet the Hard + Concrete Training Pool
1. **Generate hard v3-style items** on disjoint screen types (`seeds 60000+`):
   ```bash
   python scripts/write_hard_items.py --work data/hard_batch1 --n-screens 200 \
       --writer deepseek-ai/DeepSeek-V4.1-Flash --think --prefix f1
   ```
   *(Auto-repair in `tool.text_or_name` converts `new_node` `text_contains` checks to accept `name_contains` as well, matching `CONVENTIONS.md` Rule 3.)*
2. **Vet automated items via Cross-Family Check-vs-Judge Disagreement:**
   Sample 4 answers per gated item from `google/gemma-4-31B-it` (`sample_traces.py`), grade each answer with both `grade_checks` and an LLM judge from a **different model family than the writer** (e.g., `openai/gpt-oss-120b` or Claude/Gemini — **never** `DeepSeek` judging `DeepSeek`!), and send only the ~15–20% disagreement items to a blind agent reviewer for repair/rejection.
3. **Re-grade concrete realistic items** (optional coverage stabilizer) and assemble a **1:1 balanced** pool:
   ```bash
   python scripts/recheck_train_real.py --dataset <org>/design-edits-v11-real --out data/train_real_v22.jsonl
   python scripts/build_v14_train.py --hard data/hard_opus data/hard_batch1_reviewed \
       --concrete data/train_real_v22.jsonl --max-concrete-ratio 1.0 \
       --out data/v14_pool.jsonl --push <org>/design-edits-v14-pool
   ```

### Step 4: Sample `k=8` Rollouts & Build the Two-Turn Review RL Dataset
1. Sample 8 thinking rollouts per prompt from `google/gemma-4-31B-it` (`temperature=1.0`, `4096` max tokens, `skip_special_tokens=False` — `sample_traces.py` sets `skip_special_tokens=False` automatically):
   ```bash
   hf jobs uv run --flavor h200 --timeout 4h --secrets HF_TOKEN scripts/sample_traces.py \
       --dataset <org>/design-edits-v14-pool --split train --model google/gemma-4-31B-it \
       --k 8 --temperature 1.0 --max-new-tokens 4096 --max-model-len 12288 \
       --out-repo <org>/design-edit-traces --out-name gemma_v14_pool_k8.jsonl
   ```
2. Build screen-disjoint `train` and `heldout` RL splits **with Turn-2 `review_repair` + `review_confirm` prompts included**:
   ```bash
   python scripts/build_v14_rl.py --dataset data/v14_pool.jsonl --traces gemma_v14_pool_k8.jsonl \
       --out-dir data/v14_rl_gemma --n-heldout 100 --review-ratio 0.6 \
       --geometry --include-judge-items --push <org>/design-edits-v14-rl-gemma
   ```
   *(Target pool size: **400–800+ training prompts** after adding Turn-2 review prompts; <250 prompts causes rapid prompt memorization.)*

> **When should you run Stage 1 SFT (`train_sft.py`) vs going straight to GRPO?**
> - **Go straight from `google/gemma-4-31B-it` to GRPO** when the base model already follows the patch syntax reliably (>95% valid patches, `0.874` on `eval_v3` with review). SFT on a strong model's own rejection-sampled traces mostly sharpens what it already knows (+0 to +1 pt) and risks narrowing output diversity before RL.
> - **Run SFT first (`train_sft.py`)** only when adapting a smaller/faster checkpoint (e.g., `google/gemma-4-12B-it`, `E4B-it`, or `26B-A4B-it` MoE) whose zero-shot patch-format validity is <85%. When you do run SFT, sample with `--review`, filter via `filter_traces.py --review --select median --max-confirm-ratio 0.25`, and train with `--lr 1e-4 --val-frac 0.05 --unsloth`.

### Step 5: Run GRPO (`train_grpo.py`) — Single-GPU Unsloth QLoRA or 2×GPU vLLM Server
Upload the latest `design_edit/` and `scripts/` code to the dataset repo's `code/` directory (`build_v14_rl.py --push` does this automatically), then launch GRPO:

**Option A — Single H100/H200 GPU (`--unsloth` 4-bit QLoRA, lowest cost):**
```bash
hf jobs uv run --flavor h200 --timeout 6h --secrets HF_TOKEN scripts/train_grpo.py \
    --dataset <org>/design-edits-v14-rl-gemma --model google/gemma-4-31B-it \
    --output <org>/design-edit-grpo-gemma-v14-1 --unsloth \
    --reward checks --geometry --judge-subjective --judge-model openai/gpt-oss-120b \
    --uncovered-penalty 0.03 --mask-truncated --beta 0.01 \
    --lr 1e-5 --lr-scheduler cosine --max-grad-norm 0.5 --weight-decay 0.01 \
    --batch-size 2 --grad-accum 16 --num-generations 8 \
    --max-completion-length 4096 --max-model-len 12288 \
    --save-steps 10 --max-steps 40 --adapter-only --report-to none
```

**Option B — 2×H200 GPUs (`--flavor h200x2`, `--vllm-server` on GPU 1 + `bf16` trainer on GPU 0, fastest rollouts):**
```bash
hf jobs uv run --flavor h200x2 --timeout 8h --secrets HF_TOKEN scripts/train_grpo.py \
    --dataset <org>/design-edits-v14-rl-gemma --model google/gemma-4-31B-it \
    --output <org>/design-edit-grpo-gemma-v14-1 --vllm-server \
    --reward checks --geometry --judge-subjective --judge-model openai/gpt-oss-120b \
    --uncovered-penalty 0.03 --mask-truncated --beta 0.01 \
    --lr 1e-5 --lr-scheduler cosine --max-grad-norm 0.5 --weight-decay 0.01 \
    --batch-size 2 --grad-accum 16 --num-generations 8 \
    --max-completion-length 4096 --max-model-len 12288 \
    --logging-steps 2 --save-steps 10 --max-steps 40 --adapter-only --report-to none
```

*(Notes: keep GPU 0 in `bf16` when `--vllm-server` is active so NCCL `update_weights` transfers matching `bf16` tensors to the vLLM server; **use `--batch-size 2 --grad-accum 16` even on 140GB H200** because Gemma 4's `262,144` vocab + gradient checkpointing on peak `10k`-token review rollouts can OOM in MLP backward at `batch_size=4`; `--report-to none` avoids Trackio private-Space sync errors; run `python scripts/materialize_ckpts.py <org>/design-edit-grpo-gemma-v14-1-ckpt` afterwards so `checkpoint-N` subfolders exist.)*

### Step 6: Gate Checkpoints on `heldout` + `dev`, Then Report Once on `test`
Always evaluate `eval_v3` and `eval_v2.2` with `--max-new-tokens 8192 --max-model-len 20480` (a `4,096`-token eval cap truncates ~1–2% of long multi-step reasoning traces). You can automate the entire checkpoint watch → detached `h200` inference → strict `dev`-only scoring sweep with zero agent/LLM overhead using [`scripts/run_v14_1_eval_sweep.py`](scripts/run_v14_1_eval_sweep.py):
```bash
python3 scripts/run_v14_1_eval_sweep.py \
    --train-job-id <hf_job_id> \
    --ckpt-repo <org>/design-edit-grpo-gemma-v14-1-ckpt \
    --final-repo <org>/design-edit-grpo-gemma-v14-1 \
    --checkpoints 10,20,30,40 --auto-recover
```
Or run each step manually:
1. **Clean baseline + checkpoint comparison on `heldout`** (`k=4` fresh samples at `T=1.0` for **both** base and each `checkpoint-N` — never compare a fresh sample against the `k=8` re-pick rate due to regression-to-the-mean!):
   ```bash
   python scripts/score_heldout.py --dataset <org>/design-edits-v14-rl-gemma \
       --traces base_held_k4.jsonl ck10_held_k4.jsonl ck20_held_k4.jsonl ck30_held_k4.jsonl
   ```
2. **Evaluate candidate checkpoints strictly on `eval_v3` `dev` (`--split dev`, 88 items) and `eval_v2.2` `dev` (`--revise-rounds 1`):**
   ```bash
   # With LLM judge + deterministic checks + 4px Chromium geometry (or add --checks-only for 100% offline exact checks):
   python scripts/grade_eval_v2.py --dataset data/evals/eval_v3.jsonl \
       --outputs gemma_review.json ck10_review.json ck20_review.json ck30_review.json \
       --names gemma_review ck10 ck20 ck30 \
       --judge deepseek-ai/DeepSeek-V4.1-Flash --split dev --paired-baseline gemma_review --geometry
   ```
   - **Go/no-go gates & `lr` trade-off (`v14.1` empirical reference):**
     - `heldout` solve rate ≥ `+4.0` pts over the clean `k=4` base sample (`v14.1`: `0.641 → 0.683` (`+4.2` pts) at `ck20` `lr=1e-5`, and `→ 0.720` (`+7.9` pts) at `ck30` `lr=4e-5`);
     - `think_words_median` stays within `±25%` of plain Gemma (`v14.1 ck20`: `372.5` single-pass, `557` with review vs `513` base);
     - Watch `keep_out` on `eval_v3 + review` `dev` if raising `lr` above `1e-5`: `lr=4e-5` (`kl ≈ 0.0038`) nearly doubled `heldout` gains (`+7.9` pts) but triggered Turn-2 sibling over-sweeping unless `--uncovered-penalty` is raised (`0.08–0.10`) or decoy-preservation review pairs are increased.
3. **Final report:** Grade **only the single winning checkpoint** once on untouched `eval_v3` `test` (`--split test --paired-baseline gemma_review --geometry`) and `eval_v2.2` `test` (200 items), reporting paired bootstrap 95% confidence intervals (`v14.1 ck20 + review` achieved **`0.886`** (`pass_geo = 0.864`) on `eval_v3` `test` — `+25.0` pts over `v13` `0.636`, `+7.9` pts over `Qwen 3.8 27B + review` `0.807`, `+1.1` pts over `plain Gemma + review` `0.875` — and **`0.955`** (`pass_geo = 0.945`) on `eval_v2.2` `test`). Merge and publish with `scripts/merge_adapter.py`.

---

## 4. What Was Missed Across Rounds v1–v14 (And Why)

Any agent modifying or extending this repo should treat the table below as a **post-mortem checklist of failure modes already encountered and solved**:

| # | What Failed / Was Missed | Root Cause ("Why") | How v14.1 Fixes It |
| :--- | :--- | :--- | :--- |
| **1** | **Design-system lint fixes in `PLAN_v14` had zero effect during RL** (`system_audit` dropped `0.867 → 0.667`) | `train_grpo.py` called `train.select_columns(keep_cols)` without `"design_system"`, so `kw.get("design_system")` in `checks_reward` was **always `None`**. Generic `lint(doc, None)` penalized valid design-system sizes (`13, 15, 28, 32`) and skipped spacing/radius scale checks. | `"design_system"` and `"criteria"` are retained in `keep_cols`, and `design_system` is passed into every `grade_checks` call across `tool.py`, `compile_checks.py`, `filter_traces.py`, and `build_v12.py`. |
| **2** | **Multi-part patches got chopped in half & unclosed thoughts were scored as patches in GRPO** | TRL decodes `completions` with `skip_special_tokens=True` (stripping Gemma 4's `<channel|>`). `text_of()` scanned backwards for op lines and stopped at the first blank line (`elif block: break`), discarding operations above blank lines/comments and grabbing scratchpad ops inside truncated thoughts. Meanwhile, Qwen opens `<think>` in the **prompt**, so unclosed Qwen thoughts had neither `<think>` nor `</think>` and bypassed `strip_fences`. | `schema.split_reasoning()` splits directly on `completion_ids` (`<channel|>` token ID `101` for Gemma 4, or `</think>`), returning `""` whenever a thought is unclosed and preserving blank lines/comments inside patches. `eval_model.py` also requires `finish_reason == "stop"` on Turn 1 when thinking is active. |
| **3** | **Models could hallucinate unrequested nodes into unrelated containers at zero cost** | `checks.keep_out()` filtered `after` children to `if c["id"] in b` (pre-existing IDs only), and `uncovered_changes()` skipped new IDs (`if n["id"] not in b: continue`). | `keep_out()` now flags `f"{nid} new child inserted"` on any container outside `allowed` (except parents explicitly targeted by a `new_node` check). |
| **4** | **`pattern_copy` and `duplicate` edits lost reward for copying existing off-system components** | `CONVENTIONS.md` Rule 6 requires matching an existing component's values even if off-system, whereas `lint()` keyed violations by `node['id']` (`radius:n95`), making every cloned node look like a brand-new violation in `set(lint(after)) - set(lint(before))`. | `rewards.new_lint_issues()` exempts newly inserted nodes whose size/radius/spacing/color-pair matches a value already present in `before`. |
| **5** | **Unsolved (`0/8`) RL prompts reinforced hasty wrong patches** | `valid_reward` had weight `0.1` alongside `checks_reward` (`1.0`). On `0/8` prompts where 6 rollouts produced valid wrong patches (`+0.1`) and 2 hit token cap (`-0.5`), group-std normalization gave `+0.58σ` positive advantage to the 6 wrong patches. | `valid_reward` weight is set to `0.0` (logged for observability only), checks `dsl_violations`, and `build_v14_rl.py` excludes `0/k` prompts. |
| **6** | **Pivot from Gemma 4 31B to Qwen 3.8 27B was caused by selection bias** | Qwen (`0.823`) was compared against Gemma (`0.642`) on `design-edits-v14-rl` `heldout` — a subset explicitly selected because **Gemma failed at least once** (dropping all 902 items Gemma solved 8/8!). On unbiased `eval_v3 + review`, **plain Gemma beats Qwen (`0.874` vs `0.846`, test `0.851` vs `0.770`)** at 40% of the token cost. | Switched back to `google/gemma-4-31B-it`. Cross-model comparisons are restricted to unbiased `eval_v3`, and `heldout` is compared only against a fresh `k=4` sample of the *same* base model. |
| **7** | **Single-turn RL regressed two-turn `--revise-rounds 1` inference (`-7.0` pts on dev)** | All RL updates were on Turn-1 (`prompt → patch`), shifting LoRA weights away from Turn-2 critique/repair behavior (`I applied your patch...`). | `build_v14_rl.py` constructs static Turn-2 `review_repair` + `review_confirm` prompts from Turn-1 samples so `GRPOTrainer` trains Turn-1 and Turn-2 jointly. |
| **8** | **v14 Phase 2 SFT regressed (`0.874 → 0.834`) and compressed thinking (`350 → 276` words)** | `build_v14_train.py` fed 87.4% easy concrete v2 items (~60-word thoughts, `0` `v2_goal`), `filter_traces.py --review` emitted 2× rows for Turn-1-solved easy items and >80% rubber-stamp `confirmed` review rows, and `_final()` substituted Turn-1 `s["text"]` when `review_text` was empty. | Fixed `_final()`, capped `--max-concrete-ratio 1.0`, capped `--max-confirm-ratio 0.25`, and prioritized direct GRPO from `-it` base when syntax validity is already high. |
| **9** | **RL memorized small prompt sets & degraded between step 150 and step 200** | `batch_size=8, grad_accum=4, num_generations=8` equaled **only 4 prompts/step** (~3 active groups) with `constant_with_warmup` LR, `max_grad_norm=1.0`, and `225` total prompts. | Raised default to `16` prompts/step (`grad_accum=16`), `cosine` LR schedule, `max_grad_norm=0.5`, `weight_decay=0.01`, and `400–800+` prompts. |
| **10** | **Automated training items slipped past check-vs-judge vetting** | `DeepSeek-V4.1-Flash` wrote the Flash batches **and** `DeepSeek-V4.1-Flash` served as the judge, sharing blind spots on the 413 auto-approved unflagged items. Meanwhile, dropping all `{"judge": ...}` items starved `goal` in RL. | Enforced cross-family judging (`openai/gpt-oss-120b`) and added `--include-judge-items` + `--judge-subjective` with caching in `train_grpo.py`. |
| **11** | **`LoraConfig(target_modules="all-linear")` attached dead adapters to vision towers & broke `26B-A4B` MoE** | Gemma 4 and Qwen 3.8 are multimodal VLMs (`Gemma4ClippableLinear` inside frozen `vision_tower`/`audio_tower`). And on `26B-A4B` MoE, 128 routed experts are fused 3D `nn.Parameter` tensors (`experts.*`) skipped by `all-linear` while the router gets trained and collapses. | `lora.build_peft_config()` follows Google's `gemma-trainer` skill: scopes to the 7 decoder linear projections, excludes `vision_tower`/`audio_tower`/`visual`, and adds `target_parameters` + `.*router.*` exclusion for `26B-A4B`. |
| **12** | **Shortest-trace SFT & tight RL token caps destroyed reasoning (`v11–v13`)** | Keeping the shortest passing trace (`v11–v13`) and running RL with 1,024-token caps punished thorough sweeps (`350 → 154` words), hurting `eval_v3` by `-10.3` pts while `eval_v2.2` hid the loss (`0.96`). | Default `--select median`, `4,096`-token completion cap, `12,288` model context, `--mask-truncated`, `beta=0.01`, and mandatory `eval_v3` `think_words_median` gates. |
