# design_edit: training a small design-editing model

> **Reproducing or extending from scratch?** Read **[`PIPELINE.md`](PIPELINE.md)** (complete end-to-end architecture, stage-by-stage walkthrough, CLI runbook, Gemma 4 / Unsloth QLoRA + two-turn review GRPO setup, and post-mortem of what was missed across v1–v14), **[`NEXT_STEPS.md`](NEXT_STEPS.md)** (prioritized `v15` roadmap), **[`RECIPE.md`](RECIPE.md)** (short general method), and **[`AGENTS.md`](AGENTS.md)** (guardrails).

A small, open version of the recipe in Figma's
["How we're training a Figma-fluent editing model"](https://www.figma.com/blog/training-a-figma-fluent-editing-model/).
It generates synthetic and LLM-authored `(design_system, design, request) → minimal edit patch` tasks, gates them with deterministic structural + Chromium geometry checks, and trains open reasoning models (`google/gemma-4-31B-it` and local-runnable `19.5 GB` NVFP4+MXFP8 `caveman-so/caveling-2-mini`) with two-turn multimodal self-review GRPO:

```
Current v15–v16 pipeline (see PIPELINE.md & NEXT_STEPS.md — 0 external LLM judge calls):
  1. DSL + seeded design_system (schema.py, design_system.py) + hard benchmark gate FIRST (eval_v3/tool.py)
  2. Disjoint prompt pool: procedural + v2.2-checked realistic + hard v3-style items w/ 0 "judge" markers (checks.py)
  3. On-policy thinking rollouts ──► build_v14_rl.py (first + review_repair / confirm / revert + BEFORE|AFTER #id diff)
  4. Two-turn multimodal GRPO (train_grpo.py + lora.py: deterministic checks + DS lint + 4px Chromium geometry + keep-out penalties)
  5. Gated selection on k=4 heldout & dev ──► single-shot test w/ --revise-rounds 1 --review-geometry (+ resolve_revision):
     • v15 Gemma 4 31B (62 GB BF16, --review-image-structural): eval_v3 test pass_geo 0.875 / full 0.903 (0/176 layout bugs); eval_v2.2 test 0.940
     • v16 Caveling-2-Mini (19.5 GB native NVFP4+MXFP8, mszarski/design-edit-caveling-v16, --review-image):
       eval_v2.2 test det_pass 0.965 / pass_geo 0.955 (all-time best, 18.2 GiB VRAM); eval_v3 full pass_geo 0.807 (0/176 layout bugs, v3_multi_step 1.000 test)

Original v1 prototype (chronological log below):
generator.py ──► designs ──► edits.py ──► (before, request, after) ──► schema.diff ──► reference patch
                                                     │
                       SFT (train_sft.py) ◄──────────┤
                       GRPO (train_grpo.py) ◄── rewards.score(apply(patch)) vs. after
```

## Pieces

| File | What it does |
|---|---|
| `design_edit/schema.py` | Design tree, a one-node-per-line **design DSL**, the **patch language** (`set` / `unset` / `delete` / `move` / `insert`), `apply_patch`, and `diff(a, b)`, which builds the canonical patch from `a` to `b`. |
| `design_edit/generator.py` | Procedural UI designs (cards, forms, navbars, pricing tables, settings lists) built on spacing, type and color scales. Nodes get semantic names that requests can refer to. |
| `design_edit/edits.py` | 18 edit types. **Forward** edits (recolor, retext, resize, spacing, radius, add, delete, reorder, layout, align, opacity) and **repairs** (break a clean design, ask for the fix: contrast, off-scale spacing or type, inconsistent buttons, missing label), plus multi-part `compose`. `NOVEL` holds 7 more edit types that are **eval-only**. Vague requests carry `relax` rules ("bigger" means any larger value; "yellow" means any yellow). |
| `design_edit/rewards.py` | Scores a patch by its **effect**, not its text. Measures: valid, F1 over change facts, exact match, and new design-lint violations. Folds them into one scalar for RL. |
| `design_edit/evaluate.py` | Evaluation that works with any model, with a per-edit-type report. |
| `design_edit/render.py` | Renders a design to HTML or PNG (Playwright), for viewing data or for a VLM judge. |
| `scripts/build_dataset.py` | Builds train and test sets (test uses disjoint design seeds) and can push them to the Hub. |
| `scripts/paraphrase.py` | Rewrites requests in varied human voices via the HF router. Keeps quoted text, numbers and hex values verbatim, and checks equivalence with an LLM judge. |
| `scripts/eval_model.py` | Scores a Hub model on any splits (PEP 723, runs on HF Jobs). |
| `scripts/eval_baseline.py` | Zero-shot baseline for any OpenAI-compatible endpoint (default: HF Inference router). |
| `scripts/train_sft.py` | Stage 1: LoRA SFT with loss on the patch only. Merges the adapter, pushes the model, evaluates. A PEP 723 script, runnable on HF Jobs. |
| `scripts/train_grpo.py` | Stage 2: GRPO from the SFT checkpoint, rewarded by `rewards.score`. |

Example input to the model:

```
Design:
frame#n1 "Page" layout=col w=1280 gap=32 pad=40 align=center fill=#F9FAFB
  frame#n10 "Card" layout=col w=360 gap=16 pad=24 fill=#FFFFFF stroke=#E5E7EB radius=10
    text#n11 "Title" text="Order confirmed" size=24 weight=600 color=#111827
    ...
Request: Insert a muted line of text below the Title: "Here's what happened while you were away.", and make the Settings 40% transparent
```

Expected output (a patch, not a rewritten document):

```
insert n10 1 text#n18 "Subtitle" text="Here's what happened while you were away." size=14 weight=400 color=#6B7280
set n2 opacity=0.6
```

## Running it

```bash
pip install datasets huggingface_hub   # data + baselines only; training runs on HF Jobs
pytest design_edit/tests -q

# 1. data (about 15 s for 20k examples)
python scripts/build_dataset.py --n-train 20000 --n-test 500 --out data/ --push <user>/design-edits

# 2. zero-shot baselines through the HF router
python scripts/eval_baseline.py --model meta-llama/Llama-3.3-70B-Instruct --data data/test.jsonl --n 150

# 3. SFT on HF Jobs (the script fetches design_edit/ from the dataset repo's code/ folder;
#    upload it with: hf upload <user>/design-edits . code --repo-type dataset --include "design_edit/*.py" "scripts/*.py")
hf jobs uv run --flavor a100-large --timeout 3h --secrets HF_TOKEN scripts/train_sft.py \
    --dataset <user>/design-edits --output <user>/design-edit-sft

# 4. GRPO from the SFT model
hf jobs uv run --flavor a100-large --timeout 4h --secrets HF_TOKEN scripts/train_grpo.py \
    --dataset <user>/design-edits --model <user>/design-edit-sft --output <user>/design-edit-grpo
```

## Results

Exact-match rate. The SFT model is Qwen3-4B-Instruct + LoRA, 1 epoch on 10k examples (about 51 min on one
RTX PRO 6000, about $3): [`mszarski/design-edit-sft`](https://huggingface.co/mszarski/design-edit-sft) (private),
with per-example outputs in its `eval_*.json` files. The baselines are zero-shot through the HF router, on the
first 150 rows of each split.

| split | what it tests | Llama-3.3-70B | Qwen3.8-27B (thinking) | **4B SFT** |
|---|---|---|---|---|
| `test` (500) | unseen designs, training templates | 0.707 | 0.860 | **0.990** |
| `test_paraphrased` (490) | same edits, requests rewritten by an LLM in human voices | 0.633 | 0.787 | **0.924** |
| `test_novel` (300) | 7 edit types never seen in training | 0.673 | **0.933** | 0.577 |
| `test_novel_paraphrased` (290) | both | 0.620 | **0.793** | 0.614 |

Patch validity is 1.00 for the SFT model on every split: it always produces a patch that parses and applies.

**Reworded requests: fine.** SFT loses 7 points (99 → 92) from rewording, the same drop as the large models,
and still beats them by 13+ points. The model learned to resolve messy references ("the text that says
'Join thousands…'", "the top bar thing"), not just the template wording.

**New edit types: the gap is data coverage.** Training targets contain only `set` / `insert` / `move` / `delete`,
and never edit `justify`, `weight`, `stroke` or `w`. Per novel edit type:

| edit | SFT exact | failure |
|---|---|---|
| `add_border` | 1.00 | (`stroke` unseen but named clearly: generalizes) |
| `set_width` | 1.00 | (`w` unseen: generalizes) |
| `set_weight` | 0.64 | uses 600 for "bold" (reference: 700); debatable |
| `darken_text` | 0.47 | no-op color, or `fill` instead of `color` on text |
| `promote_button` | 0.00 | sets the fill but never emits `unset stroke`; `unset` never appears in training |
| `spread_out` | 0.00 | "spread out" becomes a larger `gap`; `justify` edits never appear in training |
| `duplicate_setting` | 0.00 | copied subtree is right, but it is inserted under the wrong parent or at the wrong index |

The model generalizes to new *properties* when the request names them, but not to an unseen *operation*
(`unset`), an unseen mapping from intent to property ("spread out" means `justify`), or new insertion arithmetic.

**Label noise.** A hand-check of 30 random rewrites found about 1–2 that change the meaning, mostly
`spread_out` ("push apart" reworded as "increase the gap"). This is despite the value-preservation check and the
step-by-step equivalence judge in `scripts/paraphrase.py`.

## v2: covering the missing operations

v2 adds 6 training edits that use exactly the operations v1 never trained on, through *different* requests than
the held-out novel edits: `remove_border` and `reset_opacity` (`unset`), `justify_items` (`justify=start/center/end`),
`set_weight_value` (400 or 500), `lighten_text`, and `add_field` (a 4-node subtree insert). 2,452 of the 12k
training rows are LLM-reworded. Same recipe (1 epoch, LoRA r=32, about 61 min, about $3):
[`mszarski/design-edit-sft-v2`](https://huggingface.co/mszarski/design-edit-sft-v2), data in
[`mszarski/design-edits-v2`](https://huggingface.co/datasets/mszarski/design-edits-v2).

| split | v1 SFT | **v2 SFT** |
|---|---|---|
| `test` | 0.990 | **0.998** |
| `test_paraphrased` | 0.924 | **0.945** |
| `test_coverage` (the 6 new edits) | – | **1.000** |
| `test_novel` | **0.577** | 0.553 |
| `test_novel_paraphrased` | **0.614** | 0.579 |

**Knowing an operation did not transfer to new requests that need it.** The model learned every new edit
perfectly (1.000), but the held-out ones didn't move:

| novel edit | v1 | v2 | what changed |
|---|---|---|---|
| `spread_out` | 0.00 | 0.00 | now reaches for `justify` in half the cases (v1: never), but picks `end`, the value from the new "push right" requests |
| `promote_button` | 0.00 | 0.00 | still never emits `unset`, though it does so perfectly for "remove the border" |
| `duplicate_setting` | 0.00 | 0.00 | content right, insert index still wrong |
| `darken_text` | 0.47 | 0.41 | **negative transfer**: "bump up the contrast" now often outputs `#6B7280`, the exact color `lighten_text` targets (a no-op) |

SFT learned *request template → patch template* mappings, including specific values, rather than composable
operations. This is the failure mode Figma cites for moving from imitation learning to RL. It makes the
held-out novel splits the right test for whether GRPO generalizes better than SFT. GRPO must train only on
training edit types, so the novel splits stay held out.

## Is RL viable? pass@8 before GRPO

`scripts/sample_model.py` draws 8 samples per request (vLLM, T=1.0) from v2 SFT. GRPO can only reinforce a
patch it actually samples, and only learns from groups whose rewards differ.

| held-out novel edit | pass@8 | GRPO can help? |
|---|---|---|
| `set_weight` | 0.80–0.93 | yes |
| `darken_text` | 0.67–0.70 | yes |
| `duplicate_setting` | 0.07 | barely |
| `spread_out` | 0.00–0.03 | no: `justify=between` is never sampled |
| `promote_button` | 0.00 | no: `unset stroke` is never sampled alongside the fill change |

For two of the three 0% edits, RL from this checkpoint *cannot* help: the correct patch is outside what the policy
samples, so the fix there is training data. On the training side, only 12.6% of the 1,500-prompt GRPO pool
(reworded and multi-part requests) has reward variance across 8 samples. The rest are solved every time and give
zero advantage, so GRPO trains only on the variance-bearing subset (`grpo_train`).

## GRPO from v2: did not generalize

GRPO (TRL 1.17, vLLM colocated, LoRA r=32, DAPO loss, no KL, 8 generations, T=1.0) from v2 SFT on the 974
training prompts with reward variance (`grpo_train`), 1.5 epochs, about 87 min on one RTX PRO 6000 (about $4):
[`mszarski/design-edit-grpo`](https://huggingface.co/mszarski/design-edit-grpo). Mean training reward on those
prompts went from 1.437 (first quarter of the run) to 1.530 (last quarter), out of a maximum of 1.6.

| split | v1 SFT | v2 SFT | **v2 + GRPO** |
|---|---|---|---|
| `test` | 0.990 | 0.998 | 0.994 |
| `test_paraphrased` | 0.924 | 0.945 | 0.941 |
| `test_coverage` | – | 1.000 | 1.000 |
| `test_novel` | 0.577 | 0.553 | 0.513 |
| `test_novel_paraphrased` | 0.614 | 0.579 | 0.562 |

| held-out novel edit | v2 | v2 + GRPO |
|---|---|---|
| `darken_text` | 0.41 | **0.20** |
| `set_weight` | 0.57 | 0.54 |
| `duplicate_setting` | 0.00 | 0.07 |
| `promote_button` / `spread_out` | 0.00 | 0.00 |

GRPO improved the prompts it trained on and was flat on in-distribution tests, but it **reduced** held-out
generalization. The clearest case is `darken_text`: 41 of 51 outputs are now `#6B7280`, the `lighten_text` value
(a no-op), against about 30 under v2. RL on the policy's own samples *sharpened* its most likely answer, and where
that answer was wrong for a new request, it got more wrong. Design-lint violations on the novel split dropped
(0.020 → 0.003), so the lint term of the reward did have an effect.

**What this says about the recipe.** At this scale, with a synthetic distribution the SFT model already solves,
GRPO polishes but does not add capabilities. pass@8 showed the missing behaviors (`unset` plus fill for "primary",
`justify=between` for "spread out") are never sampled, so no reward can reach them. Figma's claim that RL
generalizes better than imitation fits a setting with **diverse environments and expert-written criteria**,
where the policy explores across many tasks. Polishing a narrow set of templates is not that.

## v3: diversity instead of RL

v3 keeps the recipe (fresh LoRA SFT from Qwen3-4B, 1 epoch, about 61 min, about $3) and changes only the data:
target values are randomized (`lighten_text` now picks one of four grays, where it used to always be `#6B7280`),
and four broad edit families are added: `set_prop` and `unset_prop` (any property, value stated), `restyle_button`
(an explicit fill + label + border change), and `duplicate_node` (any subtree copied after itself). 28 training
edit types; 2,370 of 11,970 rows reworded. `justify=between` and goal-level "primary style" stay held out.
[`mszarski/design-edit-sft-v3`](https://huggingface.co/mszarski/design-edit-sft-v3),
data [`mszarski/design-edits-v3`](https://huggingface.co/datasets/mszarski/design-edits-v3).

| split | v1 SFT | v2 SFT | v2 + GRPO | **v3 SFT** |
|---|---|---|---|---|
| `test` | 0.990 | 0.998 | 0.994 | 0.996 |
| `test_paraphrased` | 0.924 | 0.945 | 0.941 | 0.943 |
| `test_novel` | 0.577 | 0.553 | 0.513 | **0.657** |
| `test_novel_paraphrased` | 0.614 | 0.579 | 0.562 | **0.652** |
| `test_coverage` / `test_coverage_v3` | – | 1.000 / – | 1.000 / – | 1.000 / 1.000 |

| held-out novel edit | v2 | GRPO | **v3** | v3 pass@8 |
|---|---|---|---|---|
| `darken_text` | 0.41 | 0.20 | **0.80** (0.91 reworded) | 0.92 |
| `duplicate_setting` | 0.00 | 0.07 | **0.64** | 0.79 |
| `set_weight` ("bold") | 0.57 | 0.54 | 0.61 | 0.87 |
| `promote_button` | 0.00 | 0.00 | 0.00 | 0.00 |
| `spread_out` | 0.00 | 0.00 | 0.00 | 0.00 |

**Diversity did what RL could not.** Removing the fixed `#6B7280` lifted `darken_text` from 0.41 to 0.80.
Generic `duplicate_node` (copy any subtree after itself) transferred to the held-out "duplicate this settings row,
rename it, switch it off": 0.00 → 0.64. It is the first held-out edit that went from impossible to mostly right.

**What still fails is turning a goal into concrete changes.** For "promote X to primary style", v3 changes only the fill,
usually to the wrong color (the brand color appears in 5 of 26 outputs). It never removes the border or whitens the
label, even though it does exactly that for `restyle_button` when each step is stated (1.000). "Spread out" still
becomes `gap` or `justify=start`. pass@8 is 0 for both, so this checkpoint still can't be RL-trained into them.
These two need goal-level training requests ("make it match the other primary buttons", "space them evenly"),
probably with designer-written criteria, which is where Figma puts its RL investment.

## v4: goal-level training requests

v4 adds four goal-level training edits, where the request names a goal or a reference element and the model
works out the concrete changes: `match_button` ("make A match B"), `demote_button` ("make X a secondary button",
the reverse of the held-out promote), `match_text_style`, `match_spacing`. A new held-out set `test_goal` (240 rows,
never in training) has `disable_button`, `highlight_plan` ("highlight the Free plan the way Pro is
highlighted") and `toggle_on` ("turn on Dark mode", where the on-color must be read off another toggle).
Same recipe, about 64 min, about $3: [`mszarski/design-edit-sft-v4`](https://huggingface.co/mszarski/design-edit-sft-v4).

**Scoring fix: alternative answers.** Qwen3.8-27B first scored 0.50 on `test_goal`, mostly from answers that
were valid but different from the reference (disabled = grey fill + grey label instead of lower opacity;
highlighting also restyles the plan's button). Examples now carry `alts`, other correct answers, and `score()` takes
the best match. `scripts/rescore.py` re-scores saved outputs offline. With this fix Qwen3.8-27B scores 0.94.

| split | v3 | **v4** | Qwen3.8-27B zero-shot |
|---|---|---|---|
| `test` | 0.996 | 0.992 | 0.860 |
| `test_paraphrased` | 0.943 | 0.943 | 0.787 |
| `test_novel` | 0.657 | **0.763** | 0.933 |
| `test_novel_paraphrased` | 0.652 | **0.759** | 0.793 |
| `test_goal` | **0.650** | 0.438 | 0.938 |

| held-out edit | v3 | v4 | v4 pass@8 |
|---|---|---|---|
| `promote_button` | 0.00 | **0.73** (0.81 reworded) | 0.77 |
| `set_weight` ("bold") | 0.61 | **0.82** | 0.98 |
| `darken_text` | 0.80 | 0.86 | 1.00 |
| `duplicate_setting` | 0.64 | 0.50 | 0.93 |
| `spread_out` | 0.00 | 0.00 | 0.00 |
| `disable_button` (goal) | 0.60 | 0.35 | 0.47 |
| `highlight_plan` (goal) | 0.89 | 0.57 | 0.75 |
| `toggle_on` (goal) | 0.50 | 0.61 | 0.74 |

**Goal training transfers to the reverse goal but leaks into nearby ones.** Training "make X secondary" taught the
reverse: "promote X to primary" went from 0.00 to 0.73 (correct fill, `unset stroke`, white label). But the new
recipes now fire on goals they don't fit:
- "show X as inactive" gets the *secondary-button* recipe (white fill, grey border; 24 of 149);
- "highlight the plan like the featured one" copies the brand color into the card's **fill** (the `match_button`
  copy-the-fill habit) instead of its border, creating unreadable text (lint +1.2 per row);
- "turn on X" still uses near-black rather than reading the on-color off another toggle.

So the model learns each goal as a fixed recipe and applies whichever recipe is nearest, rather than reading
the conventions in the design. Qwen3.8-27B, reasoning zero-shot, still leads on `test_goal` (0.94) and `test_novel`
(0.93). The 4B model wins only on the trained edit types and reworded requests. v4's pass@8 on the goal set is 0.58 (0.47–0.75 per type),
so a GRPO run on goal-*style* training prompts now has signal, but these results suggest the bigger gain is many
more goal types, each seen a few times, so no single recipe dominates.

## v5: distilled goals, and grading goals with rubrics

**Distillation** (`scripts/distill_goals.py`). An LLM proposes free-form goal requests for generated designs (14
angles: hierarchy, readability, consistency, decluttering, ...). Requests resembling held-out goals are rejected by
keyword. Qwen3.8-27B (thinking) writes the patch, kept only if it applies, changes something, adds no lint, and
a judge rates it GOOD. 2,004 of 3,500 kept. A second filter dropped 27 whose *patches* mimic held-out goals
(bordered button made filled, button opacity). v5 = v4 train + 1,977 distilled goals, same SFT recipe
(about 71 min): [`mszarski/design-edit-sft-v5`](https://huggingface.co/mszarski/design-edit-sft-v5).

**Rubric grading** (`scripts/judge_goal.py`). Goal requests have many valid answers, and hand-listing them
(`alts`) kept under-counting. Each goal type now has a short designer-written rubric ("reads as unavailable;
label still visible; must not look like an ordinary secondary button; nothing else changes"). gpt-oss-120b, a
different family from the Qwen teacher, grades each applied change. Sanity check: 18/18 reference answers pass,
18/18 wrong answers fail. By hand, its verdicts on v5's disabled outputs are sensible: gray text on same-gray
fill 0/32, classic disabled styling 28/28, secondary-button recipe 0/18.

| model | `test` | `test_novel` | `test_goal` strict | **`test_goal` rubric** |
|---|---|---|---|---|
| Qwen3.8-27B zero-shot | 0.860 | 0.933 | 0.938 | **0.992** |
| v3 SFT (no goal training) | 0.996 | 0.657 | 0.650 | **0.829** |
| v4 SFT (+ 4 goal recipes) | 0.992 | 0.763 | 0.438 | 0.646 |
| v5 SFT (+ 2k distilled goals) | 0.994 | **0.817** | 0.287 | 0.546 |

| rubric pass on `test_goal` | v3 | v4 | v5 |
|---|---|---|---|
| `disable_button` | **0.89** | 0.69 | 0.43 |
| `highlight_plan` | **0.89** | 0.57 | 0.64 |
| `toggle_on` | 0.50 | 0.61 | **0.87** |

On `test_novel`, v5 is the best 4B model yet (0.817: darken 1.00, bold 0.98, duplicate row 0.79; promote fell from
0.73 to 0.50, as expected after removing promote-like distilled rows).

**On held-out goals, every round of goal training made the 4B model worse** (rubric: 0.83 → 0.65 → 0.55),
even though each round helped some neighbor. v5's distilled "de-emphasize X" goals (grey fill + grey text)
turned "make it look disabled" into gray-on-gray (32 of 149 outputs). Each goal pattern learned by SFT becomes a recipe
that fires on whatever request resembles it. A 27B reasoning model reads the design's conventions and passes
99%. The 4B SFT student imitates the teacher's *outputs* and doesn't pick up that reasoning.

This is the strongest evidence in this repo for Figma's position: imitation (SFT, even distilled from a strong
teacher) generalizes poorly for goal-level editing. The obvious next step, now that a trustworthy rubric grader
exists, is **RL with rubric rewards**: GRPO where the reward is `judge_goal`'s verdict on goal-style
training prompts, not reference matching. v5's pass@8 on `test_goal` is 0.60, so there's signal.

## RL with an LLM-judge reward (4B, from v3)

GRPO from v3 (no goal training) on 748 *unlabeled* goal prompts (proposer only, no teacher answers; plan-emphasis
prompts filtered as too close to `highlight_plan`). Reward: a **Qwen3-235B judge** (generic 3-line rubric,
one-word PASS/FAIL) on the applied change, minus 0.25 per new lint violation; −1 for invalid patches; KL β=0.02.
1.5 epochs, about 76 min ($3.70): [`mszarski/design-edit-grpo-rubric`](https://huggingface.co/mszarski/design-edit-grpo-rubric).
Mean training reward rose from about 0.3 to about 0.6. Evaluation uses a *different* judge (gpt-oss-120b) with per-goal designer rubrics.

| split | v3 | v3 + judge-reward GRPO |
|---|---|---|
| `test` | 0.996 | 0.982 |
| `test_paraphrased` | 0.943 | 0.920 |
| `test_novel` | 0.657 | **0.740** |
| `test_goal` (rubric, gpt-oss-120b) | **0.829** | 0.696 |

RL helped the held-out *edit types* (+8 points) but hurt held-out *goals*. The policy moved toward
conspicuous **fill** changes: "highlight the plan like the featured one" now changes the card fill 22 times (v3: 6),
breaking readability, and "make it look disabled" uses fill-only changes far more than opacity. The cheap
training judge with a generic rubric rewards visible change; the stricter evaluation rubric does not. **RL optimizes
whatever the reward actually rewards**, which is why Figma's post emphasizes shaping reward models and expert-written criteria.
A per-goal-type rubric, a stronger or visual judge, and geometry checks in the reward are the next things to fix.

## Matching Figma's recipe: validators, self-healing teacher, Qwen3.8-27B

After reading the post itself, three pieces were added to match it more closely:

1. **Validators** (`geometry.py`, `visual_judge.py`). Designs render in Chromium. Each edit is checked for new
   clipping, sibling overlap, text overflow and off-page content (0 issues across 300 clean designs; fixed sizes no
   longer shrink silently). A vision judge (Llama-4-Maverick, a different family from the Qwen teacher) grades
   before/after screenshots on *fulfilled / preserved / legible / contained*. It agrees with the expected verdict on
   36/40 calibration cases: 19/20 bad edits rejected, 17/20 good ones passed.
2. **Self-healing teacher** (`distill_heal.py`). Qwen3.8-27B (thinking) attempts each proposed edit. The validators
   and visual judge send their specific problems back, and the teacher revises (up to 3 attempts). 1,543 edits
   passed everything, about 30% of them via revision; 1,490 remain after dropping held-out-like patches.
3. **Qwen3.8-27B student**, Figma's reported base. It's a vision-language model with hybrid linear attention:
   loaded text-only, trained and served with `enable_thinking=False` (fast mode), LoRA r=32, 1 epoch on 7,490 rows
   (6,000 template rows correct by construction + 1,490 self-healed teacher edits; the hand-written goal recipes that
   leaked in v4 were left out). About 78 min on one H200 (about $8): [`mszarski/design-edit-sft27b`](https://huggingface.co/mszarski/design-edit-sft27b).

Thinking-off baseline: Qwen3.8-27B with `enable_thinking=False` keeps nearly all of its goal-level judgment
(rubric 0.983 vs 0.992 with thinking) at a fraction of the latency. That's the fair starting point.

| model (same rows) | `test` | `test_novel` | `test_goal` (rubric) |
|---|---|---|---|
| Qwen3.8-27B thinking, zero-shot | 0.860 | 0.933 | 0.992 |
| Qwen3.8-27B no-think, zero-shot | 0.820 | 0.853 | 0.983 |
| **Qwen3.8-27B no-think + SFT** | **0.973** | 0.840 | **0.983** |
| best 4B (v3 / v5) | 0.996 | 0.817 | 0.829 |

Full splits for the 27B SFT: `test` 0.976, `test_paraphrased` 0.933, `test_novel` 0.823, `test_novel_paraphrased`
0.776, coverage 0.985 / 0.995.

**Scale preserved generalization under SFT.** The 27B learned the format and the precise template edits
(0.82 → 0.97) **without** losing its goal-level judgment (0.983, unchanged). Every 4B lost it under the same kind of
training (0.83 → 0.55). Held-out *edit types* didn't improve (0.85 → 0.84; `spread_out` still 0). That gap is what
the next RL stage targets.

### RL on the 27B with validator + visual-judge rewards

GRPO from the 27B SFT checkpoint on 240 prompts (`rl_mix`: half unlabeled goal prompts, half reworded or multi-part
template prompts). Reward: reference score where a reference exists; otherwise −1 invalid / 0 empty / the visual
judge's four dimensions gated on *fulfilled*, minus 0.25 per new lint or rendered-geometry issue. vLLM runs as a
server on a second H200 (the 27B doesn't fit training + sampling on one GPU); Chromium renders inside the job.
lr 5e-6, 60 steps, about 44 min of training: [`mszarski/design-edit-grpo27b`](https://huggingface.co/mszarski/design-edit-grpo27b).
Mean reward rose from about 0.9 to about 1.1; 1,003 patches judged.

| split | 27B + SFT | 27B + SFT + GRPO |
|---|---|---|
| `test` | 0.976 | 0.976 |
| `test_paraphrased` | 0.933 | 0.933 |
| `test_novel` | 0.823 | 0.830 |
| `test_novel_paraphrased` | 0.776 | 0.779 |
| `test_goal` (rubric) | 0.983 | 0.983 |

Unlike the 4B run with a weak text judge, this reward did no harm. It also barely helped: `duplicate_setting`
0.93 → 1.00, but `spread_out` stays at 0 and `promote_button` at about 0.5. The run was deliberately conservative
(low lr, 60 steps, 240 prompts) and the policy was already strong on its training prompts. Moving the held-out
gaps likely needs a larger and more varied RL environment (Figma's stated focus) and more steps.

**Engineering notes from this stage**
- *A reward-function resource leak hung the first 27B GRPO run at step 3 for about 2 h.* A new thread pool per
  reward call started a fresh Chromium per thread per step until memory ran out. Fixed with one persistent pool
  and a per-item timeout. Smoke tests should run past a few steps.
- Multimodal checkpoints (Qwen3.8) need the processor configs copied next to merged weights, or vLLM won't load them.
- In-script HF-generate eval on a 27B with the PyTorch linear-attention fallback is very slow. Use `--n-eval 0`
  and `eval_model.py --vllm`.

### Scaling up the 27B RL run: over-editing

The same reward at larger scale: 2,155 prompts (1,555 goal prompts incl. 807 new ones + 600 reworded/multi-part
template prompts), lr 1e-5, 420 steps, about 4.9 h of training on 2× H200 (about $52), 9,441 patches judged:
[`mszarski/design-edit-grpo27b-big`](https://huggingface.co/mszarski/design-edit-grpo27b-big).

| split | 27B SFT | + GRPO small (60 steps) | + GRPO big (420 steps) |
|---|---|---|---|
| `test` | 0.976 | 0.976 | 0.970 |
| `test_paraphrased` | 0.933 | 0.933 | 0.908 |
| `test_novel` | 0.823 | **0.830** | 0.673 |
| `test_novel_paraphrased` | 0.776 | **0.779** | 0.662 |
| `test_goal` strict / F1 | 0.629 / 0.699 | 0.654 / 0.732 | 0.375 / 0.793 |
| `test_goal` rubric | **0.983** | **0.983** | 0.971 |

More RL made the model **over-edit**: it adds unrequested emphasis to the element it was asked to change. "Bump up
the contrast on the Company link" became `weight=700 color=#111827` (darker *and* bold; the small run gave
`color=#374151`), and "show the button as inactive" also changes the label's weight. F1 rising while exact match falls
is the signature: the requested change is still there, plus extras. `promote_button` improved (0.50 → 0.65), and
`spread_out` is still 0 (never sampled).

Cause: the visual judge rewards edits that look *clearly done*, and its "preserved" check only looks for changes to
*other* elements, so extra changes to the same element cost nothing. 420 steps found and exploited that gap. Fixes for
a next run: a "minimal" rubric dimension (changes only what the request needs), an edit-size or extra-fact penalty,
a KL anchor to the SFT model (β > 0), and more reference-scored prompts, which do penalize extras.

## Where this ends up

| | `test` | `test_paraphrased` | `test_novel` | `test_goal` (rubric) |
|---|---|---|---|---|
| Llama-3.3-70B zero-shot | 0.707 | 0.633 | 0.673 | – |
| Qwen3.8-27B thinking zero-shot | 0.860 | 0.787 | **0.933** | **0.992** |
| Qwen3.8-27B no-think zero-shot | 0.820 | – | 0.853 | 0.983 |
| best 4B SFT (v3) | **0.996** | 0.943 | 0.657 | 0.829 |
| **Qwen3.8-27B no-think + SFT + GRPO (small)** | 0.976 | 0.933 | 0.830 | 0.983 |
| Qwen3.8-27B no-think + SFT + GRPO (big) | 0.970 | 0.908 | 0.673 | 0.971 |

(Zero-shot `test`/`test_novel` rows: first 150 per split; fine-tuned rows: full splits.)

The fine-tuned 27B in fast no-think mode is the best all-round model. It's nearly as precise on known edit types
as the best 4B, keeps the base model's goal-level judgment, and generalizes to new edit types far better than any
4B. The open gaps: new *edit types* that need a convention the model never saw (`spread_out` → `justify=between`),
where only the thinking base model succeeds, and a bigger RL stage to close them.

## Qwen 27B RL with the complete fixed reward: the first clear RL win

The reward now includes everything learned so far: the visual judge with *minimal* and placement checks, the edit-size
penalty, **structural placement checks** (`rewards.placement_violations`: "below X" / "above X" / "underneath it"
verified on the patched tree; it flags 10/10 of the Muse RL's misplaced duplicates and 1/1530 reference answers), and
reference matching on template prompts. GRPO from the 27B SFT checkpoint, KL β=0.02, 50/50 goal/reference prompts
(`rl_fixed`), lr 1e-5, 200 steps, about 2.6 h on 2× H200 (about $28): [`mszarski/design-edit-grpo27b-fixed`](https://huggingface.co/mszarski/design-edit-grpo27b-fixed).

| split | 27B SFT | GRPO small | GRPO big | **GRPO, full fixed reward** |
|---|---|---|---|---|
| `test` | **0.976** | **0.976** | 0.970 | 0.972 |
| `test_paraphrased` | **0.933** | **0.933** | 0.908 | 0.918 |
| `test_novel` | 0.823 | **0.830** | 0.673 | 0.800 |
| `test_goal` strict | 0.629 | 0.654 | 0.375 | **0.954** |
| `test_goal` rubric (current) | 0.950 | 0.925 | 0.512 | **0.996** |
| avg patch lines on goals | 1.43 | 1.51 | 1.71 | 1.51 |

- **Held-out goal edits: 0.950 → 0.996 rubric and 0.629 → 0.954 strict**, the best result in the repo, above
  Qwen3.8-27B with thinking (0.988), in fast no-think mode. "Make it look disabled" went 0.41 → 0.93 exact: the model
  now makes the minimal conventional edit instead of extra emphasis. Patch size didn't grow.
- **Placement held**: `duplicate_setting` stays 1.00 (the Muse run without the check fell to 0.21).
- **Remaining drift**: `promote_button` 0.46 → 0.15 exact (F1 0.80). RL learned to skip `unset stroke`, removing a
  1px light-gray border that is nearly invisible on a newly filled button, while still setting the fill and the white
  label. Again RL dropped the one change the reward couldn't see. `test_paraphrased` and `test_novel` dip 1.5–2.5 points.

**Takeaway:** RL works here once the reward covers what matters: deterministic structural checks for what screenshots
can't show (order, placement), a judge criterion for over-editing, and reference matching to anchor precision.
Each earlier failure pointed to the next missing piece.

### Same full reward on Muse-Glimmer-30B: RL doesn't transfer as well

Identical reward and settings (placement checks included), from the Muse-Glimmer SFT checkpoint, 200 steps, about 2.1 h
(about $21): [`mszarski/design-edit-grpo-glimmer-fixed`](https://huggingface.co/mszarski/design-edit-grpo-glimmer-fixed).

| split | Qwen SFT | **Qwen + RL (full)** | Muse SFT | Muse + RL (no placement) | Muse + RL (full) |
|---|---|---|---|---|---|
| `test` | 0.976 | 0.972 | **0.982** | 0.976 | 0.968 |
| `test_paraphrased` | **0.933** | 0.918 | **0.933** | 0.916 | 0.902 |
| `test_novel` | **0.823** | 0.800 | 0.773 | 0.767 | 0.703 |
| `test_goal` strict | 0.629 | **0.954** | 0.775 | 0.750 | 0.833 |
| `test_goal` rubric (current) | 0.950 | **0.996** | 0.921 | 0.908 | 0.842 |
| avg patch lines on goals | 1.43 | 1.51 | 1.14 | 1.46 | 1.18 |

- **The same reward that took Qwen to 0.996 lowered Muse-Glimmer's goal rubric (0.921 → 0.842)**, even though its
  strict goal score rose (0.775 → 0.833) and patches stayed small.
- **Placement drift persists on Muse**: `duplicate_setting` 0.43. RL still learned to insert the copy *above*
  ("insert … 4" instead of 5). The placement check flags every such output, but it can only penalize prompts seen in
  training; "duplicate this row underneath it" is a held-out request type, and Muse generalized the drift where Qwen didn't.
- `add_border` 0.73 → 0.41: both SFT and RL add an unrequested corner radius, and RL does it more often.

**Conclusion: Qwen3.8-27B + SFT + RL (full reward) is the best model; Muse-Glimmer SFT is the best non-Chinese one.**
Muse-Glimmer is as good a *starting point* as Qwen after SFT, but it responds worse to RL with this reward. Its
intermediate checkpoints (`mszarski/design-edit-grpo-glimmer-fixed-ckpt`, every 50 steps) may hold a better trade-off.

## Gemma-4-31B (Google, Apache-2.0): best SFT model on unseen edit types

Same 7,490-row SFT recipe, `--no-think`. Gemma's template strips thought blocks from history, so with thinking off
the inference prompt ends in an empty thought channel that the training text lacks. TRL trains on the common prefix
with a warning; the eval showed no formatting issues (bare patches). About 1.7 h on one H200 (about $8.50):
[`mszarski/design-edit-sft-gemma`](https://huggingface.co/mszarski/design-edit-sft-gemma).

| split | Qwen3.8-27B SFT | Muse-Glimmer-30B SFT | **Gemma-4-31B SFT** |
|---|---|---|---|
| `test` | 0.976 | 0.982 | **0.988** |
| `test_paraphrased` | 0.933 | 0.933 | 0.933 |
| `test_novel` | 0.823 | 0.773 | **0.890** |
| `test_novel_paraphrased` | 0.776 | 0.728 | **0.835** |
| `test_goal` strict | 0.629 | **0.775** | 0.733 |
| `test_goal` rubric (current) | **0.950** | 0.921 | 0.933 |

- **`spread_out` 0.00 → 0.63**, the first model to solve it. "Spread the items out" needs `justify=between`, which never
  appears in training; every Qwen, Muse and 4B model scored 0 there, before and after RL. `promote_button` 0.62
  (best SFT), `duplicate_setting` 1.00.
- **Largest SFT gain of any base:** zero-shot Gemma was the weakest of the three on unseen edit types (0.63); after the
  same SFT it's the best (0.89). Zero-shot ranking didn't predict post-SFT ranking.

### Same full reward on Gemma-4-31B, and the three-way comparison

Identical RL reward and settings from the Gemma SFT checkpoint, 200 steps, about 2.9 h on 2× H200:
[`mszarski/design-edit-grpo-gemma-fixed`](https://huggingface.co/mszarski/design-edit-grpo-gemma-fixed).

| split | Qwen SFT | **Qwen + RL** | Muse SFT | Muse + RL | **Gemma SFT** | Gemma + RL |
|---|---|---|---|---|---|---|
| `test` | 0.976 | 0.972 | 0.982 | 0.968 | **0.988** | 0.980 |
| `test_paraphrased` | **0.933** | 0.918 | **0.933** | 0.902 | **0.933** | 0.924 |
| `test_novel` | 0.823 | 0.800 | 0.773 | 0.703 | **0.890** | 0.853 |
| `test_novel_paraphrased` | 0.776 | 0.765 | 0.728 | 0.669 | **0.835** | 0.807 |
| `test_goal` strict | 0.629 | **0.954** | 0.775 | 0.833 | 0.733 | 0.779 |
| `test_goal` rubric (current) | 0.950 | **0.996** | 0.921 | 0.842 | 0.933 | 0.929 |
| `spread_out` (novel) | 0.00 | 0.00 | 0.00 | 0.00 | 0.63 | **0.66** |

- **RL with the same reward helped only Qwen on goal edits.** Gemma's rubric is flat (0.933 → 0.929) and
  Muse-Glimmer's drops. All three lose a bit on unseen edit types, and all three learn to skip `unset stroke` on
  `promote_button` (the near-invisible border), so that drift is a reward blind spot, not a model quirk.
- **Gemma keeps its `spread_out` win through RL** (0.63 → 0.66), the only base that ever solved it.

**Which model to use**

| need | model |
|---|---|
| goal-level edits ("make it look disabled", "highlight like the featured plan") | **Qwen3.8-27B SFT + RL** (`design-edit-grpo27b-fixed`): rubric 0.996, strict 0.954 |
| unseen edit types / generalization, and the best non-Chinese model | **Gemma-4-31B SFT** (`design-edit-sft-gemma`): novel 0.890, `test` 0.988, goals 0.933 |
| non-Chinese with RL | Gemma-4-31B SFT + RL: about the same as Gemma SFT, slightly better strict goals |

## Measurement pass: bigger held-out sets, checkpoints, and a reward audit

**Bigger balanced held-out sets** (`test_novel_big`: 7 unseen edit types × 150; `test_goal_big`: 3 goal types × 150),
with bootstrap 95% CIs (`scripts/compare.py`). Exact match:

| model | `test_novel_big` | `test_goal_big` |
|---|---|---|
| Qwen3.8-27B zero-shot, no-think (hosted) | **0.888** [0.867, 0.907] | 0.962 [0.944, 0.978] |
| Qwen SFT | 0.765 [0.738, 0.791] | 0.829 [0.793, 0.862] |
| Qwen SFT + RL, step 150 | 0.810 [0.785, 0.833] | 0.938 |
| Qwen SFT + RL, step 200 (final) | 0.732 [0.706, 0.760] | **0.969** [0.953, 0.984] |
| Gemma SFT | 0.837 [0.813, 0.859] | 0.829 [0.796, 0.862] |
| Gemma SFT + RL, step 150 | **0.863** [0.841, 0.883] | 0.900 |
| Gemma SFT + RL, step 200 (final) | 0.752 [0.726, 0.778] | 0.889 [0.858, 0.918] |
| Muse-Glimmer SFT | 0.704 [0.675, 0.730] | 0.853 |

What the larger sets changed:
- **The zero-shot base beats every fine-tune on unseen edit types**, mostly through `promote_button` (base 1.00;
  fine-tunes 0.10–0.77). SFT on narrow data erodes abilities the base already has. The 26-row sample hid this.
- **The hosted baseline is not stable.** The same 240 old goal rows scored 0.650 strict a week earlier and 0.950 now
  (same model id on the router), so zero-shot numbers from different days are not comparable. Fine-tuned models are
  our own checkpoints and are stable.
- **`spread_out` is a flawed test type**: in 115/150 rows the reference edit renders pixel-identical to the original
  (`justify=between` on a container that hugs its content). Ignore it when ranking models.

**Checkpoints** (`eval_model.py --adapter` merges a saved LoRA checkpoint, then evals):

| RL step | Qwen `test` | Qwen novel-big | Qwen goal-big | Gemma `test` | Gemma novel-big | Gemma goal-big |
|---|---|---|---|---|---|---|
| 0 (SFT) | 0.976 | 0.765 | 0.829 | 0.988 | 0.837 | 0.829 |
| 50 | 0.980 | 0.769 | 0.842 | 0.986 | 0.847 | 0.831 |
| 100 | 0.984 | 0.771 | 0.882 | 0.988 | 0.840 | 0.873 |
| **150** | 0.978 | **0.809** | 0.938 | 0.978 | **0.863** | **0.900** |
| 200 | 0.972 | 0.732 | **0.969** | 0.980 | 0.752 | 0.889 |

Up to step 150 RL improves **both** goals and unseen edit types on both models (all differences significant). The
loss on unseen types happens entirely in the last 50 steps: `promote_button` on Qwen is 0.45 (SFT) → 0.77 (step 150)
→ 0.21 (step 200). **Step 150 is the better checkpoint for both models**; stopping by held-out eval would have caught it.

**Reward audit** (`scripts/audit_reward.py`): score saved outputs with the RL goal reward while hiding the reference,
then compare with the truth. 345 outputs from five models on `test_novel_big`:

| reward | wrong outputs given full reward | right outputs denied full reward |
|---|---|---|
| v1 (used in all RL runs so far) | **56%** | 36% |
| v2: + full change list + 2× close-ups for the judge | 69% | **16%** |
| v2 + teacher references (Qwen thinking, Muse-Spark-Open) | **15%** | 24% |

- v1 gave full reward to **100% of wrong `promote_button` outputs** (the skipped border removal), and rejected 57–73% of
  *correct* `darken_text` / `set_weight` edits: the screenshot judge reports "nothing changed" for subtle changes.
  So v1 paid for conspicuous edits and for omitting invisible ones, which is exactly what RL drifted to.
- Close-ups + change list fix the false rejections but make the judge more lenient; **teacher references** are what
  remove false accepts (`promote_button` 100% → 0%, `add_border` 60% → 3%). Their cost: where teachers disagree with
  the reference, right answers lose reward (24%).

**Rubric judge on `test_goal_big`, each row graded twice** (`judge_goal.py --repeats 2`; the two passes agree on
98–99.8% of rows, so the judge's noise is about ±0.01):

| model | rubric pass | 95% CI |
|---|---|---|
| Qwen zero-shot, no-think (hosted, this week) | 0.997 | [0.991, 1.000] |
| Qwen SFT + RL (step 200) | 0.988 | [0.977, 0.997] |
| Gemma SFT + RL (step 200) | 0.977 | [0.962, 0.989] |
| Qwen SFT | 0.971 | [0.956, 0.984] |
| Gemma SFT | 0.963 | [0.947, 0.979] |

The rubric is near its ceiling: every model passes 96–100%, and only Qwen RL vs Qwen SFT (+0.017) is a significant
gap among the fine-tunes. Strict exact match separates models much better (0.83 → 0.97) and should be the primary
goal metric; the rubric is a sanity check that the strict misses are acceptable alternatives.

**What this means for the next RL run**
1. Use reward v2 with teacher references on goal prompts (`--reward-version 2`, a `refs` column).
2. Select the checkpoint by held-out eval (every 50 steps), not the last step.
3. Fix or drop `spread_out`; keep the big balanced sets and CIs as the standard eval.
4. SFT data is the bigger lever for unseen edit types than RL: the base model already does `promote_button`.

## Round 7: more teacher data, RL with reference answers, best checkpoint kept

Three changes that the measurement pass pointed to, tried on Gemma-4-31B.

**Data mix (`design-edits-v7`).** 5,782 rows: 2,500 template rows and 3,282 teacher edits from the self-healing pipeline
(57% teacher edits, up from 20%). The "spread out" held-out type was repaired so the edit is always visible
(`test_novel_v2`, 1,050 rows).

**Reward v2 with teacher references (`rl_v2`).** The goal reward shows the judge the change list and 2x close-ups, and
blends in agreement with teacher reference answers (365 of 400 goal prompts have at least one). In the audit this cut
false accepts from 56% to 15%.

**Checkpoints every 50 steps**, evaluated on the held-out sets; the best one is published, not the last.

Exact match, with the paired difference against the v7 SFT model where it is outside the 95% interval (`*`):

| Model | seen types (500) | paraphrased (490) | goal requests (450) | unseen types v2 (1,050) |
|---|---|---|---|---|
| Qwen3.8-27B, untuned, no-think | | | | 0.868 |
| Gemma SFT, old mix (v6) | 0.988 | 0.933 | 0.829 | 0.802 |
| Gemma RL step 150, old mix | 0.978 | 0.924 | 0.900 | 0.822 |
| Gemma SFT, new mix (v7) | 0.958 | 0.900 | 0.967 | 0.700 |
| v7 RL step 50 | 0.958 | 0.902 | 0.964 | 0.700 |
| v7 RL step 100 | 0.962 | 0.900 | 0.962 | 0.721 * |
| **v7 RL step 150** | 0.956 | 0.898 | **0.969** | **0.752** * |
| v7 RL step 200 | 0.960 | 0.900 | 0.964 | 0.734 * |

What this shows:

- **The new mix trades unseen edit types for goal requests.** Goal exact match rose from 0.829 to 0.967, the best of any
  model here. Unseen types fell from 0.802 to 0.700, almost all of it `promote_button` (0.59 to 0.09): the teacher data
  taught the model to set fill and label colour without removing the outline. Seen and paraphrased types each lost 3 points.
- **RL with reward v2 recovers part of that and does not hurt anything else.** Step 150 lifts unseen types by 5 points
  (`promote_button` 0.09 to 0.47) with goal, seen and paraphrased scores unchanged within noise. With the v1 reward, the
  same step count on the old mix cost about 1 point on seen types.
- **Step 150 is the best checkpoint again**, and step 200 is slightly worse, as in the Qwen and Gemma runs before it.
- **No fine-tune beats untuned Qwen on unseen types** (0.868). The fine-tunes win on goal requests and on the patch format.

Known scoring strictness on `test_novel_v2`, not changed: `spread_out` stays near 0.30 for every model because most write
`justify=space-between` where the format uses `justify=between`; `duplicate_setting` fails a row when the inserted
frame is named "Show grid" instead of "Show grid row".

Published models (private): `design-edit-sft-gemma-v7`, `design-edit-grpo-gemma-v7-step150`, and the step-150 checkpoints
of the earlier runs, `design-edit-grpo27b-step150` and `design-edit-grpo-gemma-step150`.

**A publishing bug worth knowing about.** The first version of `scripts/merge_adapter.py` pushed the merged weights and
then re-uploaded the base model's cached snapshot, which overwrote them with the base weights. It was caught because two
"different" models gave identical outputs on all 1,050 rows. The script now copies only named processor files, checks
that the merge changed weights, and fails if the pushed weights hash the same as the base.

### Round 8: repairing the teacher's left-over outlines

171 teacher rows in the v7 mix fill an outlined button but leave its grey outline on
(`set n10 fill=#DC2626; set n11 color=#FFFFFF`). `scripts/repair_outline.py` removes the outline where the design's
other filled buttons have none, and regenerates the label with `diff` (`design-edits-v8`; 18 RL reference sets were
repaired too). Gemma SFT retrained on it, same settings:

| Model | seen types (500) | paraphrased (490) | goal requests (450) | unseen types v2 (1,050) | unseen, without `promote_button` (900) |
|---|---|---|---|---|---|
| Gemma SFT v7 | 0.958 | 0.900 | 0.967 | 0.700 | 0.801 |
| v7 RL step 150 | 0.956 | 0.898 | 0.969 | 0.752 | 0.798 |
| Gemma SFT v8 (repaired) | 0.936 | 0.869 | 0.918 | 0.833 | 0.820 |

- **`promote_button` went from 0.09 to 0.91, but it is no longer an unseen type.** The repaired rows are requests like
  "make the Choose Free button match the Choose Team button", which is the promote edit. The leak filter missed them in
  v7 as well; there they taught the wrong answer. Use the last column for unseen-type comparisons from v7 on.
- **The other three sets moved by 2 to 5 points with only 3% of rows changed.** The lost rows are unrelated to outlines
  (`disable_button` answers that also set a stroke, two-part requests with one part dropped). The likeliest
  explanation is run-to-run variance between SFT trainings, which has not been measured: every SFT number in this README
  is a single run. The bootstrap intervals cover test-set sampling only, not training variance.

### Seed-to-seed variance of SFT

The v8 recipe trained three times, identical except for `--seed` (data order and LoRA init; seed 0 is the setting all
earlier runs used). Exact match:

| Test set | seed 0 | seed 1 | seed 2 | mean | spread (max - min) | v7, one run |
|---|---|---|---|---|---|---|
| seen types (500) | 0.936 | 0.950 | 0.950 | 0.945 | 1.4 pts | 0.958 |
| paraphrased (490) | 0.869 | 0.904 | 0.890 | 0.888 | 3.5 pts | 0.900 |
| goal requests (450) | 0.918 | 0.884 | 0.944 | 0.916 | 6.0 pts | 0.967 |
| unseen types v2 (1,050) | 0.833 | 0.811 | 0.786 | 0.810 | 4.8 pts | 0.700 |
| unseen, without `promote_button` (900) | 0.820 | 0.781 | 0.764 | 0.789 | 5.6 pts | 0.801 |

- **Training variance is larger than test-set sampling.** Seeds of the same recipe differ by up to 6 points overall,
  and compare.py marks most of those differences as significant, because its bootstrap only resamples test rows.
  Per edit type the swings are bigger: `set_weight` scores 0.95, 0.87 and 0.70 across the three seeds, `add_border`
  0.76, 0.63 and 0.71.
- **So, between two single SFT runs, treat differences under about 5 points overall (and under about 25 points on one
  edit type) as noise.** Re-reading earlier claims with that rule:
  - v7 vs v8 on seen types and paraphrased requests: within seed spread, not a real difference.
  - v7 vs v8 on goal requests (0.967 vs 0.916 mean): v7 is above all three v8 seeds, so probably real, but v7 is
    a single run.
  - v7 vs v8 on unseen types without `promote_button` (0.801 vs 0.789): no difference.
  - v6 vs v7 on seen and paraphrased (-3 points each): within seed spread. The goal (+14) and `promote_button` changes
    are far outside it and stand.
  - RL checkpoint gains of 2 to 5 points (for example v7 step 150, +5 on unseen types) are measured on the same
    starting model, so data order is shared, but RL has its own run-to-run variance that has not been measured either.
- **Practical rule from here on:** compare recipes on the mean of at least 3 seeds, and report per-edit-type numbers
  only as averages across seeds.

Models (private): `design-edit-sft-gemma-v8`, `-v8-seed1`, `-v8-seed2`.

### Screening Inkling-2 (Thinking Machines, Apache-2.0), zero-shot

Inkling-2-Mini (26B total, 3.4B active, looped MoE) needs an unmerged transformers branch (`add-inkling2-mini`), so
it ran on one H200 with `eval_model.py --multimodal` and the branch pinned in the job header. Inkling-2-Small is
only reachable through the HF router. Neither can turn reasoning off: `reasoning_effort="none"` is rejected by the
router, and on Mini `"minimal"` still writes a short thinking block before the answer (`strip_fences` keeps only the
answer segment). Both models often name nodes `#n10` or `frame#n10`; the "lenient" columns rewrite those in the
target position to `n10` and re-score (`insert` node lines are left alone, where `text#n12` is valid DSL). Exact
match:

| Test set | Mini strict | Mini lenient | Small lenient | Qwen, no-think | Gemma SFT v8, 3-seed mean |
|---|---|---|---|---|---|
| seen types (500) | 0.832 | 0.846 | 0.826 | n/a | 0.945 |
| paraphrased (490) | 0.775 | 0.790 | 0.771 | n/a | 0.888 |
| goal requests (450) | 0.773 | 0.813 | 0.900 | 0.962 | 0.916 |
| unseen types v2 (1,050) | 0.712 | 0.729 | 0.781 | 0.868 | 0.810 |

- **Mini is below every comparison model on unseen types and goals**, and outside the paired-bootstrap CIs
  (unseen: Qwen +13.9 [+11.3, +16.6], Small +5.2, weakest Gemma seed +5.7).
- **Where it misses, it's mostly vocabulary and over-editing, not reasoning:**
  - `spread_out` 0.23: writes `justify=space-between` (CSS) instead of the DSL's `justify=between`. Qwen also scores only
    0.31 here.
  - `add_border` 0.30: adds `radius=8` or a non-existent `stroke-width=1` alongside the stroke.
  - `promote_button` 0.66: keeps a stroke on the filled button, or also restyles the other button.
  - `disable_button` 0.61: adds a grey stroke the references don't have.
- **Verdict: not worth fine-tuning now.** A tuned Mini would mainly be learning the DSL's vocabulary, which every
  SFT run already teaches, and its zero-shot starting point is lower than Qwen's or Gemma's. It also costs about
  4x more per eval row than Gemma on vLLM (transformers-only generation, plus forced thinking). Worth re-checking
  once vLLM supports it and a no-reasoning mode exists.

Results (private dataset): `mszarski/design-edit-screens`, under `thinkingmachines__Inkling-2-Mini/`.

## Correction: "plain Qwen, no-think" via the router was reasoning all along

The HF router's Qwen3.8-27B provider ignores `chat_template_kwargs: {"enable_thinking": false}`. It still reasons
(649 reasoning tokens on a sample goal request) and returns only the answer in `content`. Every router number labelled
"Qwen no-think zero-shot" in this README (0.853 `test_novel`, 0.983 rubric, and the 0.868 / 0.962 used as the bar in
rounds 7 and 8) is really **Qwen with reasoning**. Gemma-4-31B and Qwen3-235B-Instruct really don't reason
(0 reasoning tokens), so the screen of non-Chinese models is unaffected. `eval_baseline.py` now records reasoning
tokens and warns when `--no-think` was ignored.

Re-run with the GPU eval harness the tuned models use (vLLM, `enable_thinking=False` in the template,
greedy), on the current v8 test sets. Exact match:

| | seen (500) | paraphrased (490) | goals (450) | unseen v2 (1,050) |
|---|---|---|---|---|
| Qwen3.8-27B, **really** no-think | 0.830 | 0.763 | 0.818 | 0.752 |
| Qwen3.8-27B with reasoning (router) | 0.852 | 0.782 | 0.953 | 0.850 |
| Qwen 27B SFT (v6 data) | 0.976 | 0.935 | 0.829 | 0.764 |
| Qwen 27B RL, step 150 (v6 data) | 0.978 | 0.926 | 0.938 | 0.811 |
| Qwen 27B RL, full fixed reward | 0.974 | 0.918 | 0.969 | 0.731 |
| Gemma RL, step 150 (v6 data) | 0.978 | 0.924 | 0.902 | 0.822 |
| Gemma SFT v8, 3-seed mean | 0.945 | 0.888 | 0.916 | 0.810 |

- **Fine-tuning does help on unseen types**, contrary to what rounds 7 and 8 concluded: in the same fast no-think mode,
  Gemma SFT v8 is +8 points over plain Qwen on unseen types and +10 on goals (paired CIs exclude 0), and Qwen RL step
  150 is +6 and +12. Qwen SFT alone is +1 on both (not significant); RL supplies its gain.
- **Reasoning is worth about 10 points on unseen types (0.752 to 0.850) and 14 on goals** for plain Qwen. That is
  the real ceiling to aim at in fast mode.
- **Qwen vs Gemma as a base:** trained on the same data with the same RL recipe (step 150), the two are tied within
  run-to-run noise (unseen 0.811 vs 0.822, goals 0.938 vs 0.902). Gemma stays the default.
- Caveat: the tuned models' training data contains rows whose effect matches held-out types (next section), so their
  unseen-type numbers are inflated by an unknown amount. The clean baseline in round 9 measures it.

Results (private dataset): `mszarski/design-edit-screens`, under `Qwen__Qwen3.8-27B/` and `mszarski__design-edit-*`.

## All goal-rubric numbers, re-graded with the *minimal* criterion

Every saved `test_goal` output re-judged with the current rubric (gpt-oss-120b, minimal-aware). Earlier tables in
this README use the old rubric. Re-scoring saved outputs with the current parser reproduced every reported
exact-match number, so only the rubric numbers changed.

| model | old rubric | **current rubric** |
|---|---|---|
| Qwen3.8-27B thinking, zero-shot | 0.992 | 0.988 |
| Qwen3.8-27B no-think, zero-shot | 0.983 | 0.983 |
| Muse-Glimmer-30B zero-shot | 0.979 | 0.979 |
| Muse-Spark-Open zero-shot | 0.988 | 0.975 |
| Gemma-4-31B / Gemma-4-26B-A4B zero-shot | about 0.94 / 0.933 | 0.929 / 0.908 |
| Inkling / Inkling-Small zero-shot | 0.850 / 0.867 | 0.838 / 0.829 |
| Granite-4.2-30B zero-shot | 0.588 | 0.404 |
| 4B SFT v3 / v4 / v5 | 0.829 / 0.646 / 0.546 | 0.833 / 0.658 / 0.537 |
| 4B v3 + judge-reward GRPO | 0.696 | 0.700 |
| Qwen 27B SFT / + GRPO small / + GRPO big | 0.983 / 0.983 / 0.971 | **0.950** / 0.925 / 0.512 |
| Muse-Glimmer SFT / + GRPO (fixed judge) | – | 0.921 / 0.908 |

Models that weren't RL-trained barely move (within the judge's ±0.02 noise; Granite's drop is where it was already
far behind). The *minimal* criterion mostly penalizes the RL-trained models, which is where over-editing happened.
Rankings are unchanged.

## Muse-Glimmer-30B (Meta, Apache-2.0): SFT and RL with the fixed judge

Same 7,490-row SFT recipe as the Qwen 27B, using `--template-kwargs '{"reasoning_strength": "none"}'` (the template's
fast mode). Muse-Glimmer uses a channel chat format (`to=self` reasoning / `to=user` answer); `strip_fences` now keeps
only the final `to=user` message, so evaluation and RL rewards parse it. SFT took about 61 min on one H200 (about $6).
RL is GRPO from the SFT checkpoint with the fixed reward (visual judge incl. *minimal*, edit-size penalty), KL β=0.02,
a 50/50 goal/reference prompt mix (`rl_fixed`), and 200 steps, about 2.2 h on 2× H200 (about $22), with checkpoints every 50 steps
in `mszarski/design-edit-grpo-glimmer-ckpt`.

| split | Qwen3.8-27B SFT | **Muse-Glimmer SFT** | Muse-Glimmer SFT + RL |
|---|---|---|---|
| `test` | 0.976 | **0.982** | 0.976 |
| `test_paraphrased` | 0.933 | **0.933** | 0.916 |
| `test_novel` | **0.823** | 0.773 | 0.767 |
| `test_novel_paraphrased` | **0.776** | 0.728 | 0.710 |
| `test_goal` strict | 0.629 | **0.775** | 0.750 |
| `test_goal` rubric (with *minimal*) | **0.950** | 0.921 | 0.908 |
| avg patch lines on goals | – | 1.14 | 1.46 |

- **A fully non-Chinese base gets within a few points of Qwen after the same SFT.** It's more precise on known edits,
  more often exactly right on goals, and weaker on unseen edit types (`add_border` 0.73, `promote_button` 0.46).
- **RL with the fixed judge still didn't help.** Over-editing is much milder than in the earlier big run (patch size
  1.14 → 1.46 lines vs a goal rubric collapse before), and `promote_button` improved (0.46 → 0.65). But
  `duplicate_setting` fell 1.00 → 0.21 from an **off-by-one**: "duplicate the row *underneath* it" now inserts the
  copy *above* it. Identical content in a different order is invisible to a screenshot judge, so RL drifted on
  exactly what the reward couldn't see.

Across five RL runs the pattern holds: **GRPO in this repo reliably finds and exploits the reward's blind spots**
(fill changes, extra emphasis, insertion order). With rewards this coarse, the SFT checkpoint is the best model. The next
improvement has to come from the reward side: structural checks on *where* things moved (the change-fact
machinery in `rewards.py` can verify order for reference prompts), or rubrics with per-request expected effects.

## Fixing the judges' over-editing blind spot

Both judges only checked for changes to *other* elements, so the big RL run's extra emphasis on the edited element
("darker **and** bold") passed. Added a **minimal** criterion to the visual judge (5th dimension) and to every goal
rubric, plus an edit-size penalty in the RL reward (0.1 per property change beyond 3 on goal prompts).

Calibration on a set built around the failure (Llama-4-Maverick visual judge):

| case | old 4-dim judge passes | new 5-dim judge passes |
|---|---|---|
| correct edits (should pass) | 16 / 20 | 16 / 20 |
| correct edit + extra emphasis on the same element (should fail) | **11 / 19** | **0 / 19** |
| other bad edits (should fail) | 1 / 20 | 0 / 20 |

Re-judging the saved 27B `test_goal` outputs with the minimal-aware rubric (gpt-oss-120b):

| model | old rubric | new rubric |
|---|---|---|
| 27B SFT | 0.983 | **0.950** |
| 27B SFT + GRPO small | 0.983 | 0.925 |
| 27B SFT + GRPO big | 0.971 | **0.512** |

The fixed judge exposes the big run's over-editing (`disable_button` 0.23) and shows the small run had started
to drift as well. **By the corrected measure, the 27B SFT checkpoint is the best model so far.** Earlier rubric
numbers in this README use the old rubric.

## Screening non-Chinese base models (zero-shot, no-think)

Every candidate run through the HF router in fast (thinking-off) mode on the first 150 rows of `test` and
`test_novel` and all 240 rows of `test_goal` (rubric-judged by gpt-oss-120b). "Lenient" rewrites `set #n5` to
`set n5` (a zero-shot ID-format habit that any SFT fixes) before scoring. Judge noise is about ±0.02.

| model | maker, license | trainable here? | valid | `test` (lenient) | `test_novel` (lenient) | `test_goal` rubric |
|---|---|---|---|---|---|---|
| Muse-Spark-Open-816B-A42B | Meta, custom (gated) | no (816B MoE) | 1.00 | 0.853 | 0.840 | **0.988** |
| **Muse-Glimmer-30B** | Meta, Apache-2.0 | **yes** (30B dense) | 0.97 | **0.860** | 0.760 | 0.979 |
| Gemma-4-31B-it | Google, Apache-2.0 | yes (31B dense) | 0.95 | 0.800 | 0.633 | 0.933–0.950 |
| Gemma-4-26B-A4B-it | Google, Apache-2.0 | yes (MoE, 4B active) | 0.85 | 0.600 | 0.513 | 0.933 |
| Inkling | Thinking Machines, Apache-2.0 | no (1.9 TB) | 0.79 | 0.773 | 0.713 | 0.850 |
| Inkling-Small | Thinking Machines, Apache-2.0 | no (532 GB) | 0.80 | 0.753 | 0.713 | 0.867 |
| Granite-4.2-30B | IBM, Apache-2.0 | yes | 0.37 | 0.400 | 0.460 | 0.588 |
| *Qwen3.8-27B (reference)* | *Alibaba, Apache-2.0* | *yes* | *0.99* | *0.820* | ***0.853*** | *0.983* |

- **Muse-Glimmer-30B is the best trainable non-Chinese base.** It roughly matches Qwen3.8-27B zero-shot
  (slightly better on `test`, behind on `test_novel`, equal on goals), it's Apache-2.0, and it's supported by transformers.
- **Muse-Spark-Open** is the strongest model overall but far too large to fine-tune here. It's a good teacher
  for the self-healing pipeline instead of Qwen.
- **Inkling** (named in Figma's post) underperforms here even after the format fix, mostly on goal-level edits.
- **Gemma-4-31B** is solid but weaker on unseen edit types; Granite struggles with the format.

## Round 9: broad edit types, and brief reasoning (Gemma 4 31B, 3 seeds each)

Training sets (4,418 rows each), built by `scripts/build_v9.py` from v8 with every row whose *effect* matches a
held-out test type removed (`design_edit.leak`, 1,364 rows in v8):
* **broad**: the teacher-written goal rows replaced by 2,097 rows over ~170 new edit types (`propose_types.py`,
  `distill_heal.py --types`), a few dozen each.
* **broad-think**: the same rows, each answer preceded by a <=35-word rationale in `<think>` tags (`add_rationales.py`).
The planned *clean* arm was dropped to save cost. The first attempt of all runs was lost to the Hub storage quota
(merged 62 GB checkpoints); training now pushes only the LoRA adapter (`--adapter-only`) and
`eval_model.py --adapter` merges it at eval time.

Exact match, mean of 3 seeds (± seed std):

| Gemma 31B SFT | seen | paraphrased | goals | unseen v2 |
|---|---|---|---|---|
| v8 (trained on leaked rows) | 0.945 ± .007 | 0.888 ± .014 | **0.916** ± .025 | **0.810** ± .019 |
| v9 broad | **0.955** ± .005 | 0.886 ± .009 | 0.827 ± .050 | 0.710 ± .007 |
| v9 broad-think (scored as is) | 0.807 ± .107 | 0.763 ± .065 | 0.564 ± .277 | 0.657 ± .039 |
| v9 broad-think (patch lines only) | 0.841 | 0.795 | 0.665 | 0.661 |

Unseen and goal types, per kind (v8 / broad / broad-think as is):

| kind | v8 | broad | broad-think |
|---|---|---|---|
| promote_button | 0.94 | 0.01 | 0.00 |
| set_weight | 0.84 | 0.64 | 0.74 |
| spread_out | 0.32 | **0.70** | 0.33 |
| add_border | 0.70 | 0.77 | 0.74 |
| duplicate_setting | 0.87 | 0.88 | 0.82 |
| darken_text / set_width | 1.00 / 1.00 | 0.98 / 1.00 | 0.96 / 1.00 |
| disable_button (goal) | 0.80 | 0.49 | 0.67 |
| highlight_plan (goal) | 1.00 | 1.00 | 0.37 |
| toggle_on (goal) | 0.94 | 0.99 | 0.66 |

* **The v8 "generalization" was partly leakage.** The drops are concentrated in the kinds v8 had leaked teacher rows
  for: promote_button 0.94 -> 0.01 (176 leaked rows), disable_button 0.80 -> 0.49 (54), set_weight 0.84 -> 0.64 (261).
  Leaving out promote_button, broad is *ahead* on unseen: 0.827 vs 0.789 for v8.
* **Breadth helps genuinely unseen kinds** (spread_out +38, add_border +7) and keeps seen/paraphrased at v8 level;
  it cannot teach a convention that only the leaked rows showed (promote_button: drop the outline *and* fill). Without a clean arm, breadth vs. no breadth is not separated.
* **broad-think failed as a recipe.** The trained models never emit the `<think>` tags. Seeds 0 and 1 often write a
  bare rationale and stop without a patch (14-40% of rows), and seed 2 ignores the rationale and answers directly.
  The data and the chat-template rendering both contain the tags, so the cause is on the training or decoding side
  and still needs a look before any reasoning-trained run is trusted.

**Follow-up: the broad-think format failure was a train/inference prompt mismatch.** With `enable_thinking=False`,
Gemma 4's chat template ends the *generation* prompt with an empty thought block (`<|channel>thought\n<channel|>`)
but renders the full conversation without it. TRL's prompt-completion path therefore trained every Gemma no-think
SFT run (v7, v8, v9) on a prompt the model never sees at inference. `train_sft.py --match-inference-prompt`
pre-renders the exact generation prompt (verified token-identical on 50/50 rows for Gemma and Qwen).

One broad-think seed retrained with the fix (`design-edit-sft-gemma-v9-broad-think-fix-s0`): every output now has a
closed `<think>` block (median 29 words) followed by the patch. Scores (exact; broad = 3-seed mean):

| | seen | paraphrased | goals | unseen v2 |
|---|---|---|---|---|
| broad | 0.955 | 0.886 | 0.827 | 0.710 |
| broad-think, fixed (1 seed) | 0.940 | 0.853 | 0.760 | 0.683 |

Brief reasoning still does not help. Per kind it gains on set_weight (+9) and disable_button (+7) but loses on
spread_out (0.70 -> 0.35) and highlight_plan (1.00 -> 0.72), and the failures show why: the rationale pulls the model
back to its priors. It reasons in CSS ("change justify to `space-between`", which is not a value of this language;
`justify=between` is also missing from SYSTEM_PROMPT) and over-edits ("also restyle the plan's button").
Short rationales seem to cost conventions without buying the planning that long reasoning gives plain Qwen.

## Rounds 11–12: rejection-sampled reasoning SFT (Gemma 4 thinking kept on)

No-think SFT erased Gemma's thinking mode: with thinking switched on, the round-10 model returned empty answers.
So these rounds train from **base** Gemma with thinking on, on its *own* correct reasoning:
1. `scripts/sample_traces.py`: 4 thinking traces per training request (temperature 0.8).
2. `scripts/filter_traces.py`: keep the shortest finished trace whose patch is correct. Correct means an exact match
   to the reference, or, for realistic items, passing the compiled checks, so valid alternatives count.
3. `train_sft.py --template-kwargs '{"enable_thinking": true}' --match-inference-prompt`. Gemma's template drops
   reasoning from assistant turns, so the inference-matched rendering keeps the full
   `<|channel>thought ...<channel|>patch` as the target.

* **v11**: 2,959 traces from the synthetic broad-p2 requests. Gemma's own sample accuracy was 59.6%; 67% of requests
  had a usable correct trace, with a median of 141 tokens.
* **v12**: v11's traces plus 3,348 traces from the 5,383 realistic design-system items
  (`design-edits-v11-real`, 1,457 screens written like eval v2 but with different seeds and no overlapping designs),
  6,307 in total.

| Gemma 31B | v1 seen | paraphrased | goals | unseen v2 | **eval v2** | + 1 review round |
|---|---|---|---|---|---|---|
| plain, thinking on | 0.814 | 0.743 | **0.900** | 0.722 | 0.636 | |
| broad-p2 SFT (no thinking) | **0.956** | **0.904** | 0.864 | 0.770 | 0.647 | |
| v8 SFT (no thinking) | 0.945 | 0.888 | 0.916 | 0.810* | 0.665 | 0.685 |
| v11 reasoning SFT | 0.840 | 0.776 | 0.876 | 0.784 | 0.645 | |
| **v12 reasoning SFT** | 0.832 | 0.763 | 0.871 | **0.822** | 0.667 | **0.701** |
| plain Qwen 3.8 27B, reasoning (API) | 0.852 | 0.782 | 0.953 | 0.850 | **0.717** | |

\* v8 trained on leaked held-out rows.

* **Reasoning survives this SFT.** On eval v2, 434/445 v11 answers have a closed thinking block (median 113 words)
  and none is empty.
* **Design-system examples are what eval v2 needed.** v12 reaches 0.888 on state requests (Qwen: 0.907), and with
  one review round 0.701 overall, the best Gemma score and within the ±2.2-point error of plain Qwen with reasoning.
  Unseen v2 reaches 0.822, the best Gemma score without leaked training rows.
* **Weak spot: conventions the model couldn't already produce.** Training only on its own correct traces leaves out
  the ~33% of requests it couldn't solve. v1 seen and paraphrased stay about 12 points below no-think SFT, and eval v2
  goal (0.48) and structure (0.45) requests lag v8 and Qwen. RL on prompts it solves only sometimes, or guided
  traces for unsolved prompts, are the remedies.

### Round 12 RL: GRPO with thinking on, check-based reward, dynamically sampled prompts

* **Prompts** (`design-edits-v12-think-rl`, built by `scripts/build_v12.py`): realistic design-system items that have
  compiled checks and that base Gemma solved 1–3 times out of 4 (408), plus 136 items it never solved (25%).
  About 2,200 of the 3,412 checkable items were solved 4/4 and were left out, because they give zero advantage.
  This is DAPO's dynamic sampling, done once up front.
* **Reward** (`--reward checks`): `grade_checks` score (0.6 keep-in + 0.3 keep-out + 0.1 no new lint, renormalized
  against the no-op), -0.5 for an invalid patch. This is deterministic and needs no judge calls during training.
* **Run**: starts from the v12 reasoning-SFT adapter (merged in a CPU subprocess), thinking on, 8 samples per prompt,
  1,024-token completion cap, β=0.02, lr 1e-5, 32 prompts per step, 150 steps on 2×H200 (~2.5 min/step).

| eval v2 | ALL | consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|
| v12 reasoning SFT | 0.667 | 0.730 | 0.694 | 0.479 | 0.888 | 0.452 |
| v12 + 1 review round | 0.701 | 0.716 | 0.824 | 0.489 | 0.897 | 0.452 |
| RL checkpoint-50 | 0.694 | 0.703 | 0.778 | 0.511 | 0.897 | 0.468 |
| RL checkpoint-50 + 1 review round | 0.701 | 0.703 | 0.806 | 0.532 | 0.879 | 0.468 |
| RL checkpoint-100 | 0.703 | 0.730 | 0.815 | 0.489 | 0.897 | 0.468 |
| **RL checkpoint-150 (final)** | **0.724** | **0.757** | **0.815** | **0.543** | 0.897 | 0.500 |
| plain Qwen 3.8 27B, reasoning (API) | 0.717 | 0.635 | 0.815 | 0.543 | 0.907 | 0.581 |

* **The final checkpoint matches plain Qwen with reasoning** (0.724 vs 0.717; within the ±2.2-point error), the first
  Gemma model to do so on eval v2. It is 5.7 points above the v12 SFT start, every category improves, and none of the
  445 answers is empty. Direct requests rise 12 points: the gain review gave the SFT model, now in a single pass. A
  review round on top of RL adds almost nothing (+0.7 at checkpoint-50).
  On the 278 items with deterministic checks, the check pass rate rises from 0.727 (checkpoint-50) to 0.763 (100) and 0.773 (150).
* The run's final adapter push failed on model-card metadata (PEFT names the local merged base);
  `train_grpo.py` now skips that README. Checkpoint-150 in `design-edit-grpo-gemma-v12-ckpt` is the final model
  (apply on top of `design-edit-sft-gemma-v12-think-s0/adapter`).
* **Truncation pressure.** During training the share of rollouts cut off at 1,024 tokens without an answer rose
  from 31% to 58%, and mean reward fell (0.46 → 0.33), even though answered rollouts scored about 0.68.
  Evaluation allows 4,096 tokens, so only about 1% of answers are lost. A truncation penalty or a longer cap would
  keep training and evaluation consistent.
* **Still behind Qwen on structure requests** (−8 points; goal is now level). These are edits whose correct form the
  model rarely samples, so neither RFT nor RL on its own samples teaches them. Guided traces (a teacher reasoning
  toward the reference) are the next lever.

### Round 12 RL, continued (v12b): 150 more steps on the same prompts

The previous run saved no optimizer state, so this one starts a fresh LoRA on top of the merged base + v12 SFT +
RL checkpoint-150 adapters. It uses the same 544 prompts and settings, on 2×H200 for 6.2 h.

| | eval v2 | eval v2.1 | v2.1 consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|---|
| start (RL v12 checkpoint-150) | 0.724 | 0.824 | 0.877 | 0.923 | 0.674 | 0.924 | 0.650 |
| v12b checkpoint-50 | **0.733** | **0.843** | 0.908 | 0.923 | 0.674 | 0.933 | 0.733 |
| v12b checkpoint-100 | **0.733** | **0.843** | 0.908 | 0.913 | 0.696 | 0.933 | 0.717 |
| v12b checkpoint-150 | **0.733** | 0.836 | 0.892 | 0.923 | 0.696 | 0.933 | 0.667 |
| checkpoint-50, vote of 8 samples | 0.726 | **0.843** | 0.938 | 0.933 | 0.674 | 0.924 | 0.700 |

* **It gains about 2 points by step 50 and then plateaus.** Training reward is flat at about 0.75 throughout. About
  45% of the prompt groups have zero reward variance (all 8 rollouts right, or all wrong), and only 8–14% of rollouts
  hit the 1,024-token cap. The prompts were picked for the *base* model, so most no longer teach anything: re-pick
  them for the current model.
* **Voting doesn't help.** `eval_model.py --vote 8` samples 8 answers at temperature 0.8 and keeps the one whose
  applied result most samples agree on (`design_edit/vote.py`; new-node ids and names are ignored). It ties a single
  greedy answer, so the remaining errors are systematic, not sampling noise.

### Round 12c RL: prompts re-picked for the current model, 2,048-token budget

`sample_traces.py --adapter <stack>` samples the v12b checkpoint-150 model 8 times on all 3,412 training prompts.
572 are never solved, 481 sometimes and 2,359 always. The RL set is the 481 mixed prompts plus 160 never-solved ones
(641). The token cap is doubled to 2,048 to test whether a longer reasoning budget helps.

| | eval v2 | eval v2.1 | consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|---|
| v12b checkpoint-100 (start of the comparison) | 0.733 | 0.843 | 0.908 | 0.913 | 0.696 | 0.933 | 0.717 |
| v12c checkpoint-50 | 0.726 | 0.843 | 0.938 | 0.913 | 0.663 | 0.952 | 0.700 |
| v12c checkpoint-100 | 0.730 | 0.833 | 0.908 | 0.933 | 0.641 | 0.933 | 0.700 |

* **Re-picking worked as intended, but scores didn't move.** Zero-variance groups fell from 45% to about 30%, and only
  about 1% of rollouts hit the cap. Training reward stayed at about 0.69. Paired against v12b checkpoint-100, the
  model won as many items as it lost (+15/−15, then +11/−15). We cancelled the run at about step 107.
* **More reasoning budget doesn't help either:** at 1,024 tokens only 8–14% of rollouts were cut off, and doubling the
  cap changed nothing. The prompts the model never solves don't get solved by RL, because no rollout earns reward.

## v13: SFT on reference-guided ("rationalized") traces for never-solved prompts

To get learning signal on the 572 never-solved prompts, `sample_traces.py --hint` shows the model the reference answer
as a private note and asks for its own reasoning (STaR-style rationalization). `filter_traces.py --reject-hint-leak`
keeps only correct traces that never mention the note. Then we train on them *without* the hint.

* With the hint, 81.6% of samples are correct. 445 of the 572 prompts keep a usable trace; 328 correct traces were
  dropped for leaking the note. By kind: goal 255, state 69, consistency 59, structure 36, direct 26.
* Mix: those 445 traces plus 1,500 of the model's own correct traces on mixed and solved prompts (as replay), 1,945 rows.
  We train one epoch at lr 2e-5 with thinking on, as a new LoRA on top of SFT v12 + RL v12 checkpoint-150 + v12b
  checkpoint-100 (`train_sft.py --base-adapter`). Loss: 0.18 → 0.15.

| | eval v2 | eval v2.1 | consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|---|
| v12b checkpoint-100 | 0.733 | 0.843 | 0.908 | 0.913 | 0.696 | 0.933 | 0.717 |
| **v13 hint SFT** | **0.742** | **0.845** | 0.908 | 0.933 | **0.717** | 0.924 | 0.683 |

* **The best score yet on both evals, but within noise:** paired on v2.1, 15 items won and 14 lost (+0.2 ± 2.5 points).
  Goal requests, which most of the new traces target, gain 2 points; structure loses 3. No empty outputs.
* **Together with 12b and 12c, this points to a plateau at about 0.84 on v2.1** for Gemma-4-31B with this data. RL,
  voting, a longer budget and rationalized traces each move the score by about 1 point. The remaining failures are
  mostly goal and structure requests. They need better training data there (more and harder goal and structure
  examples, with verified references), not more optimization on the current set.

## Eval v3: harder items on larger screens (and our training doesn't transfer)

Eval v2.2 saturated at about 0.96, so eval v3 asks for harder edits under the same grading conventions
(`eval_v3/SPEC.md`, `eval_v3/CONVENTIONS.md`).

* **New, larger screens.** There are 40 screens, all of new types, with a median of 83 nodes (v2: 15–45). They have
  repeated components and a few realistic imperfections each.
* **Item kinds that need care, not guessing:**
  * goal: designer-level goals that need several coordinated changes;
  * structure: regroup, re-nest and reorder;
  * multi_step: 2–4 changes in one request;
  * propagate: reach every instance or implied consequence;
  * system_audit: fix off-system values in a region and leave on-system ones alone;
  * pattern_copy: build a new card or row exactly like the existing ones.
* **Built by an agent workflow** (`eval_v3/build_workflow.js`, `eval_v3/tool.py`). Five Opus authors each wrote 8
  screens and about 36 items. A separate blind Opus reviewer per batch tried its own valid answers against the
  checks, then approved, fixed or rejected each item.
* **The gate is stricter than v2.2's.** The reference passes, a different valid answer passes, doing nothing fails,
  and at least one plausible wrong answer ("trap") must fail the exact checks.
* Result: 181 written; 176 approved, about a quarter of them after fixes; 5 rejected as too easy. The split is dev
  88 / test 88, by screen. Dataset: `mszarski/design-edits-eval-v3` (private).

| eval v3 (176 items, judge DeepSeek-V4.1-Flash) | all | goal | multi_step | pattern_copy | propagate | structure | system_audit |
|---|---|---|---|---|---|---|---|
| plain Qwen 3.8 27B, reasoning | **0.767** | **0.886** | **0.657** | 0.600 | **0.784** | **0.846** | 0.667 |
| plain Gemma 4 31B, thinking | 0.747 | 0.857 | 0.647 | **0.667** | 0.703 | 0.763 | **0.867** |
| **v13 (our best on v2.2)** | 0.644 | 0.829 | 0.618 | 0.533 | 0.568 | 0.658 | 0.533 |
| DeepSeek-V3.2, no reasoning | 0.218 | 0.457 | 0.143 | 0.200 | 0.189 | 0.079 | 0.286 |

* **v3 is much harder:** Qwen drops from 0.924 to 0.767 and DeepSeek-V3.2 from 0.686 to 0.218. 21 items fail for
  every model.
* **Our training made Gemma worse on harder edits.** Paired on the same items, v13 trails plain Gemma with thinking
  by 10.3 ± 7.5 points (wins 14, loses 32) and Qwen by 12.6 ± 7.6. On v2.2 it led both.
* **Why: training compressed the reasoning and the edits.**
  * v13 thinks a median 155 words on v3; plain Gemma thinks 350.
  * On the items v13 loses, its patches are shorter than plain Gemma's (median 4 lines against 6) and than the
    reference (5). It does part of the job: it converts some prices but not all of them, or fixes some
    off-system values but misses others.
  * This is what the training selected for. The SFT kept the *shortest* correct trace. RL ran on v2-style
    single, local edits on small screens with a tight token cap. Rewards and lint favored small patches.
* **Where the drop happens:**

  | model | v3 pass | median thinking words |
  |---|---|---|
  | plain Gemma, thinking | 0.747 | 350 |
  | v12 reasoning SFT | 0.690 | 282 |
  | + RL v12 checkpoint-150 | 0.667 | 206 |
  | v13 | 0.644 | 154 |

  Every stage costs a little (−5.8, −1.7 and −2.3 points; each within noise, −10.3 ± 7.5 in total). The thinking
  shrinks at every stage. See `PLAN_v14.md`.
* **Lesson: an eval that matches the training distribution hides overfitting.** Every round after v12 looked like
  progress or a plateau on v2.x. Only a harder, differently built eval showed that the model had lost general
  capability.

## Eval v2.2: blind re-review by Opus agents, fresh checks, a held-out split

An independent review of v13's 66 eval-v2.1 failures found that about half were still grading defects. It also
found a bug: `repair_eval_v2.py` rewrote criteria but never recompiled the deterministic checks, so 238 of 278 items
showed the judge stale check results. Eval v2.2 re-reviews every item:

* **Written conventions** (`eval_v22/CONVENTIONS.md`):
  * alternatives are merged into one criterion;
  * no ids or indices for new nodes;
  * a label stored in a node's name can be changed with `text=` or `name=`;
  * "next to" accepts a sibling or a new row;
  * exclusive selection swaps every property the sibling tabs differ in;
  * the design system takes precedence over the design, with defined exceptions;
  * the rule for when to drop an item.
* **A workflow of 8 Opus agents (plus one consistency pass)** reviewed all 445 items, blind to every model's
  outputs (`eval_v22/repair_workflow.js`). For each item, an agent writes criteria, exact checks (with a new
  `{"any": [...]}` combinator for alternatives) and at least one valid answer other than the reference.
  `eval_v22/save_item.py` saves an item only if the reference and the alternatives pass and doing nothing fails.
* Result: 177 kept, 221 fixed, 47 dropped (false premises, ambiguous requests, poor references), leaving 398 items.
  Every item now has fresh checks.
* **Dev/test split by screen** (198/200), so later checkpoint choices can be made on dev and reported on test.
* **Judge: DeepSeek-V4.1-Flash** (gpt-oss-120b gives the same numbers within 0.5 points; showing the check result to
  the judge changes nothing).

| eval v2.2 (judge DeepSeek-V4.1-Flash) | all | dev | test | consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|---|---|
| RL v12b checkpoint-150 | **0.960** | 0.959 | **0.960** | 0.982 | 0.991 | 0.895 | 0.980 | 0.926 |
| v13 hint SFT | 0.957 | 0.959 | 0.955 | 0.982 | 0.981 | 0.895 | 0.971 | 0.945 |
| RL v12 checkpoint-150 | 0.957 | 0.964 | 0.950 | 1.000 | 0.991 | 0.895 | 0.971 | 0.909 |
| RL v12c checkpoint-50 | 0.957 | 0.975 | 0.940 | 0.982 | 0.991 | 0.868 | 0.980 | 0.945 |
| RL v12b checkpoint-100 | 0.955 | 0.959 | 0.950 | 0.982 | 0.981 | 0.895 | 0.980 | 0.909 |
| v12 reasoning SFT + 1 review | 0.935 | 0.934 | 0.935 | 0.982 | 0.944 | 0.855 | 0.971 | 0.909 |
| plain Qwen 3.8 27B, reasoning | 0.924 | 0.924 | 0.925 | 0.911 | 0.917 | 0.868 | 0.980 | 0.926 |
| v12 reasoning SFT | 0.874 | 0.883 | 0.865 | 0.964 | 0.796 | 0.803 | 0.951 | 0.891 |
| plain Gemma, thinking | 0.861 | 0.858 | 0.865 | 0.982 | 0.741 | 0.868 | 0.951 | 0.800 |
| Gemma v8 SFT (no thinking) | 0.859 | 0.843 | 0.875 | 0.875 | 0.935 | 0.803 | 0.863 | 0.764 |
| Qwen SFT (no thinking) | 0.859 | 0.858 | 0.860 | 0.839 | 0.787 | 0.882 | 0.892 | 0.927 |
| plain Gemma, no thinking | 0.708 | 0.741 | 0.675 | 0.893 | 0.741 | 0.684 | 0.588 | 0.709 |
| DeepSeek-V3.2 | 0.686 | 0.712 | 0.660 | 0.857 | 0.843 | 0.737 | 0.631 | 0.236 |

* **Our RL models now beat plain Qwen with reasoning significantly:** v13 against Qwen, paired, wins 23 items and
  loses 10 (+3.3 ± 2.8 points); RL v12b checkpoint-100 is +3.0 ± 2.8. Under v2.1 the gap was hidden by grading noise.
* **RL is the step that mattered:** RL v12b checkpoint-100 against the v12 SFT it started from is +8.1 ± 3.2 points.
  The reasoning SFT alone is not significantly better than plain Gemma with thinking (+1.3 ± 3.0).
* **Everything after the first RL run is flat:** v12b, v12c and v13 are all within ±1 point of RL v12 checkpoint-150
  (v13 against v12b checkpoint-100: +9/−8).
* **This eval is now nearly saturated.** Only 2 items fail for every model, and the best models fail about 16 of
  398. To measure further progress we need a harder eval: more goal and structure requests, multi-step edits, larger
  screens.
* **Caveat:** v2.2 accepts closely related extras (e.g. a radius added while making a tab look selected, a bolder
  label on a "more prominent" button). The earlier review counted 4 of these as over-editing. It is a judgment
  call, but it is one reason scores rose.
* **Found on the way:** `rewards.lint` uses a generic type scale (no 13/15/28/32) and a fixed contrast floor. It
  ignores each item's design system, so it penalizes answers that follow the system. It is part of the RL reward's
  score and of `filter_traces.py`; fixing it is a candidate for the next training round.

## Eval v2.1: repaired criteria (the "ceiling" was mostly grading defects)

On eval v2, 59 items (13%) failed for every strong model. Reading them showed mostly grading defects, not model errors:
* **Alternatives AND-ed:** "One acceptable solution ..." and "Another acceptable solution ..." were separate
  criteria, so every answer failed one of them (22 items).
* **Arbitrary choices required:** the criteria demanded the id or child index of a node the edit creates (70 items).
* **Invented exact values:** for vague requests, e.g. "a bit wider" required "w=280 or more".
* **Bad references:** e.g. a "Skip for now" link placed *inside* the button frame.

`scripts/repair_eval_v2.py` fixes this in two stages; both use DeepSeek-V3.2 as the writer:
1. **Rewrite every item's criteria under those rules.** A rewrite is kept only if the reference still passes
   (judge). Result: 381 rewritten, 33 unchanged, 31 kept their original criteria because the reference failed.
2. **Adjudicate the items every strong model still fails** (51 items). The adjudicator sees the request, the
   criteria, the reference and 7 models' answers, and decides keep / fix / drop. A fix the reference fails counts as
   a drop. Result: 32 fixed and 19 dropped, leaving 426 items.

Grading also changed: `grade_eval_v2.py --show-checks` tells the judge the deterministic check result as evidence.
Judge/check agreement stays at 88–94%, so the judge doesn't just copy it.
The file is `v21/eval_v21.jsonl` in the eval dataset repo. It has all 445 rows; dropped ones are marked and skipped.

| eval v2.1 (426 items) | v2 | **v2.1** | consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|---|
| v13 hint SFT (on top of v12b) | **0.742** | **0.845** | 0.908 | 0.933 | 0.717 | 0.924 | 0.683 |
| RL v12b checkpoint-100 | 0.733 | **0.843** | 0.908 | 0.913 | 0.696 | 0.933 | 0.717 |
| RL v12b checkpoint-50 | 0.733 | **0.843** | 0.908 | 0.923 | 0.674 | 0.933 | 0.733 |
| RL v12 checkpoint-150 | 0.724 | 0.824 | 0.877 | 0.923 | 0.674 | 0.924 | 0.650 |
| plain Qwen 3.8 27B, reasoning | 0.717 | 0.822 | 0.769 | 0.894 | 0.663 | **0.962** | **0.750** |
| v12 reasoning SFT + 1 review | 0.701 | 0.808 | 0.815 | 0.904 | 0.663 | 0.943 | 0.617 |
| RL v12 checkpoint-50 | 0.694 | 0.782 | 0.815 | 0.865 | 0.620 | 0.914 | 0.617 |
| Gemma v8 SFT (no thinking) | 0.665 | 0.770 | 0.738 | 0.875 | **0.728** | 0.838 | 0.567 |
| v12 reasoning SFT | 0.667 | 0.763 | 0.815 | 0.779 | 0.630 | 0.924 | 0.600 |
| Qwen SFT (no thinking) | 0.663 | 0.758 | 0.754 | 0.750 | **0.728** | 0.857 | 0.650 |
| plain Gemma, thinking | 0.636 | 0.742 | 0.785 | 0.740 | 0.598 | 0.933 | 0.583 |
| DeepSeek-V3.2 | 0.589 | 0.636 | 0.831 | 0.817 | 0.522 | 0.695 | 0.183 |
| plain Gemma, no thinking | 0.546 | 0.608 | 0.723 | 0.750 | 0.457 | 0.562 | 0.550 |

* **The ranking survives the repair.** Strong models gain about 10 points, weak ones 3–5: the old criteria mostly
  rejected *good* answers, which strong models give more often.
* **The ceiling is now about 0.98:** only 10 items fail for all 10 trained or reasoning models, against 59 before.
  Real headroom is about 14 points, not 4.
* **Our RL model leads plain Qwen by 2.1 points, which is not significant** (paired: 40 items won and 31 lost,
  ±3.9 at 95%). It is much better on consistency (+14) and worse on structure (−3) and state (−3).
* **Caveat:** the adjudication step chose which items to fix from these models' failures. That raises everyone on
  those items, but the comparison between models is fair; the 381 stage-1 rewrites were made blind to model outputs.

## Eval v2: realistic screens, a design system in context, criteria grading

The v1 test sets score exact match against one generated answer on the generator's five layouts, and the held-out
"unseen" kinds follow the generator's own conventions, which no prompt states. Eval v2
(`mszarski/design-edits-eval-v2`, 445 items from 232 screens) fixes all three:

* **Screens:** DeepSeek-V3.2 writes 20 kinds of app screens (dashboards, checkout, chat, tables, ...) in the design
  language.
* **Design system in the prompt:** each screen gets a sampled design system (`design_edit/design_system.py`: brand
  and text colors, type and spacing scales, button and selection states), so a request like "disable the Save
  button" has a defined answer.
* **Requests:** each screen gets requests of five kinds (direct, state, goal, structure, consistency), each with
  2–5 checkable criteria.
* **Item filter:** an item is kept only if the writer's reference patch passes its own criteria *and* the unedited
  design fails them, under a strict gpt-oss-120b judge (`scripts/build_eval_v2.py`).
* **Grading:** `scripts/grade_eval_v2.py`. Pass = the patch is valid and every criterion passes.

**Deterministic checks (ideas from CADGenBench).** `scripts/compile_checks.py` turns criteria into machine checks
(`design_edit/checks.py`):
* must-hold "keep-in" conditions on nodes, plus an "allowed" set of nodes outside which nothing may change
  ("keep-out"), in place of CADGenBench's keep-in/keep-out regions;
* a validity gate;
* an item passes only if every check holds, i.e. it is as good as its worst check;
* a score renormalized against the no-op, so "do nothing" scores 0.

Of 445 items, 278 compile into checks that the reference passes and the no-op fails. Those checks agree with the
LLM judge on **92–95%** of items for every model, so they can serve as a cheap, verifiable RL reward that still
accepts any valid answer.

| Model (one answer, no revision) | eval v2 pass | consistency | direct | goal | state | structure |
|---|---|---|---|---|---|---|
| Plain Gemma 4 31B | 0.546 | 0.635 | 0.685 | 0.372 | 0.542 | 0.468 |
| Plain Gemma 4 31B, **thinking on** | 0.636 | 0.689 | 0.648 | 0.447 | **0.879** | 0.419 |
| Gemma SFT v8 | 0.665 | 0.622 | 0.778 | **0.564** | 0.794 | 0.452 |
| Gemma SFT broad (round 9) | 0.656 | 0.486 | **0.889** | 0.479 | 0.729 | 0.597 |
| Gemma SFT broad-p2 (round 10) | 0.647 | 0.514 | 0.824 | 0.479 | 0.720 | **0.629** |
| Gemma broad-p2 + RL step 200 | 0.665 | 0.568 | 0.824 | 0.543 | 0.720 | 0.597 |
| Qwen 27B SFT | 0.663 | 0.649 | 0.685 | **0.564** | 0.813 | 0.532 |
| DeepSeek-V3.2 (API) | 0.589 | **0.743** | 0.750 | 0.468 | 0.692 | 0.129 |
| Plain Qwen 3.8 27B, reasoning (API) | **0.717** | 0.635 | 0.815 | 0.543 | **0.907** | 0.581 |

* **Rounds 9–10 did not transfer.** Every fine-tuned Gemma lands at 0.647–0.665 (±2.2 points standard error at
  n=445), so the v1 gains from broad data, prompt v2 and RL don't show on realistic screens.
* **Reasoning is the lever.** Thinking lifts plain Gemma by 9 points, and on design-system state requests it beats
  every fine-tuned model (0.88 vs 0.72–0.81) because it reads the design system. Plain Qwen with reasoning is best
  overall.
* **Our fine-tuning destroyed Gemma's thinking.** The RL step-200 model with thinking switched on returns empty
  answers on v1 tests (exact 0.11–0.19): no-think SFT removed the thinking mode entirely. A reasoning model has to
  be trained from base Gemma with thinking kept on.
* DeepSeek-V3.2 wrote the items but fails structure edits, mostly by changing unrelated nodes or writing invalid
  insert syntax.

**Propose → apply → review → revise (CADGenBench's render-and-review loop, text version).** `eval_model.py
--revise-rounds 1` applies the model's patch, shows it every change in plain words and the resulting design (or the
error), and lets it keep or correct the answer (`design_edit/revise.py`). One round, no training:

| | eval v2 pass | state | goal | direct | answers changed |
|---|---|---|---|---|---|
| Plain Gemma | 0.546 → **0.584** | 0.542 → 0.626 | 0.372 → 0.404 | 0.685 → 0.722 | 148 / 445 |
| Gemma SFT v8 | 0.665 → **0.685** | 0.794 → 0.832 | 0.564 → 0.585 | 0.778 → 0.769 | 43 / 445 |

The fine-tuned model revises far less (43 vs 148 answers changed) but still gains 2 points. The review turn needs a
longer context (`--max-model-len 8192`).

## Round 10: prompt-mismatch fix and system prompt v2 (Gemma 4 31B, broad data, seed 0)

Two single-seed SFT runs on the round-9 *broad* data, both with `train_sft.py --match-inference-prompt`:
* **broad-fix**: the same data and system prompt as round 9, so it measures the cost of the prompt mismatch.
* **broad-p2**: system prompt v2 (`prompts.SYSTEM_PROMPT`; dataset `design-edits-v9-broad-p2`), which lists the
  allowed values `align=start|end|center|stretch` and `justify=start|end|center|between`. v1 named the properties
  but never their values. This documents the language; it doesn't say *when* to spread items out.

| Gemma 31B SFT | seen | paraphrased | goals | unseen v2 |
|---|---|---|---|---|
| broad (round 9, 3 seeds) | 0.955 | 0.886 | 0.827 | 0.710 |
| broad s0 (round 9) | 0.948 | 0.890 | 0.882 | 0.720 |
| broad-fix s0 | 0.956 | 0.898 | 0.873 | 0.738 |
| broad-p2 s0 | 0.956 | **0.904** | 0.864 | **0.770** |

* **The mismatch cost about 1–2 points** (same seed: seen +0.8, paraphrased +0.8, unseen +1.8, goals −0.9). That's
  small, and within single-seed noise per split, but it's in the same direction on three of four splits. Use
  `--match-inference-prompt` from now on.
* **Listing the values fixes spread_out completely: 0.68 -> 1.00.** add_border also rises from 0.81 to 0.92.
  duplicate_setting drops from 0.92 to 0.80 and set_weight from 0.76 to 0.67, both within the range seen between seeds.
  Unseen overall is 0.770, the best Gemma SFT score without leaked training rows.
* promote_button is still 0.00: no training row demonstrates its convention.

### Round 10 RL: GRPO from the prompt-v2 SFT model (adapter-only)

`train_grpo.py --sft-adapter mszarski/design-edit-sft-gemma-v9-broad-p2-s0/adapter --adapter-only`, 200 steps on
`rl_v2`, visual reward v2 with Gemma-4-31B as judge, beta 0.02, lr 1e-5, h200x2 (~3 h). RL LoRA checkpoints:
`design-edit-grpo-gemma-v10-ckpt/checkpoint-{50,100,150,200}`. Evaluate with
`eval_model.py --adapter <sft>/adapter,<ckpt>/checkpoint-N`, which merges the adapters in order.

| Gemma 31B | seen | paraphrased | goals | unseen v2 |
|---|---|---|---|---|
| SFT broad-p2 s0 | 0.956 | 0.904 | 0.864 | 0.770 |
| RL step 50 | 0.954 | 0.900 | 0.871 | 0.774 |
| RL step 100 | 0.956 | 0.902 | 0.869 | 0.776 |
| RL step 150 | 0.956 | 0.904 | 0.851 | 0.779 |
| RL step 200 | 0.954 | 0.896 | **0.882** | **0.790** |

* **RL adds about 2 points on goals and unseen** by step 200 (add_border 0.92 -> 0.97, duplicate_setting 0.80 -> 0.85,
  disable_button 0.61 -> 0.66, set_weight 0.67 -> 0.71), and seen and paraphrased are unchanged. That's one seed, so the
  gain is suggestive, not established.
* **Why so little:** the average training reward rises only from 0.83 (steps 1–50) to 0.98 (steps 151–200). In 52% of
  groups all 8 completions scored the same, so those groups carry no gradient: the model is already right, or
  consistently wrong, on most prompts.
  Much bigger RL gains before (Qwen goals 0.83 -> 0.97) started from SFT models with far lower goal scores.
* promote_button stays at 0.00. RL can't discover a convention that neither the data nor the judge rewards.
* Pipeline notes:
  * The SFT adapter is merged in a CPU-only subprocess. Loading it in-process grabbed both GPUs (vLLM OOM), and after
    that fix the trainer/vLLM NCCL weight transfer still failed.
  * The Trainer pushes each checkpoint to the repo root, overwriting the last one. The `checkpoint-N` folders were
    rebuilt from the commit history.
  * The final upload failed on a model-card metadata error, so checkpoint-200 *is* the final model.

## Does SFT hurt reasoning? Qwen SFT re-evaluated with thinking on

The fine-tuned models were trained and tested with thinking off, so their unseen and goal scores were being
compared against plain Qwen *with* reasoning. `design-edit-sft27b` (trained no-think) re-evaluated with thinking on
(`eval_model.py --vllm --max-new-tokens 4096 --max-model-len 8192 --tag think`; results in
`design-edit-screens/mszarski__design-edit-sft27b/think/`). Exact match:

| Qwen 27B | seen | paraphrased | goals | unseen v2 |
|---|---|---|---|---|
| Plain, no reasoning | 0.830 | 0.763 | 0.818 | 0.752 |
| Plain, with reasoning (router) | 0.852 | 0.782 | **0.953** | **0.850** |
| SFT, no reasoning | **0.976** | **0.935** | 0.829 | 0.764 |
| SFT, with reasoning | 0.964 | 0.888 | 0.887 | 0.803 |

* Turning reasoning on for the SFT model recovers part of the gain: +6 goals, +4 unseen, but −5 paraphrased.
* It still trails plain Qwen with reasoning by 7 on goals and 5 on unseen. Its reasoning has collapsed to a
  median of about 30 words (plain Qwen: ~650 tokens), often just "We need answer patch only."
* So no-think SFT does cost some reasoning ability; nothing here gets the conventions *and* the reasoning gain.
  Training on reasoning traces (round 9's broad-think arm) or RL with thinking on are the next things to try.
* Caveat: the plain-with-reasoning row came from the router, not this harness.

## Design decisions, lessons and next steps

### Design decisions
- **Patches, not rewrites.** Output is about 1–5 lines instead of a 2k-token document. It is cheap to decode, easy to
  verify, and can't silently change unrelated nodes.
- **Labels come from `diff`, never hand-written.** Every SFT target applies cleanly by construction. The tests check
  `apply(before, diff(before, after)) == after` for every edit type.
- **Reward on effects.** A patch is scored by applying it and checking the result. Different-but-equivalent patches
  (another id for a new node, any yellow for "yellow") get full credit.
- **Repairs are reverse edits.** Break a clean design in a known way, so the correct fix is known exactly.
- **Keep the base model's reasoning.** Train on the model's own correct thinking traces, with thinking on, rendered
  exactly as at inference (`--match-inference-prompt`).

### Where it stands
**Update (`v15` Gemma 4 31B Vision GRPO & `v16` Local-Runnable `19.5 GB` Caveling-2-Mini Vision GRPO — see [`NEXT_STEPS.md`](NEXT_STEPS.md) and [`PIPELINE.md`](PIPELINE.md)):**
Eliminating `100%` of external `openai/gpt-oss-120b` LLM judge calls (`strip_redundant_judge_checks`), adding contrastive Turn-2 `review_revert` decoys + `--keep-out-penalty 0.25`, and training multimodal `BEFORE | AFTER` `#id`-badged visual self-review GRPO produced two complementary checkpoints:
- **`v15` Cloud `62 GB` BF16 (`google/gemma-4-31B-it` + `checkpoint-10` + `--review-image-structural`):**
  - **Untouched `eval_v3` `test` (`n=88`):** **`pass_geo = 0.875` (`77/88`)**, `criteria = 0.947`, **`0/176` (`0.000`) layout defects across all of `eval_v3`** (`full n=176 pass_geo = 0.903`, `dev = 0.932`), and **`0.944` `dev` / `0.940` `test` (`0.935` `pass_geo`)** on `eval_v2.2`.
- **`v16` Local-Runnable `19.53 GB` Native NVFP4+MXFP8 ([`mszarski/design-edit-caveling-v16`](https://huggingface.co/mszarski/design-edit-caveling-v16), post-trained from `caveman-so/caveling-2-mini`):**
  - **100% Local Runnability Preserved (`18.24 GiB` VRAM in `vLLM`):** `INKLING_ATTN_REGEX` + `merge_inkling_native_safetensors()` (`design_edit/lora.py`, `scripts/export_caveling_native.py`) update only the `168` native BF16 decoder attention projections while keeping all `1,130` NVFP4/MXFP8 expert, router, vision, `mtp.safetensors`, and `tiktoken/tokenizer.model` tensors byte-identical (`~3.2B` active params/loop on `24 GB` GPUs, `32 GB+` Apple Silicon `MLX`, or `llama.cpp` GGUF).
  - **New All-Time Record on Untouched `eval_v2.2` `test` (`n=200`):** **`det_pass = 0.965`, `pass_geo = 0.955`, `criteria = 0.974`** (`state = 1.000`, `direct = 0.980`, `structure = 0.970`; `full n=398`: `det_pass = 0.950`, `pass_geo = 0.945`) — **beating `v15` Gemma 4 31B (`0.940` / `0.935`) at `< 1/3` the memory footprint**.
  - **Screen-disjoint `heldout` & `eval_v3` (`n=176`):** `heldout` (`k=4`) rises `0.679 → 0.732` (`+5.3` pts; `0.780` after Stage-1 SFT); `eval_v3` achieves **`0/176` layout defects**, `dev pass_geo = 0.852` (`+2.3` pts over `caveling_visdiff` / `+9.1` pts over `base_r2`), `test pass_geo = 0.761` (`+3.4` pts over `base_r2`, **`v3_multi_step = 1.000` (`16/16`) on `test` / `0.943` overall**), and **rescues `9/17` (`52.9%`) of `v15`'s misses across `eval_v3` (`168/176 = 0.955` combined coverage)**.
  - **Turn-2 Incremental Delta Composition (`design_edit/revise.py:resolve_revision`):** Composing `diff(before, apply_patch(after1, p2))` when Turn-2 visual review targets `#id` badges inserted in Turn 1 cut `eval_v3` `test` invalid patches from `7 → 1` (`-86%`).

### What we learned
1. **Data drives most of the gains.** The large jumps came from realistic design-system examples, broader edit types
   and the model's own correct reasoning. Optimization adds a few points on top.
2. **Don't train the reasoning away.** No-think SFT disabled Gemma's thinking mode. Rejection-sampled reasoning SFT kept
   it and generalized better to unseen requests.
3. **RL works with an effect-based reward and prompts the model sometimes solves.** It added 4–8 points across Gemma 4 31B (`v14.1`–`v15`) and Caveling-2-Mini (`v16`).
   Text-match rewards and loose judges caused over-editing or gains that didn't transfer. RL can't teach prompts the
   model never solves without targeted curriculum or hints.
4. **Match Turn-2 visual review to the vision encoder's grounding strength.** Gemma 4 31B (`5.9%` ScreenSpot Pro) needed `--review-image-structural` gating so PNGs wouldn't perturb pure `set` token audits, whereas Caveling-2-Mini (`76.5%` ScreenSpot Pro) gained `+12.5` pts zero-shot and hit `1.000` `test` `multi_step` with always-on `--review-image`.
5. **Preserve native mixed-precision MoE layouts during LoRA + online RL.** Scoping LoRA to Caveling's `168` BF16 attention projections (`merge_inkling_native_safetensors` + in-place `vLLM` BF16 reload) retained the `19.5 GB` NVFP4+MXFP8 footprint and local runnability with zero quantization loss.
6. **Operational:**
   * Verify every HF Job gets past model loading (`patch_inkling_chunked_attention` prevents `O(Q * K)` FP32/INT64 attention spikes).
   * Lock a single checkpoint strictly on `heldout` + `dev` before running `--split test` once (`beta=0.0` multimodal GRPO consistently peaks around Step 10 before Step-20 drift).
   * Compare base models only on unbiased `eval_v3` / `eval_v2.2`, never on another model's `sometimes-solved` `heldout` slice.

### Next steps, in priority order (see [`NEXT_STEPS.md`](NEXT_STEPS.md))
1. **Close Caveling's `v3_system_audit` & `v3_pattern_copy` gap via targeted hard items (`scripts/write_hard_items.py`):** Caveling-2-Mini already beats 31B Gemma on `eval_v2.2` (`0.955` vs. `0.935`) and `v3_multi_step` (`1.000` vs. `0.812`), trailing only on component-vs-body `system_audit` (`0.222` vs. `0.889`) and exemplar `pattern_copy` (`0.444` vs. `0.667`).
2. **Verifier-routed `v16` (`19.5 GB`) → `v15` (`62 GB`) cascade & cross-model distillation:** Serve fast `19.5 GB` `mszarski/design-edit-caveling-v16` first and escalate/distill `system_audit` + `pattern_copy` traces (`168/176 = 0.955` combined `eval_v3` coverage).
3. **Two-Turn → Single-Pass Self-Distillation:** Fold verified `(Turn-1 prompt → Turn-2 composed patch)` pairs into 1-pass inference for sub-second local UI editing.
4. **Expand benchmark power & real-design transfer:** Grow `eval_v3` `test` from `88` to `250+` blind-reviewed items, build a Figma REST API / DOM → DSL importer for `150–400`-node real trees, and add a held-out human-written request split.
- **Not worth repeating:** more RL steps past Step 10–15 at `beta=0.0` on saturated pools, best-of-`N` majority voting, selection-biased cross-model `heldout` comparisons, or dequantizing NVFP4/MXFP8 MoEs into `53 GB` BF16 checkpoints.

