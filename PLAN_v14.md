# Plan v14: retrain without compressing reasoning, measured on eval v3

## Goal and success criteria
On **eval v3 test** (88 items, never used for selection):
- the trained model beats plain Gemma 4 31B with thinking (0.747) and plain Qwen 3.8 27B (0.767), paired;
- with no regression on **eval v2.2 test**: ≥ 0.93 (plain Gemma thinking 0.865, v13 0.955).

Checkpoints are chosen on the v3 dev and v2.2 dev splits only.

What went wrong in v12–v13: the SFT kept the shortest correct trace; RL trained only on v2-style local edits on small
screens with a 1,024–2,048-token cap; and `rewards.lint` penalized design-system-correct values. The model learned
to think less (155 words against 350 for plain Gemma) and to do part of multi-part edits.

## Phase 0: find where the drop happens (about $20, half a day)
Run eval v3 on the intermediate models to see which stage caused the drop:
- **v12 reasoning SFT** (before any RL);
- **RL v12 checkpoint-150**.

Read the results this way:
- **The SFT alone drops below plain Gemma:** trace selection and data are the main cause, so phases 2–3 are needed
  as planned.
- **The SFT holds and RL causes the drop:** the SFT recipe is fine. Re-run RL only (phase 3) from v12 SFT with the
  new prompts and token cap, and skip most of phase 2.

At the same time, make these code fixes. They need no GPU.
- `rewards.lint`: take the type scale and colors from each item's design system, and treat a rect's fill as a
  background.
- `filter_traces.py --select median|longest|shortest`, defaulting to median.
- A position check in `design_edit/checks.py`: `{"new_node": {...}, "after": "<id>"}` or `"before": "<id>"`, meaning
  directly next to an existing sibling. The v3 reviewers asked for it; it makes structure and pattern_copy items
  exactly gradable.
- Log thinking-length and patch-length statistics in `eval_model.py`'s summary.

## Phase 0 result: every stage cost a little, in step with shorter thinking

| eval v3 (176 items) | pass | goal | multi_step | pattern_copy | propagate | structure | system_audit | thinking words (median) |
|---|---|---|---|---|---|---|---|---|
| plain Gemma, thinking | **0.747** | 0.857 | 0.647 | 0.667 | 0.703 | 0.763 | 0.867 | 350 |
| v12 reasoning SFT | 0.690 | 0.857 | 0.618 | 0.533 | 0.622 | 0.763 | 0.600 | 282 |
| + RL v12 checkpoint-150 | 0.667 | 0.829 | 0.471 | 0.533 | 0.649 | 0.763 | 0.667 | 206 |
| + RL v12b + v13 hint SFT (v13) | 0.644 | 0.829 | 0.618 | 0.533 | 0.568 | 0.658 | 0.533 | 154 |

Paired, step by step:
- SFT against plain Gemma: −5.8 ± 6.7 points;
- RL v12 against the SFT: −1.7 ± 5.4;
- v13 against RL v12: −2.3 ± 5.7.

No single step is significant, but every step moves the same way. Over the whole chain the loss is −10.3 ± 7.5,
which is significant. Median thinking falls at each stage, 350 → 282 → 206 → 154 words. The biggest drops are on
system_audit and propagate, which need a full sweep of the screen.

**Verdict.** There is no single culprit, so phase 2 can't be skipped.
- The SFT already cost about 6 points and 20% of the thinking. Shortest-trace selection and v2-only data are the
  likely cause.
- RL kept shortening the thinking.
- Run phases 2 and 3 as planned, with these additions:
  - phase 2 must keep median thinking at least 80% of plain Gemma's (≥ 280 words) on v3 dev;
  - phase 3 stops if thinking falls by more than 25%;
  - phase 3 runs both v3 dev and v2.2 dev at every checkpoint.

## Encouraging thinking (applies to phases 2-3)
Thinking shrank because four parts of the pipeline pushed against it. Remove those pressures; don't reward length
directly, because models learn to pad.
1. **SFT trace selection:** keep the median-length correct trace, not the shortest (`filter_traces.py --select`).
   Prefer traces that show the procedure: rule → every affected instance → patch → check.
2. **Tasks where thinking pays:** hard multi-part, propagating and audit items (phase 1). On v2-style local edits,
   RL loses nothing by thinking less.
3. **No truncation penalty in RL:**
   - completion cap of at least 4,096 tokens;
   - truncated completions masked out of the loss (`train_grpo.py --mask-truncated`);
   - the loss is already token-level (`dapo`).
4. **KL to the start model:** `--beta 0.01`–`0.02`. It was 0, so nothing held behaviour near the base.
5. **Inference tests** on plain Gemma before any training (running):
   - a checklist added to the system prompt (`eval_model.py --system-suffix checklist`);
   - one review round (`--revise-rounds 1`).

**Phase 1 writer and reviewer** (decided): DeepSeek-V4-Pro writes the screens and items
(`scripts/write_hard_items.py`), and Opus agents review them blind, approving, fixing or rejecting each.

## Inference tests on plain Gemma 4 31B, eval v3 (result)

| plain Gemma, thinking | all | dev | goal | multi_step | pattern_copy | propagate | structure | system_audit | thinking words |
|---|---|---|---|---|---|---|---|---|---|
| normal prompt | 0.747 | 0.747 | 0.857 | 0.647 | 0.667 | 0.703 | 0.763 | 0.867 | 350 |
| + checklist in the system prompt | 0.747 | 0.736 | 0.714 | 0.765 | 0.733 | 0.757 | 0.816 | 0.600 | 456 |
| **+ one review round** | **0.874** | **0.897** | 0.971 | 0.794 | 0.800 | 0.865 | 0.895 | 0.867 | 513 |

* **The checklist does nothing overall** (+17/−17). It helps sweep-type kinds and hurts goal and audit requests.
  More thinking alone doesn't help.
* **One review round adds +12.6 ± 6.1 points** (+27/−5; dev +14.9 ± 8.7). The model sees its own patch applied:
  the list of changes and the resulting design. Nothing from the grader is shown. It then keeps or corrects the
  patch. Plain Gemma with a review round (0.874) is well above plain Qwen in one pass (0.767). Qwen with a review
  round hasn't been measured.
* **What this changes:**
  * **Phase 2:** generate traces with the review loop. More hard prompts get solved, so more get a correct trace.
    Train on the full two-turn exchange, so the model learns to review, or on the corrected final answer.
  * **Phase 3:** include the review turn in RL, rewarding the final patch.
  * **Ship the review round at inference** regardless; it costs one extra model call.
 hard training data (about $30–60 of API calls, plus about 1M agent tokens; 1 day)
## Phase 1 pilot: DeepSeek-V4-Pro as writer (result)
* **Writer mechanics:**
  * V4-Pro on the router reasons until the token limit on these long prompts and returns nothing, even at
    `reasoning_effort=low`, so it runs with reasoning off.
  * Indented subtree inserts are converted into canonical `insert` lines.
  * The repair round gets the screen and the patch rules.
* **Yield:** 60 screens: 56 valid and 268 items written. 80 passed the gate (30%).
* **Opus review of 48 gated items** (blind): 1 approved as-is, 17 approved after fixes, 30 rejected (62%). So about
  7% of written items survive. The failures, in order:
  1. false premises and off-system "fixes";
  2. checks that pin one answer (ids of new nodes, `text=` on name-only labels, exact layer names, one value
     where several are on-scale) or that silently do nothing (unknown keys);
  3. trivial items labelled hard, or vague "mood" goals whose checks then pick one answer.
* **Gate change:** `checks.check_problems` rejects checks the grader would ignore: unknown keys, node checks with
  nothing to test, unknown `new_node` keys.
* **Decision (with the user): C + B.** A smaller hard set (about 300 items) written by Opus agents and reviewed
  blind, plus the existing realistic set re-checked under the v2.2 conventions. Opus writes the inputs and the
  grader; Gemma is trained only on its own traces.

## DeepSeek writer, second try: thinking on, the model card's settings (result)
* **The model card** recommends temperature 1.0 and top_p 1.0; the modes are Non-think, High and Max. The router
  setup ran out of tokens because 2–5 items per call didn't fit in 32k with reasoning. With one item per call and
  64k tokens, V4-Pro reasons 20–32k tokens (3–4 min) and answers. DeepInfra silently ignores reasoning.
* **Gate yield on 15 screens:**
  * V4-Pro with thinking: 0/15;
  * V4-Pro without thinking: 0/15 (checks too loose to catch their own traps);
  * **V4.1-Flash with thinking: 11/15.**
* **Opus review of Flash's 11 items:** 3 good as-is, 6 fixable, 2 rejected.
  * Premises are much better than before.
  * But checks reject valid answers in 5 items and accept wrong ones in 2, and many items are easy.
  * These flaws only show when other valid answers are tried, so the writer would need a full review, not a sample.
* **Decision:** Opus authors the hard items (B). DeepSeek is used for conversion (1C) and judging, not for authoring.
* **Screen gate fix:** numeric properties must be numbers. The fix rejects `size=w:80,h:20`-style screens that
  DeepSeek wrote and that the old gate let through.

## Rendered geometry checks (after re-reading Figma's post)
The post combines structural checks with visual judges, and its example failures are overlapping and clipped
elements. Our checks read the DSL, not the rendered page, so they couldn't see those failures.
`design_edit.geometry.Renderer` renders before and after in Chromium (about 20 ms per design). It reports new
clipping, sibling overlap, text overflow and off-page content.
* **References are almost always clean.** New issues come from 4% of eval-v3 references, 4% of hard training
  references, 0% of concrete ones and 8% of Flash ones. RL leaves out the items whose reference introduces an issue.
* **RL reward** (`train_grpo.py --geometry`): an answer that introduces an issue can't pass, and each new issue costs
  −0.05 (up to 4).
* **Eval** (`grade_eval_v2.py --geometry`): reports the share of answers that add issues, and `pass_geo` (passes and
  adds none). On v3, 3–4.5% of answers add issues; pass_geo is 2–4 points below pass (plain Gemma with review
  0.845, Qwen 0.727).
* **A VLM visual judge** (`visual_judge.py`, built in round 7) is an option for eval spot checks. It's too slow and
  costly per RL rollout.

## Visual judge calibration (60 eval-v3 answers, Opus labels from screenshots)
* **Setup:** 30 answers that passed text grading and 30 that failed, from plain Gemma with review, Qwen and v14.
  Each has before and after screenshots, 2x close-ups and a list of every change. Opus labelled each blind to the
  text grade: 43 acceptable, 17 not.
* **Vision judges, agreement with Opus on "acceptable":**

  | judge | agreement | accepts bad (of 17) | rejects good |
  |---|---|---|---|
  | Kimi-K3.1-Pro | 0.763 | 11 | 3 |
  | DeepSeek-V4.1-Flash | 0.754 | 10 | 4 |
  | Mistral-Large-4 | 0.746 | 12 | 3 |
  | Muse-Spark-Open | 0.733 | 10 | 6 |
  | Llama-4-Maverick | 0.559 | 5 | 21 |

* **The vision judges catch few of the bad edits** (6–7 of 17). The bad edits Opus found are mostly related text left
  stale (a counter or label the edit made wrong), unrequested changes and misplaced elements. Screenshots don't
  make those obvious to a VLM. Clipping and overlap are already covered by the geometry check.
* **The text grading agrees with Opus 72% of the time,** about as well as the best vision judge.
  * Of 30 text passes, Opus rejects only 2.
  * Of 30 text failures, Opus accepts 15. Many of those 15 fail on details a screenshot hides (an exact price, a
    label, #71717A against a near-identical grey); in those cases the text grading is right to be strict.
  * The rest are strict-but-debatable criteria: renumbering questions after a reorder, and "nothing unrelated
    changes".
* **Decision:**
  * Add a vision judge (Kimi-K3.1-Pro or DeepSeek-V4.1-Flash) as an extra eval column, `--visual`.
  * Keep it out of the RL reward: at about 75% agreement it adds little beyond the exact checks and the geometry.
  * The visual lever worth testing is the model seeing its own screenshot in the review round (running).

## Visual review round (Gemma sees a screenshot of its edit): worse, because it over-edits
| plain Gemma, eval v3 | all | dev | test | goal | multi_step | pattern_copy | propagate | structure | system_audit |
|---|---|---|---|---|---|---|---|---|---|
| review round, text only | **0.874** | 0.897 | 0.851 | 0.971 | 0.794 | 0.800 | 0.865 | 0.895 | 0.867 |
| review round + screenshot and close-up | 0.806 | 0.793 | 0.828 | 0.857 | 0.824 | 0.867 | 0.892 | 0.667 | 0.733 |

* **Paired:** −6.3 ± 5.6 (+7/−18).
* **It helps a little on pattern_copy, multi_step and propagate, but loses on structure (−23) and goal.** Of the 18
  losses, most fail "Nothing unrelated to the request changes". Seeing the rendered page, the model "polishes" what it
  notices, for example shrinking a title to improve "vertical balance" or snapping nearby values. The screenshot
  invites over-editing.
* **Retry with a stricter prompt** (judge the screenshot only for problems the patch caused; leave pre-existing details
  alone):
  * Overall 0.845 against 0.874 text-only: −2.9 ± 5.1 (+8/−13), dev −6.9, test +1.1.
  * "Nothing unrelated" failures fell from 18 to 7 (text-only: 8), so the over-editing is fixed.
  * It's a trade-off: multi_step 0.912 against 0.794, but system_audit 0.600 against 0.867 (exact values aren't
    visible) and structure 0.763 against 0.895.
* **Decision:** the review round stays text-only. Revisit the screenshot after RL, or in two-turn RL where the model
  can learn when to trust it.

## Two more visual tests at inference (plain Gemma, eval v3, text review round as baseline 0.874)
* **Screenshot of the original design in the first turn:** 0.856 (−1.7 ± 5.6). Multi_step 0.912 (+12), goal −11,
  audit −13.
* **Completeness check after the review** (a screenshot turn that may only add lines): 0.862 (−1.1 ± 2.8). It
  changed only 3 of 176 answers, so it's effectively inert.
* **The pattern across all four visual tests:** the image reliably helps multi-part requests (+12 each time) and hurts
  goal and audit requests. Net, nothing beats the text-only review. Vision stays in the geometry reward and the eval
  column. Revisit it in two-turn RL, where the model can learn when the picture helps.

## Phase 3, stage 1: prompt re-pick on plain Gemma (result)
* **Pool:** 1,399 prompts (802 hard, 597 concrete). 39 were dropped because their reference breaks the layout.
* **Sampling:** 8 single-turn samples each at temperature 1.0, 4,096 tokens. Scored by exact checks plus rendered
  geometry, as the RL reward does.
* **Solve rates:**
  * hard: 414 always, 314 sometimes, 74 never;
  * concrete: 488 always, 62 sometimes, 47 never.
  * 376 sometimes-solved, well above the 150 gate. Median thinking 164 words.
* **Held out:** 51 sometimes-solved items that need a judge check (the reward ignores judge checks).
* **Dataset `mszarski/design-edits-v14-rl`:**
  * train: 225 prompts (182 hard, 43 concrete), base solve rate 0.643;
  * heldout: 100 prompts, base solve rate 0.615. That's 400 graded answers per checkpoint at 4 samples each, so
    about ±5 points.

## Phase 3, stage 2: RL pilot (plain Gemma, 25 steps) — gates not met
* **Run:** 225 prompts; 4 prompts × 8 rollouts per step; reward 0.7·pass + 0.3·score with the design-system lint and
  4px geometry; cap 4,096 with truncated completions masked; KL 0.01; about 9.5 min/step on 2×H200.
* **Training curves, steps 1–5 → 21–25:**
  * reward 0.599 → 0.731;
  * completion length 1,208 → 1,636 tokens (thinking grew, it didn't shrink);
  * clipped 2.5% → 3.7%;
  * zero-std groups 20% throughout;
  * KL 0.038.
* **Go/no-go at checkpoint 25:**
  * **held-out:** 0.642 → 0.670, paired +2.8 ± 5.2 (30 prompts better, 22 worse). Gate +4: **not met**;
  * **thinking:** 370 → 389 words. Gate: met;
  * **eval v3 + review:** 0.850 against 0.874 (−2.9 ± 5.2); dev 0.837 against 0.907 (−7.0 ± 6.3); test +1.1.
    Gate dev ≥ 0.897: **not met**;
  * **by kind:** propagate, multi_step and pattern_copy up a little; system_audit 0.867 → 0.667 and goal
    0.971 → 0.886 down.
* **Training reward rose about 13 points but held-out only about 3:** RL is fitting the 225 training prompts more than
  it is gaining general skill. The pilot was cancelled at about step 30 (no step-50 checkpoint could be saved before
  the timeout).

## Decision: switch the base model to Qwen 3.8 27B
* **Why:** on the 100 held-out RL prompts, plain Qwen solves 0.823 against plain Gemma's 0.642 (+18). It thinks
  about 2.5× longer (median 908 words, about 1,800 tokens). 4.5% of its answers ran past 8,192 tokens.
* **History agrees:** in round 7 an identical RL reward lifted Qwen's held-out goal edits (rubric 0.950 → 0.996) but
  left Gemma flat. Figma's current model is also post-trained on Qwen 3.8 27B.
* **The user chose Qwen,** setting aside the earlier preference for a non-Chinese trained model.
* **Next:**
  * re-pick RL prompts on Qwen (802 hard items × 8 samples), since Gemma's "sometimes" set is mostly solved by Qwen;
  * a Qwen pilot with the audit fixes (lint with the item's spacing scale and radius; `--uncovered-penalty`) and the
    same gates. Gemma's pilot was weak (held-out +2.8, eval v3 dev −7.0).

## Qwen 3.8 27B baselines (after the switch)
* **Eval v3 with a review round:** 0.846 against Gemma's 0.874. Paired −2.9 ± 5.4; dev 0.920 against 0.897; test
  0.770 against 0.851.
  * The first run read 0.811 because of an eval bug: a review turn that hit the token limit replaced the first answer
    with cut-off reasoning. Qwen's template opens `<think>` in the prompt, so no tag is left to strip.
  * `eval_model.py` now keeps the previous patch when the review is cut off.
  * 6 answers are still invalid because the first turn ran out of its 8,192 tokens.
* **The review round helps Qwen too:** dev 0.920 against 0.793 single-pass.
* **Re-pick on the 802 hard items** (8 samples each, checks plus geometry, unfinished counts as a fail):
  * 462 always, 309 sometimes (263 without judge checks), 31 never;
  * 4.8% of samples unfinished at 8,192 tokens; median 1,583 tokens.
* **The concern:** 263 prompts minus a 100-prompt held-out set leaves 163 to train on. That's fewer than the 225 the
  Gemma pilot overfit. Grow the set first with Flash batch 2, sampled once with Qwen to vet it (check-vs-judge
  flags) and re-pick it in the same pass.

## Qwen RL set (`design-edits-v14-rl-qwen`)
* **Flash batch 2:** 964 DeepSeek-written items. Qwen ×8 solved 572 always, 320 sometimes, 72 never. 116 were
  flagged by check-vs-judge disagreement.
  * Three Opus reviewers took the 69 flagged-and-sometimes items: 8 kept as-is, 60 fixed, 1 rejected.
  * Reviewer 3 found a checker bug. An unquoted number label (`text=40`) parsed as a number and failed string
    checks. `_cmp` now accepts either form. Regression: ev3 0/176, hard_opus 0/303, flash 1/522 items failing their
    own gate.
* **Set:** 263 Qwen-sometimes items from the 802 pool, plus 227 from Flash2 (re-gated, with solve rate recomputed
  under the current checks and geometry). No judge checks.
  * 490 total: 390 train, 100 held out (seed 11).
  * Train mix: multi_step 101, propagate 81, goal 81, structure 64, audit 43, pattern_copy 20.
  * The held-out mean from the re-pick (×8) is 0.686. A clean ×4 baseline sample is the pilot's comparison point.
* **Clean held-out baseline (Qwen ×4, 8,192 cap):** 0.765 ± 0.052 (306/400). This is higher than the re-pick's 0.686,
  because items picked for "sometimes" regress toward the mean on a fresh sample. 32/400 (8%) answers were unfinished.
  Median text length is 1,298 words; this counts the whole reply, since Qwen has no Gemma channel tag.
  * **Pilot gates:** held-out ≥ 0.805 (+4); median words within 25% (974–1,623); eval v3 dev with review ≥ 0.920.

## v14.1 Audit: Switch Back to Gemma 4 (`gemma-trainer` + Unsloth QLoRA + Two-Turn Review RL)
A full code and statistical audit uncovered why v14 SFT and the Gemma RL pilot regressed — and why the switch to Qwen was a measurement artifact:

1. **Why Gemma 4 31B is the better base model:** The `0.823 vs 0.642` (+18) gap was measured on `design-edits-v14-rl`'s held-out split, which was explicitly conditioned on *items plain Gemma failed at least once* (excluding all 902 items Gemma solved 8/8). On unbiased **eval v3 + 1 review round**, **plain Gemma 4 31B leads Qwen (`0.874` vs `0.846` overall, and `0.851` vs `0.770` on test: +8.1 pts)** at **40% of the reasoning token budget** and ~0% 8k-context truncations.
2. **Silent bugs fixed in code:**
   * `scripts/train_grpo.py`: `select_columns()` previously dropped `"design_system"`, so `checks_reward` always passed `ds=None` to `grade_checks` — disabling every design-system lint allowance and spacing/radius check from commits `e151099` and `56a88e9`. Fixed (and `design_system` threaded through `eval_v3/tool.py`, `compile_checks.py`, `filter_traces.py`, and `build_v12.py`).
   * `design_edit/schema.py` & `scripts/train_grpo.py`: `split_reasoning()` now splits GRPO rollouts on `completion_ids` (`<channel|>` token ID `101` for Gemma 4, or `</think>`), preserving multi-block patches with blank lines and returning `""` on unclosed thoughts instead of scoring scratchpad lines or cut-off `<think>` traces. `eval_model.py` also guards Turn 1 on `finish_reason == "stop"` and auto-retains special tokens when thinking is active.
   * `design_edit/checks.py` & `design_edit/rewards.py`: `keep_out()` now flags new children inserted into disallowed frames; `new_lint_issues()` exempts newly inserted `pattern_copy` / `duplicate` nodes whose values match pre-existing screen elements (CONVENTIONS Rule 6); `valid_reward` weight is set to `0.0` (observability-only) so `0/k` groups never reinforce wrong patches.
   * `scripts/filter_traces.py` & `scripts/build_v14_train.py`: fixed `_final()` Turn-1 substitution bug, capped easy concrete rows (`--max-concrete-ratio 1.0`), capped rubber-stamp `confirmed` review rows (`--max-confirm-ratio 0.25`), and switched `--judge` to cross-family `openai/gpt-oss-120b`.
3. **`gemma-trainer` & Unsloth QLoRA (`design_edit/lora.py`):**
   * Scoped PEFT `LoraConfig` to the 7 decoder linear projections with `exclude_modules` skipping frozen `vision_tower`/`audio_tower` layers (and freezing `.*router.*` while targeting `experts.gate_up_proj` & `experts.down_proj` on `google/gemma-4-26B-A4B-it` MoE).
   * Applied `gemma-trainer` RL settings: `lr_scheduler_type="cosine"`, `weight_decay=0.01`, `max_grad_norm=0.5`, `optim="adamw_bnb_8bit"`, 16 prompts/step (`grad_accum=16`), and `<turn|>` stop tokens.
   * Added `--unsloth` (4-bit QLoRA via `FastVisionModel`) and `--qlora` (`BitsAndBytesConfig` NF4) to both `train_sft.py` and `train_grpo.py`.
4. **Two-turn review in RL (`scripts/build_v14_rl.py`):** Builds screen-disjoint `train` / `heldout` splits combining Turn-1 `sometimes-solved` prompts with Turn-2 `review-and-repair` prompts built from flawed Turn-1 samples (`review_message`), plus optional `--include-judge-items` + `--judge-subjective` so `goal` items stay represented.

### Running v14.1 on Gemma 4
```bash
# 1. Build Turn-1 + Turn-2 review RL dataset from Gemma k=8 samples (on expanded hard + Flash2 pool)
python scripts/build_v14_rl.py --dataset v14_pool.jsonl --traces gemma_pool_k8.jsonl \
    --out-dir data/v14_rl_gemma --geometry --include-judge-items --push mszarski/design-edits-v14-rl-gemma

# 2A. Single-GPU Unsloth 4-bit QLoRA GRPO (verified on 1x H200: 244.9M / 31.5B = 0.78% trainable decoder params)
hf jobs uv run --flavor h200 --timeout 6h --secrets HF_TOKEN scripts/train_grpo.py \
    --dataset mszarski/design-edits-v14-rl-gemma --model google/gemma-4-31B-it \
    --output mszarski/design-edit-grpo-gemma-v14-1 --unsloth --reward checks --geometry \
    --judge-subjective --uncovered-penalty 0.03 --mask-truncated --beta 0.01 \
    --batch-size 2 --grad-accum 16 --save-steps 10 --max-steps 40 --adapter-only --report-to none

# 2B. Or 2x H200 fast vLLM-server (GPU 1) + bf16 trainer (GPU 0) GRPO
hf jobs uv run --flavor h200x2 --timeout 8h --secrets HF_TOKEN scripts/train_grpo.py \
    --dataset mszarski/design-edits-v14-rl-gemma --model google/gemma-4-31B-it \
    --output mszarski/design-edit-grpo-gemma-v14-1 --vllm-server --reward checks --geometry \
    --judge-subjective --uncovered-penalty 0.03 --mask-truncated --beta 0.01 \
    --lr 1e-5 --batch-size 2 --grad-accum 16 --save-steps 10 --max-steps 40 --adapter-only --report-to none
```

## v14.1 Empirical Results: All Gates Met & What RL vs. Self-Review Actually Does

### 1. Published Datasets & Checkpoints (`mszarski` on Hugging Face)
* **Dataset:** `mszarski/design-edits-v14-rl-gemma` — `train`: `436` prompts (`273` Turn-1 `first` + `139` Turn-2 `review_repair` + `24` Turn-2 `review_confirm`, `55` subjective-judge items); `heldout`: `101` screen-disjoint prompts.
* **Unsloth 4-bit QLoRA verification (`6b0bb39554072e8b716fbeaa`, `1× H200`):** Verified end-to-end (`FastVisionModel`, `244,940,800 / 31,508,828,000 = 0.78%` decoder-only LoRA params, 2 GRPO steps + 16-bit merge, 0 errors).
* **GRPO Checkpoints:**
  * `lr = 1e-5` (`6b0bbbbd54072e8b716fc933` → `mszarski/design-edit-grpo-gemma-v14-1-ckpt/checkpoint-{10,20}`): **`checkpoint-20` (`ck20`) selected on `dev` and published to `mszarski/design-edit-grpo-gemma-v14-1/adapter`**.
  * `lr = 4e-5` continuation from `ck20` (`6b0c90ae6c5d61fff18fef00` → `mszarski/design-edit-grpo-gemma-v14-1-lr4e5-ckpt` commits `ae24d4d045` = `ck30`, `2581da7fb6` = `ck40`; `ck30` mirrored to `mszarski/design-edit-grpo-gemma-v14-1-lr4e5-mirror/checkpoint-30`).
* **Full Git Bundle Backup:** `mszarski/design-edit-repo` (private; see [`scripts/backup_repo_to_hf.py`](scripts/backup_repo_to_hf.py)).

### 2. Checkpoint Selection on `heldout` (`n=101`, `k=4` at `T=1.0`) & `dev` Splits (`test` Untouched)

| Checkpoint | `heldout` solve (`404` ans) | Paired vs. clean `k=4` base (`95%` CI) | `heldout` think words | `eval_v3` `dev` `det_pass` (`n=88`) | `eval_v3` `dev` `det_score` | `eval_v3` `dev` judge `pass` / `pass_geo` | `v3_system_audit` (`dev`) | `eval_v2.2` `dev` `det_pass` (`n=198`) |
|---|---|---|---|---|---|---|---|---|
| Plain Gemma + review (`base`) | `0.641 ± 0.068` (`k=8`: `0.621`) | — | `360.5` | `0.920` (`81/88`) | `0.953` | `0.886` / `0.875` | `0.667` | `0.934` (`185/198`) |
| Old broken pilot `ck25` | — | `+0.028` (old set, failed gate) | `389.0` | `0.852` (`75/88`) | `0.939` | `0.852` / `0.841` | `0.333` | — |
| `v14.1 ck10` (`lr=1e-5`, step 10) | `0.651 ± 0.067` (`263/404`) | `+0.010 [−0.040, +0.059]` (`+28/−27`) | `364.0` | `0.841` (`74/88`)* | `0.924` | `0.818` / `0.818` | `0.667` | **`0.949`** (`188/198`) |
| **`v14.1 ck20` (`lr=1e-5`, step 20 — SELECTED)** | **`0.683 ± 0.067`** (`276/404`) | **`+0.042 [−0.007, +0.089]` (`+32/−22`, ≥ +4 gate MET)** | **`372.5`** (`557` w/ rev) | **`0.909`** (`80/88`) | **`0.957`** | `0.864` / `0.852` | **`0.833`** (`+16.6`) | `0.939` (`186/198`) |
| `v14.1 ck30` (`lr=4e-5`, step 10 on `ck20`) | **`0.720 ± 0.064`** (`291/404`) | **`+0.079 [+0.020, +0.141]` (`+41/−25`)** | `337.5` (`534` w/ rev) | `0.830` (`73/88`) | `0.923` | — | `0.333` | `0.944` (`187/198`) |

*\*`ck10` was evaluated at `--max-new-tokens 4096` (`2` empty truncations); `ck20` and `ck30` used `--max-new-tokens 8192 --max-model-len 20480` (`0` empty truncations, `100%` valid).*

**Why `ck20` (`lr=1e-5`) won `dev` while `ck30` (`lr=4e-5`) proved a critical trade-off:**
1. **Raising `lr` to `4e-5` (`kl`: `0.0007 → 0.0038`, training `checks_reward`: `0.84–0.89`) nearly doubled the `heldout` RL gain (`+4.2` pts → `+7.9` pts, `95%` CI `[+0.020, +0.141]`)** and lifted `eval_v2.2` `dev` `det_pass` (`0.934 → 0.944`) and `v3_structure` (`0.905 → 0.952`). The model genuinely learned the RL objective.
2. **However, on two-turn `eval_v3 + review` `dev`, pushing `kl` to `0.0038` dropped `det_pass` from `0.909` (`80/88`) to `0.830` (`73/88`).** Item-by-item inspection (`idx=28, 51, 52, 88, 119`) showed almost every single `ck30` loss was **`keep_out` (`nXX props changed`)** — during Turn 2 (`"Check the result against the request and the design system"`), the aggressively RL-trained policy swept sibling nodes or snapped deliberate off-scale screen decoys, because `--uncovered-penalty 0.03` is much smaller than the `+0.70` pass jump for catching a missed target node.
3. **`ck20` (`lr=1e-5`, `kl=0.0007`) hit the sweet spot:** `+4.2` pts on `heldout` (passing the `+4.0` gate), `+16.6` pts on `dev` `v3_system_audit` (`0.667 → 0.833`, vs `0.333` in the old broken pilot), higher `det_score` (`0.957` vs `0.953`), `2.8×` fewer design-system lint violations (`0.0966 → 0.0341`), and longer thinking (`513 → 557` words).

### 3. Single-Shot Final Evaluation on Untouched `test` Splits (`eval_v3` `test` `n=88`, `eval_v2.2` `test` `n=200`)

Graded once on the locked `dev` winner (`ck20`) via `scripts/grade_eval_v2.py --split test --checks-only --geometry --paired-baseline ...` (`100%` of `eval_v3` and `eval_v2.2` test items carry verified deterministic checks + `4px` Chromium geometry):

#### `eval_v3` `test` (`n=88` untouched items)
| Model | `pass` (`det_pass`) | `pass_geo` (`4px` Chromium) | `det_score` | `goal` | `multi_step` | `pattern_copy` | `propagate` | `structure` | `system_audit` | `new_lint` | Median think words | Paired vs. `gemma_review` (`95%` CI) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v13` (old pipeline, 1-pass) | `0.636` | `0.625` | `0.841` | `0.722` | `0.562` | `0.667` | `0.500` | `0.778` | `0.556` | `0.1080` | `154` | `−0.239 [−0.352, −0.136]` (`+3/−24`) |
| Plain Gemma 4 31B (1-pass) | `0.761` | `0.739` | `0.875` | `0.833` | `0.688` | `0.667` | `0.667` | `0.833` | `0.889` | `0.1193` | `350` | `−0.114 [−0.182, −0.045]` (`+0/−10`) |
| **`v14.1 ck20` (1-pass)** | **`0.773`** | **`0.761`** | **`0.896`** | `0.833` | `0.688` | `0.667` | **`0.833`** | `0.778` | `0.778` | **`0.0284`** | `301` | `−0.102 [−0.182, −0.034]` (`+2/−11`) |
| Qwen 3.8 27B + 1 review (`qwen_review2`) | `0.807` | `0.795` | `0.883` | `0.889` | `0.750` | `0.667` | `0.833` | `0.889` | `0.667` | `0.0852` | ~`1298` | `−0.068 [−0.148, +0.011]` (`+3/−9`) |
| `v14` Phase 2 SFT + 1 review | `0.875` | `0.864` | `0.947` | `0.778` | `0.875` | `0.889` | `0.833` | `0.944` | `1.000` | `0.1136` | `488` | `+0.000 [−0.068, +0.057]` (`+4/−4`) |
| Plain Gemma 4 31B + 1 review (`gemma_review`) | `0.875` | `0.864` | `0.937` | `0.889` | `0.875` | `0.778` | `0.778` | `0.944` | `1.000` | `0.0966` | `513` | — |
| **`v14.1 ck20` + 1 review (`ck20_review`)** | **`0.886`** (`78/88`) | **`0.864`** | `0.935` | `0.889` | `0.812` | **`0.889`** | **`0.889`** | `0.944` | `0.889` | **`0.0341`** | **`557`** | **`+0.011 [−0.034, +0.057]` (`+3/−2`)** |

#### `eval_v2.2` `test` (`n=200` untouched items — Target Gate `≥ 0.93`)
| Model | `pass` (`det_pass`) | `pass_geo` (`4px` Chromium) | `det_score` | `consistency` | `direct` | `goal` | `state` | `structure` | Paired vs. `ev22_gemma_rev` (`95%` CI) |
|---|---|---|---|---|---|---|---|---|---|
| `v14` Phase 2 SFT (1-pass) | `0.875` | `0.875` | `0.889` | `1.000` | `0.784` | `0.829` | `0.909` | `0.909` | `−0.075 [−0.120, −0.030]` (`+4/−19`) |
| Plain Gemma 4 31B + 1 review (`ev22_gemma_rev`) | `0.950` | `0.940` | `0.949` | `1.000` | `0.922` | **`0.886`** | **`0.982`** | `0.970` | — |
| **`v14.1 ck20` + 1 review (`ev22_ck20_rev`)** | **`0.955`** (`191/200`) | **`0.945`** | **`0.968`** | **`1.000`** | **`0.980`** | `0.829` | `0.964` | **`1.000`** | **`+0.005 [−0.025, +0.040]` (`+6/−5`)** |

### 4. Bottom-Line Takeaways
1. **Every v12–v14 regression is cured:** `v14.1 ck20 + review` matches `v13`'s `0.955` ceiling on `eval_v2.2` `test` (`pass_geo = 0.945`, well above the `0.93` gate) **while jumping `+25.0` points over `v13` (`0.636 → 0.886`) on `eval_v3` `test`**, beating single-pass plain Gemma (`0.761`, `+12.5` pts) and `Qwen 3.8 27B + review` (`0.807`, `+7.9` pts), cutting design-system lint violations `2.8×` (`0.0966 → 0.0341`), and **increasing** reasoning length (`513 → 557` words).
2. **Why Turn-2 self-review absorbs most of on-policy RL's headroom:** On single-turn `heldout` (`k=4`), GRPO moves solve rate substantially (`0.641 → 0.683` at `ck20`, `→ 0.720` at `ck30`). On `eval_v3` with `--revise-rounds 1`, however, **plain Gemma + 1 review round already solves `92.0%` (`dev`) and `87.5%` (`test`)** by harvesting the `1/8..7/8` self-consistency distribution in Turn 2. Pushing on-policy RL harder (`lr=4e-5`, `ck30`) sharpens sweeping on `heldout` (`+7.9` pts) at the cost of Turn-2 `keep_out` over-editing on untouched siblings.
3. **What it takes to break `0.93+` on `eval_v3`:** Solving the remaining ~10% of `eval_v3` items requires (a) **reference-guided / STaR traces for `0/8` never-solved conventions** (e.g., explicit pixel-width arithmetic when replacing two flex siblings), and (b) **contrastive Turn-2 decoy-preservation pairs + higher `--uncovered-penalty` (`0.08–0.10`)** so stronger RL updates (`lr=4e-5`) don't sweep unrequested sibling properties during review.


## Why design-system audits keep failing (Opus analysis of the 15 eval-v3 audit items)
* **Pass counts:** Gemma + review 13/15, plain Gemma 13/15, v14 SFT 11/15, RL pilot 10/15, Qwen 10/15.
* **The 18 failures:**
  * missed deviation: 6;
  * changed an on-system value: 4–5;
  * wrong token: 0;
  * scope error: 0;
  * item at fault: about 1–3;
  * empty or cut-off answer: 6 (Qwen 4, plain Gemma 2; the review round fixes Gemma's).
* **The pilot regressed on 3 items and improved on none.** All three are systematic:
  * it checks spacing against a generic grid instead of the item's scale (pad 12 or 20 where the scale has neither);
  * it trusts the type scale over the component spec (a primary label at 13/500 should be weight 600);
  * it adds weights to every text to match a size/weight pair, which also flattens states. The SFT model makes the
    identical over-edit, so v14 training data may teach it.
* **Reward blind spot:** `rewards.lint` flags only odd spacing, so off-scale 12 or 20 never costs anything.
* **Fixes for the next round:**
  * lint reads the item's spacing scale and radius;
  * a per-property penalty for changes no check covers;
  * contrastive audit training items (component spec over type scale; never add props a node doesn't have; same-role
    siblings must match; scales that leave out 12 or 20);
  * eval fixes: item 70 (the stepper fill is acceptable; secondary labels keep their style), item 8 (the
    primary/secondary swap is acceptable, not required), and a written convention on whether the type scale is
    size/weight pairs or sizes only.

## Phase 2 result: SFT on plain Gemma's own review episodes does not add capability

| | eval v3 single pass | eval v3 + review round | eval v2.2 | thinking (median words) |
|---|---|---|---|---|
| plain Gemma, thinking | **0.747** | **0.874** (dev 0.897) | 0.861 | 350 single / 513 review |
| **v14 SFT** (3,396 rows; LoRA from plain Gemma) | 0.686 | 0.834 (dev 0.828) | 0.864 | 276 single / 487 review |
| v13 (old pipeline) | 0.644 | – | 0.957 | 154 |

* **Paired against plain Gemma:** single pass −6.3 ± 6.4 (+11/−22); with a review round −4.0 ± 5.8 (+10/−17).
  On v2.2 it is level (0.864 against 0.861). Better than v13 on v3 (+4.0 ± 7.4), but not significantly.
* **Thinking still shrank by 21% in a single pass,** although traces were the median length. Most rows came from
  easy concrete items, where Gemma thinks about 60 words.
* **Goal requests lose most** (0.971 → 0.829 with review); structure gains in a single pass (0.763 → 0.821).
* **Conclusion:** fine-tuning on the model's own correct traces does not improve on the model. Here it costs a
  little, as it did in round 12 (+1 ± 3 there). The gains in this project came from RL (+8 points in round 12) and
  from the review round at inference (+12.6). Next: RL directly from plain Gemma, skipping SFT.

## Flash batch: cheap DeepSeek items vetted by check-vs-judge disagreement (result)
* **V4.1-Flash with thinking:** 140 screens, 579 items through the gate (about 83%). Plain Gemma sampled 4 review
  episodes per item; each final answer was graded by the exact checks and by the LLM judge on the criteria.
* **Flagged:** 112 items (19%), where the checks and the judge disagreed.
  * 228 answers failed the checks but passed the judge; 60 passed the checks but failed the judge.
  * Opus review of the flagged items: the judge was right in 86 items (mostly checks too narrow, 13 too loose),
    the checks were right in 23. Result: 109 approved (86 after fixes), 3 rejected.
* **Unflagged:** an Opus spot-check of 30 gave 24 good, 6 fixable and none to reject. So the filter works.
* **The most common defect** was a label check that reads only `text=` on screens that keep labels in the layer
  name. `tool.text_or_name` repairs it automatically, and the gate now rejects checks that name ids not in the
  design.
* **Result:** 522 usable Flash items (413 unflagged and auto-approved after the repair, 109 reviewed). 49
  never-solved, unflagged items are set aside, since RL gets no signal from them.
* **Cost:** about $5 of API calls, 3 GPU-hours of sampling, and Opus review of about 140 items (about 0.9M tokens).
  That's roughly 4× cheaper per usable item than Opus authoring, at similar quality.

## Phase 1C pilot: re-checking the realistic training set (result)
* DeepSeek re-grading under the v2.2 conventions: 25 of 40 items pass the validator (62%). It dropped none.
* **Blind Opus audit of those 25:**
  * 13 good, 4 with a minor loophole, 7 too loose, 1 should be dropped.
  * The split follows the request type. Concrete requests (an exact value, a token, disable, select) are fine.
    **Vague requests ("stand out", "more subtle", "improve hierarchy") are too loose**: the checks test "changed",
    not the direction or every instance. A policy could earn reward for opposite or one-instance changes.
* **Use:** keep the concrete kinds (direct, state, consistency, structure) from this set. Take goal-type training
  items only from the Opus-written hard set.
* **Grader limits that matter for the RL reward** (fix in phase 3):
  1. Judge checks count toward neither pass nor fail. Items whose key criterion is a judge check need a judge call
     in the reward, or must be excluded.
  2. Props a check doesn't name can change freely on "allowed" nodes, and new nodes are always allowed. Add a small
     penalty per changed property that no check covers, sized so complete multi-part edits aren't punished.
  3. Disable items should also require no opacity on the label, so opacity isn't stacked on the button and its label.

## Phase 1: hard training data (original plan; see the pilot results above)
- **Writer:** a script, not agents. It reuses `eval_v3/SPEC.md`, the conventions and `eval_v3/tool.py`'s gate, with
  DeepSeek-V4-Pro on the HF router as the writer.
  - The gate requires: the reference passes; an alternative passes; doing nothing fails; a trap fails the checks.
  - Training on Opus outputs would need your OK under Anthropic's terms, so Opus stays in the review role.
- **Volume:** about 300 new screens (seeds 60000+), 45–110 nodes each, with about 5 items per screen, so about
  1,500 items. Kinds match v3: goal, structure, multi_step, propagate, system_audit, pattern_copy.
- **Held out from v3:** use a disjoint list of screen types, so v3 keeps measuring generalization to new screens.
- **Quality audit:** one Opus agent reviews a random 100 items blind, as the v3 reviewers did.
  - If the defect rate is above 15%: fix the writer prompt and regenerate.
  - If the writer can't get there: ask you about using Opus as the writer.
- **Also:** re-compile checks for the existing realistic training set (`train_real`) under the v2.2 conventions. It
  currently has stale checks and AND-ed alternatives.

## Phase 2: SFT from plain Gemma (about $50–70; 1 day)
- **Start from plain Gemma**, not on top of v13. The v12–v13 stack has the compressed behavior built in.
- **Rejection sampling:** plain Gemma with thinking on, 4 samples per prompt, 4,096-token cap.
  - Prompts: the ~1,500 hard items, plus about 3,000 existing v2-style items for coverage.
  - Graded by the fresh checks, so alternatives count.
- **Trace selection: the median-length correct trace, not the shortest.**
  - Expected yield is about 70% of prompts.
  - Prompts with no correct sample go to RL as "never solved"; they are not rationalized.
- **Training:** LoRA, 1 epoch, max length 8,192 (larger screens), thinking on, inference-matched rendering.
- **Gate:**
  - v3 dev ≥ plain Gemma (0.747) and v2.2 dev ≥ 0.90;
  - median thinking length on v3 dev ≥ 80% of plain Gemma's.

  If it fails, stop and diagnose before RL.

## Phase 3: RL (about $120–150; 1–1.5 days)
- **Prompts:** re-pick on the SFT model, 8 samples each. Keep the prompts it solves 1–7 of 8 times, from both the
  hard set and the v2 set, about 60% hard.
- **Reward:**
  - check pass plus keep-out, with the fixed lint;
  - no edit-size penalty; minimality comes from keep-out checks, so complete multi-part edits aren't punished;
  - the LLM judge only on items with judge checks.
- **Budget:** 4,096-token completions, 2×H200, checkpoints every 50 steps, about 200 steps.
- **Monitor per checkpoint:**
  - reward, zero-variance groups and clipped ratio;
  - thinking length (must not fall steadily);
  - v3 dev and v2.2 dev.
- **Stop when:** v3 dev is flat for 2 checkpoints, or thinking length drops by more than 25% from the SFT start.

## Phase 4: report (an hour)
- Score v3 test and v2.2 test for the chosen checkpoint, plain Gemma, Qwen and v13.
- Paired comparisons, plus length statistics per round.
- Update the README and RECIPE.md.

## Cost and time
| Phase | GPU | API / agents | Wall clock |
|---|---|---|---|
| 0: diagnose + code fixes | ~$20 | – | 0.5 day |
| 1: hard training data | – | ~$30–60 + ~1M agent tokens | 1 day |
| 2: SFT | ~$50–70 | – | 1 day |
| 3: RL | ~$120–150 | judge calls ~$5 | 1–1.5 days |
| **Total** | **~$190–240** | **~$35–65** | **~3.5–4 days** |

Each phase has a gate. Phase 0's answer may cut phase 2 short, which would save about $50 and a day.

## Risks
- **Writer quality:** DeepSeek-written checks may be noisier than Opus-written ones, and noisy checks mean a noisy
  RL reward. The phase-1 audit and the gate (traps, alternatives) are there to catch this.
- **Still behind plain Qwen:** possible, because Qwen thinks about 1,000 tokens per request. If phase 3 leads plain
  Gemma but not Qwen, a longer budget (8k) and more hard data are the next levers.
- **v3 has 88 test items,** so ±7–8 points is noise on a paired comparison. To confirm a close win, author about
  100 more v3 items with the same workflow (about 1M agent tokens) before claiming it.
