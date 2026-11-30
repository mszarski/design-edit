# Agent Instructions (`design_edit`)

Before modifying training scripts, rewards, checks, or datasets in this repository, read:

1. **[`PIPELINE.md`](PIPELINE.md)** — Complete end-to-end architecture, schemas, exact CLI runbook from scratch, and the 12-item post-mortem of bugs and statistical traps from rounds v1–v14.
2. **[`eval_v3/CONVENTIONS.md`](eval_v3/CONVENTIONS.md)** & **[`eval_v3/SPEC.md`](eval_v3/SPEC.md)** — Grading rules and hard-item specification.
3. **[`RECIPE.md`](RECIPE.md)** — Domain-general design principles.
4. **[`NEXT_STEPS.md`](NEXT_STEPS.md)** — Prioritized post-`v14.1` (`v15`) roadmap, reward/data levers, and go/no-go gates.

## Non-Negotiable Guardrails

- **Run `pytest tests/ -q` after every code change** to `design_edit/`, `scripts/`, or `eval_v3/`.
- **Never drop `"design_system"` when filtering dataset columns** (`train_grpo.py`, `filter_traces.py`, `tool.py`, `compile_checks.py`). Calling `grade_checks` or `lint` with `ds=None` silently disables spacing/radius scale checks and falsely penalizes on-system sizes (`13`, `15`, `28`, `32`) and disabled text colors.
- **Never split reasoning outputs with ad-hoc line regexes.** Always use `design_edit.schema.split_reasoning()` (passing `completion_ids` and `tokenizer` inside `GRPOTrainer` so Gemma 4 `<channel|>` token ID `101` and `</think>` split cleanly without truncating multi-block patches or leaking unclosed thoughts).
- **Follow `gemma-trainer` LoRA rules (`design_edit/lora.py`):** Never pass `target_modules="all-linear"` on multimodal Gemma 4 / Qwen checkpoints. Use `build_peft_config()` (which excludes `vision_tower`/`audio_tower`/`visual`, and for `26B-A4B` MoE targets `experts.gate_up_proj` & `experts.down_proj` while freezing `.*router.*`) or `load_unsloth_model()` (`--unsloth`).
- **Match training turns to inference turns:** Production inference runs with `--revise-rounds 1` (`design_edit/revise.py`). Include Turn-2 `review_repair` + `review_confirm` prompts (`scripts/build_v14_rl.py`) in GRPO so policy updates improve Turn-2 self-correction instead of degrading it.
- **Keep seed ranges and screen splits disjoint, and avoid selection-biased model comparisons:**
  - Never evaluate two different base models on a `heldout` split conditioned on one model's `sometimes-solved` slice (regression-to-the-mean inflates the other model by 10–18 pts). Compare base models only on unbiased `eval_v3` (`dev` for tuning, `test` once at the end).
  - Never use the same model family as both item writer and judge when vetting generated items.
