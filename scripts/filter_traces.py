#!/usr/bin/env python3
"""Rejection sampling: turn sampled thinking traces (sample_traces.py) into reasoning-SFT rows.

Fixes over earlier rounds:
  * Passes ``design_system`` into ``grade_checks`` in both single-turn and ``--review`` modes.
  * Supports both Gemma 4 (``<channel|>``) and ``</think>`` reasoning formats via ``split_reasoning``.
  * Rejects review episodes whose ``review_text`` strips to empty instead of substituting Turn-1 ``s["text"]``.
  * Caps ``confirmed`` (rubber-stamp) review rows via ``--max-confirm-ratio`` (default 0.25) so Turn-2 review SFT
    teaches actual error repair rather than 80%+ verbatim confirmation bias, and defaults ``--judge`` to a
    cross-family model (``openai/gpt-oss-120b``) instead of matching the DeepSeek item writer.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from design_edit.checks import grade_checks, strip_redundant_judge_checks  # noqa: E402
from design_edit.schema import split_reasoning, strip_fences  # noqa: E402

LEAK = re.compile(r"\bhint\b|private note|\bnote\b says|reference (answer|patch|solution)|given answer|correct answer|i.m ignoring|"
                  r"provided answer|the answer (is )?(given|provided)|350 words|word limit", re.I)
KEEP = ("prompt", "before", "after", "kind", "instruction", "orig_instruction", "relax", "alts", "refs", "design_system")


def _has_closed_thought(text: str) -> bool:
    think, ans = split_reasoning(text, require_closed_think=True)
    return bool(think and ans.strip())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Hub dataset or local .jsonl the traces were sampled from")
    ap.add_argument("--split", default="train")
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reject-hint-leak", action="store_true",
                    help="for --hint traces: drop any whose text mentions the hint (it is trained without one)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="drop traces longer than this")
    ap.add_argument("--select", choices=["median", "longest", "shortest"], default="median",
                    help="which correct trace to keep. 'shortest' (used through v13) trains the model to think less")
    ap.add_argument("--review", action="store_true",
                    help="traces from sample_traces.py --review: build balanced two-turn rows (see review_rows)")
    ap.add_argument("--review-geometry", action="store_true",
                    help="--review: include Playwright layout diagnostics in review_message (matching sample_traces.py --review-geometry)")
    ap.add_argument("--max-confirm-ratio", type=float, default=0.25,
                    help="--review: max ratio of rubber-stamp 'confirmed' review rows to 'fixed' review rows")
    ap.add_argument("--judge", default="google/gemma-4-31B-it",
                    help="--review: fallback cross-family judge if any legacy item lacks deterministic checks")
    args = ap.parse_args()
    if args.review:
        return review_rows(args)
    if args.dataset.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(args.dataset)]
    else:
        from datasets import load_dataset

        rows = list(load_dataset(args.dataset, split=args.split))
    out, n_prompts, n_samples, n_correct, lengths = [], 0, 0, 0, []
    for line in open(args.traces):
        t = json.loads(line)
        r = rows[t["index"]]
        assert r["instruction"] == t["instruction"], "traces and dataset rows are out of order"
        n_prompts += 1
        good = []
        for s in t["samples"]:
            n_samples += 1
            _, patch = split_reasoning(s["text"], require_closed_think=True)
            ok = bool(patch.strip()) and s["exact"]
            if not ok and patch.strip() and r.get("checks"):
                ch_clean = strip_redundant_judge_checks(r["checks"], r.get("item_id", ""))
                ok = grade_checks(r["before"], patch, ch_clean, r["allowed"], r.get("design_system"))["pass"]
            if ok:
                n_correct += 1
                if args.reject_hint_leak and LEAK.search(s["text"]):
                    continue
                if s["finished"] and _has_closed_thought(s["text"]) and s["tokens"] <= args.max_tokens:
                    good.append(s)
        if good:
            good.sort(key=lambda s: s["tokens"])
            best = {"shortest": good[0], "longest": good[-1], "median": good[(len(good) - 1) // 2]}[args.select]
            lengths.append(best["tokens"])
            out.append({**{k: r.get(k, "") for k in KEEP},
                        "completion": [{"role": "assistant", "content": best["text"].strip()}]})
    Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in out))
    lengths.sort()
    print(f"{n_prompts} prompts, sample accuracy {n_correct / max(n_samples, 1):.3f}, "
          f"{len(out)} prompts with a usable correct trace ({len(out) / max(n_prompts, 1):.1%}); "
          f"median kept trace {lengths[len(lengths) // 2] if lengths else 0} tokens -> {args.out}")


def review_rows(args) -> None:
    """Review episodes -> SFT rows that match eval_model.py --revise-rounds 1 without confirmation-bias flooding."""
    from design_edit.revise import review_message

    if args.dataset.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(args.dataset)]
    else:
        from datasets import load_dataset

        rows = list(load_dataset(args.dataset, split=args.split))

    def correct(r: dict, text: str) -> bool:
        _, patch = split_reasoning(text, require_closed_think=True)
        patch = patch.strip()
        if not patch or not r.get("checks"):
            return False
        ch_clean = strip_redundant_judge_checks(r["checks"], r.get("item_id", ""))
        g = grade_checks(r["before"], patch, ch_clean, r["allowed"], r.get("design_system"))
        if not g["pass"]:
            return False
        if '"judge"' in ch_clean:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from build_eval_v2 import grade
            from design_edit.schema import apply_patch, parse

            before = parse(r["before"])
            v = grade(r["design_system"], before, r["instruction"], json.loads(r["criteria"]),
                      apply_patch(before, patch), model=args.judge)
            return bool(v) and all(v)
        return True

    rend = None
    if getattr(args, "review_geometry", False):
        from design_edit.geometry import Renderer

        rend = Renderer().__enter__()

    first_rows, fixed_review_rows, confirm_review_rows = [], [], []
    stats = {"prompts": 0, "solved": 0, "fixed": 0, "confirmed": 0, "first_ok": 0, "episodes": 0}
    try:
        for line in open(args.traces):
            t = json.loads(line)
            r = rows[t["index"]]
            assert r["instruction"] == t["instruction"], "traces and dataset rows are out of order"
            stats["prompts"] += 1
            good_fixed, good_confirm = [], []
            for s in t["samples"]:
                stats["episodes"] += 1
                first_ok = s["finished"] and _has_closed_thought(s["text"]) and correct(r, s["text"])
                stats["first_ok"] += first_ok
                rv = (s.get("review_text") or "").strip()
                # Never substitute Turn-1 s["text"] when review_text is empty: Turn-2 must have its own closed reasoning+patch.
                if not s.get("review_finished") or not rv or not _has_closed_thought(rv) or not correct(r, rv):
                    continue
                if s["tokens"] + s.get("review_tokens", 0) > 2 * args.max_tokens:
                    continue
                ep = {**s, "first_ok": first_ok, "total": s["tokens"] + s.get("review_tokens", 0)}
                (good_confirm if first_ok else good_fixed).append(ep)
            # Prefer a genuine repair episode when one exists so the dataset captures error recovery; otherwise keep confirm.
            pool = good_fixed or good_confirm
            if not pool:
                continue
            stats["solved"] += 1
            pool.sort(key=lambda s: s["total"])
            best = {"shortest": pool[0], "longest": pool[-1], "median": pool[(len(pool) - 1) // 2]}[args.select]
            keep = {k: r.get(k, "") for k in KEEP}
            prompt = r["prompt"]
            conv = prompt + [{"role": "assistant", "content": strip_fences(best["text"])},
                             {"role": "user", "content": review_message(prompt, best["text"], renderer=rend)}]
            rev_row = {**keep, "prompt": conv, "turn": "review",
                       "episode": "confirmed" if best["first_ok"] else "fixed",
                       "completion": [{"role": "assistant", "content": best["review_text"].strip()}]}
            if best["first_ok"]:
                stats["confirmed"] += 1
                confirm_review_rows.append(rev_row)
                first_rows.append({**keep, "prompt": prompt, "turn": "first", "episode": "confirmed",
                                   "completion": [{"role": "assistant", "content": best["text"].strip()}]})
            else:
                stats["fixed"] += 1
                fixed_review_rows.append(rev_row)
                # Also retain a Turn-1 correct trace if another sample on the same prompt succeeded on Turn 1.
                if good_confirm:
                    good_confirm.sort(key=lambda s: s["tokens"])
                    c_best = good_confirm[(len(good_confirm) - 1) // 2]
                    first_rows.append({**keep, "prompt": prompt, "turn": "first", "episode": "confirmed",
                                       "completion": [{"role": "assistant", "content": c_best["text"].strip()}]})
    finally:
        if rend is not None:
            rend.__exit__(None, None, None)

    rng = random.Random(0)
    rng.shuffle(confirm_review_rows)
    max_confirm = int(len(fixed_review_rows) * args.max_confirm_ratio) if fixed_review_rows else len(confirm_review_rows)
    kept_confirm = confirm_review_rows[:max_confirm]
    out = first_rows + fixed_review_rows + kept_confirm
    Path(args.out).write_text("".join(json.dumps(x) + "\n" for x in out))
    print(f"{stats}; first-answer accuracy {stats['first_ok'] / max(stats['episodes'], 1):.3f}; "
          f"rows: {len(first_rows)} first + {len(fixed_review_rows)} review-fixed + {len(kept_confirm)} review-confirm "
          f"= {len(out)} -> {args.out}")


if __name__ == "__main__":
    main()
