#!/usr/bin/env python3
"""Deterministic, zero-judge verifier-routed cascade combiner (fast 19.5 GB local -> slow 62 GB cloud).

Routes each item from ``--fast`` to ``--slow`` ONLY when ``design_edit.revise.needs_cascade_escalation`` flags a
reference-free structural/DSL/lint/geometry defect on the fast model's output. Writes an ``eval_test.json``-compatible
output file gradable directly with ``scripts/grade_eval_v2.py``.

    python3 scripts/cascade_eval.py \
      --dataset mszarski/design-edits-eval-v3 \
      --fast data/evals/ev3_v18_caveling.json \
      --slow data/evals/ev3_v15_ck10_structvis.json \
      --geometry --out data/evals/ev3_cascade_v18_to_v15.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from design_edit.revise import needs_cascade_escalation, repack_normalized_answer  # noqa: E402


def route_cascade_rows(
    dataset_rows: list[dict[str, Any]],
    fast_rows: list[dict[str, Any]],
    slow_rows: list[dict[str, Any]],
    *,
    use_geometry: bool = False,
    normalize_syntax: bool = True,
    max_think_words: int = 750,
    max_patch_ops: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine ``fast_rows`` and ``slow_rows`` using reference-free ``needs_cascade_escalation``."""
    assert len(dataset_rows) == len(fast_rows) == len(slow_rows), (
        f"Length mismatch: ds={len(dataset_rows)}, fast={len(fast_rows)}, slow={len(slow_rows)}"
    )
    rend_ctx = None
    if use_geometry:
        from design_edit.geometry import Renderer

        rend_ctx = Renderer()
        rend = rend_ctx.__enter__()
    else:
        rend = None

    try:
        out_rows: list[dict[str, Any]] = []
        reasons: Counter[str] = Counter()
        escalated_indices: list[int] = []
        kept_slow = 0
        for idx, (drow, frow, srow) in enumerate(zip(dataset_rows, fast_rows, slow_rows)):
            fast_out = repack_normalized_answer(frow["output"]) if normalize_syntax else frow["output"]
            need, why = needs_cascade_escalation(
                drow["before"],
                fast_out,
                ds_text=drow.get("design_system"),
                instruction=drow.get("instruction"),
                renderer=rend,
                max_think_words=max_think_words,
                max_patch_ops=max_patch_ops,
            )
            if not need:
                out_rows.append({**frow, "output": fast_out, "tier": "fast"})
                continue
            escalated_indices.append(idx)
            reasons[why.split(":", 1)[0]] += 1
            slow_out = repack_normalized_answer(srow["output"]) if normalize_syntax else srow["output"]
            sn, swhy = needs_cascade_escalation(
                drow["before"],
                slow_out,
                ds_text=drow.get("design_system"),
                instruction=drow.get("instruction"),
                renderer=rend,
                max_think_words=0,
                max_patch_ops=0,
            )
            hard_fail = ("empty_or_unclosed", "patch_error", "noop", "dsl_violation")
            if sn and any(swhy.startswith(p) for p in hard_fail) and not any(why.startswith(p) for p in hard_fail):
                out_rows.append({**frow, "output": fast_out, "tier": "fast_kept_on_slow_invalid"})
            else:
                out_rows.append({**srow, "output": slow_out, "tier": "slow"})
                kept_slow += 1
    finally:
        if rend_ctx is not None:
            rend_ctx.__exit__(None, None, None)

    meta = {
        "n_total": len(dataset_rows),
        "n_escalated": len(escalated_indices),
        "escalation_rate": round(len(escalated_indices) / max(1, len(dataset_rows)), 4),
        "n_switched_to_slow": kept_slow,
        "reasons": dict(reasons),
        "escalated_indices": escalated_indices,
    }
    return out_rows, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="HF dataset repo or local .jsonl path")
    ap.add_argument("--split", default="test", help="HF dataset split (default: test)")
    ap.add_argument("--fast", required=True, help="Fast local model eval JSON path")
    ap.add_argument("--slow", required=True, help="Slow cloud model eval JSON path")
    ap.add_argument("--geometry", action="store_true", help="Include 4px Playwright geometry check in escalation trigger")
    ap.add_argument("--max-think-words", type=int, default=750)
    ap.add_argument("--max-patch-ops", type=int, default=16)
    ap.add_argument("--no-normalize-syntax", action="store_true")
    ap.add_argument("--out", required=True, help="Output eval JSON path")
    args = ap.parse_args()

    from datasets import load_dataset

    if args.dataset.endswith(".jsonl") and Path(args.dataset).is_file():
        ds_rows = [json.loads(line) for line in open(args.dataset) if line.strip()]
    else:
        ds_rows = list(load_dataset(args.dataset, split=args.split))

    fast_obj = json.loads(Path(args.fast).read_text())
    slow_obj = json.loads(Path(args.slow).read_text())
    merged_rows, meta = route_cascade_rows(
        ds_rows,
        fast_obj["rows"],
        slow_obj["rows"],
        use_geometry=args.geometry,
        normalize_syntax=not args.no_normalize_syntax,
        max_think_words=args.max_think_words,
        max_patch_ops=args.max_patch_ops,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"overall": meta, "rows": merged_rows}, indent=1))
    print(f"Cascade routed {meta['n_escalated']}/{meta['n_total']} ({100*meta['escalation_rate']:.1f}%) -> {out_path}")
    print("  Reasons:", meta["reasons"])


if __name__ == "__main__":
    main()
