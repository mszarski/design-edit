#!/usr/bin/env python3
"""Build the v14 GRPO dataset for Gemma 4 with BOTH Turn-1 and Turn-2 (review-and-repair) prompts.

Why earlier v14 RL runs regressed -7.0 pts on ``eval v3`` dev with ``--revise-rounds 1``:
  1. Training was 100% single-turn (``prompt -> patch``), never exposing the policy to ``review_message`` prompts.
  2. Only 225 prompts were kept, with ``design_system`` accidentally dropped by ``train_grpo.py``.
  3. All ``{"judge": ...}`` items were discarded, starving ``goal`` requests.

This builder takes a prompt pool + ``sample_traces.py`` k-sample output on ``google/gemma-4-31B-it``, keeps
``sometimes-solved`` Turn-1 prompts (``1 <= solved < k``), splits ``heldout`` by screen (avoiding same-screen leakage),
and constructs static Turn-2 ``review-and-repair`` prompts (plus a small 15% share of ``review-confirm`` prompts) from
the training split's own Turn-1 samples so ``GRPOTrainer`` directly optimizes both Turn-1 generation and Turn-2 review!

    python scripts/build_v14_rl.py --dataset v14_train.jsonl --traces gemma_k8.jsonl --out-dir data/v14_rl \
        [--geometry] [--include-judge-items] [--push mszarski/design-edits-v14-rl-gemma]
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from design_edit.checks import grade_checks  # noqa: E402
from design_edit.revise import review_message  # noqa: E402
from design_edit.schema import apply_patch, parse, split_reasoning, strip_fences  # noqa: E402

RL_COLS = [
    "prompt",
    "before",
    "after",
    "relax",
    "kind",
    "instruction",
    "checks",
    "allowed",
    "criteria",
    "design_system",
    "screen",
    "item_id",
    "turn",
    "base_solve_rate",
]


def build_rl_splits(
    rows: list[dict],
    traces: list[dict],
    *,
    n_heldout: int = 100,
    include_review_turns: bool = True,
    review_ratio: float = 0.6,
    confirm_share: float = 0.15,
    include_judge_items: bool = False,
    check_geometry: bool = False,
    seed: int = 11,
) -> tuple[list[dict], list[dict]]:
    renderer = None
    if check_geometry:
        from design_edit.geometry import Renderer

        renderer = Renderer().__enter__()

    try:
        candidates = []
        flawed_by_idx: dict[int, list[str]] = {}
        good_by_idx: dict[int, list[str]] = {}
        for t in traces:
            idx = t["index"]
            r = rows[idx]
            if not r.get("checks"):
                continue
            if not include_judge_items and '"judge"' in r["checks"]:
                continue
            b_doc = parse(r["before"])
            if renderer is not None and r.get("after"):
                try:
                    if renderer.new_issues(b_doc, parse(r["after"])):
                        continue
                except Exception:  # noqa: BLE001
                    continue

            k = len(t["samples"])
            if k == 0:
                continue
            n_ok = 0
            flawed, good = [], []
            for s in t["samples"]:
                _, patch = split_reasoning(s["text"], require_closed_think=True)
                p = patch.strip()
                ok = False
                if p and s.get("finished", True):
                    g = grade_checks(r["before"], p, r["checks"], r["allowed"], r.get("design_system"))
                    ok = g["pass"]
                    if ok and renderer is not None:
                        try:
                            ok = len(renderer.new_issues(b_doc, apply_patch(b_doc, p))) == 0
                        except Exception:  # noqa: BLE001
                            ok = False
                if ok:
                    n_ok += 1
                    good.append(p)
                elif p:  # non-empty flawed attempt makes a realistic Turn-2 review-and-repair prompt
                    flawed.append(p)

            if 0 < n_ok < k:
                candidates.append({**r, "_idx": idx, "turn": "first", "base_solve_rate": round(n_ok / k, 4)})
                if flawed:
                    flawed_by_idx[idx] = flawed
                if good:
                    good_by_idx[idx] = good
        # Split heldout by screen (or item_id fallback) so train and heldout never share a screen.
        by_screen: dict[str, list[dict]] = defaultdict(list)
        for c in candidates:
            skey = str(c.get("screen") or c.get("item_id") or c["_idx"])
            by_screen[skey].append(c)

        screens = sorted(by_screen, key=lambda s: hashlib.sha1(f"{seed}:{s}".encode()).hexdigest())
        heldout_raw, train_t1 = [], []
        for s in screens:
            grp = by_screen[s]
            if len(heldout_raw) < n_heldout and len(candidates) - (len(heldout_raw) + len(grp)) >= max(1, len(grp)):
                heldout_raw.extend(grp)
            else:
                train_t1.extend(grp)

        rng = random.Random(seed)
        review_repair, review_confirm = [], []
        if include_review_turns and train_t1:
            for r in train_t1:
                idx = r["_idx"]
                p0 = r["prompt"]
                if idx in flawed_by_idx:
                    draft = strip_fences(rng.choice(flawed_by_idx[idx])).strip()
                    conv = p0 + [{"role": "assistant", "content": draft},
                                 {"role": "user", "content": review_message(p0, draft, renderer=renderer)}]
                    review_repair.append({**r, "prompt": conv, "turn": "review_repair"})
                if idx in good_by_idx:
                    draft_ok = strip_fences(rng.choice(good_by_idx[idx])).strip()
                    conv_ok = p0 + [{"role": "assistant", "content": draft_ok},
                                    {"role": "user", "content": review_message(p0, draft_ok, renderer=renderer)}]
                    review_confirm.append({**r, "prompt": conv_ok, "turn": "review_confirm"})

            rng.shuffle(review_repair)
            rng.shuffle(review_confirm)
            target_rev = int(len(train_t1) * review_ratio)
            n_conf = min(len(review_confirm), int(target_rev * confirm_share))
            n_rep = min(len(review_repair), max(0, target_rev - n_conf))
            review_rows = review_repair[:n_rep] + review_confirm[:n_conf]
        else:
            review_rows = []
    finally:
        if renderer is not None:
            renderer.__exit__(None, None, None)

    def clean(items: list[dict]) -> list[dict]:
        return [{k: x.get(k, "" if k != "base_solve_rate" else 0.0) for k in RL_COLS} for x in items]

    train_all = clean(train_t1 + review_rows)
    rng.shuffle(train_all)
    return train_all, clean(heldout_raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Hub dataset or local .jsonl")
    ap.add_argument("--split", default="train")
    ap.add_argument("--traces", required=True, help="sample_traces.py k-sample jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-heldout", type=int, default=100)
    ap.add_argument("--no-review-turns", action="store_true", help="omit Turn-2 review-and-repair prompts")
    ap.add_argument("--review-ratio", type=float, default=0.6,
                    help="Turn-2 review prompts to add as a fraction of Turn-1 train prompts")
    ap.add_argument("--include-judge-items", action="store_true",
                    help="keep items containing {'judge': ...} checks (pair with train_grpo.py --judge-subjective)")
    ap.add_argument("--geometry", action="store_true", help="exclude references and sample passes with layout issues")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--push", default=None)
    args = ap.parse_args()

    if args.dataset.endswith(".jsonl"):
        rows = [json.loads(line) for line in open(args.dataset)]
    else:
        from datasets import load_dataset

        rows = list(load_dataset(args.dataset, split=args.split))
    traces = [json.loads(line) for line in open(args.traces)]

    train_rows, heldout_rows = build_rl_splits(
        rows,
        traces,
        n_heldout=args.n_heldout,
        include_review_turns=not args.no_review_turns,
        review_ratio=args.review_ratio,
        include_judge_items=args.include_judge_items,
        check_geometry=args.geometry,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in train_rows))
    (out_dir / "heldout.jsonl").write_text("".join(json.dumps(r) + "\n" for r in heldout_rows))
    print(f"train: {len(train_rows)} ({Counter(r['turn'] for r in train_rows)}) | heldout: {len(heldout_rows)} -> {out_dir}")
    print("train kinds:", Counter(r["kind"] for r in train_rows))
    print("NOTE: heldout is conditioned on this base model's sometimes-solved slice; compare different base models on unbiased eval_v3.")

    if args.push:
        from datasets import Dataset, DatasetDict
        from huggingface_hub import HfApi

        DatasetDict({
            "train": Dataset.from_list(train_rows),
            "heldout": Dataset.from_list(heldout_rows),
        }).push_to_hub(args.push, private=True)
        for d in ("design_edit", "scripts"):
            HfApi().upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(ROOT / d),
                                  path_in_repo=f"code/{d}", ignore_patterns=["__pycache__/*", "*.pyc"])
        print("pushed", args.push)


if __name__ == "__main__":
    main()
