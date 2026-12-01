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

from design_edit.checks import grade_checks, strip_redundant_judge_checks  # noqa: E402
from design_edit.revise import review_message  # noqa: E402
from design_edit.schema import Node, apply_patch, parse, split_reasoning, strip_fences, walk  # noqa: E402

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

VISION_NOTE = (
    "\n\nAttached above: a side-by-side BEFORE | AFTER render of your patch with `#id` badges on changed elements "
    "(green) and their immediate siblings (dashed). Use the visual diff ONLY to verify: (1) every requested "
    "target/sibling was updated and properly aligned, (2) no clipping/overlap/unreadable text was introduced, and "
    "(3) NO unrequested elements changed between BEFORE and AFTER (if an unrequested element has a green box, "
    "revert it). Trust the DSL text for exact hex colors, font sizes, and spacing tokens."
)


def synthesize_over_edit(before_doc: Node, good_patch: str, allowed: list[str] | str, rng: random.Random) -> str | None:
    """Append a plausible unrequested tweak on a disallowed node so Turn-2 learns to revert over-polishing."""
    allow_set = set(json.loads(allowed) if isinstance(allowed, str) and allowed else (allowed or []))
    allow_set.add(before_doc["id"])
    cands: list[str] = []
    for n, _ in walk(before_doc):
        nid = n["id"]
        if nid in allow_set:
            continue
        p = n["props"]
        if n["type"] == "frame":
            if isinstance(p.get("gap"), (int, float)):
                alt = 16 if p["gap"] != 16 else 24
                cands.append(f"set {nid} gap={alt}")
            elif isinstance(p.get("pad"), (int, float)):
                alt = 16 if p["pad"] != 16 else 24
                cands.append(f"set {nid} pad={alt}")
            elif isinstance(p.get("radius"), (int, float)):
                alt = 8 if p["radius"] != 8 else 12
                cands.append(f"set {nid} radius={alt}")
        elif n["type"] == "text" and isinstance(p.get("weight"), (int, float)):
            alt = 600 if p["weight"] != 600 else 500
            cands.append(f"set {nid} weight={alt}")
    if not cands:
        return None
    extra = rng.choice(cands)
    merged = f"{good_patch.strip()}\n{extra}"
    try:
        apply_patch(before_doc, merged)
        return merged
    except Exception:  # noqa: BLE001
        return None


def normalize_mm_prompt(prompt: list[dict]) -> list[dict]:
    """Ensure every message in a multimodal dataset split uses a uniform ``list[dict]`` content schema for PyArrow."""
    out = []
    for m in prompt:
        c = m["content"]
        if isinstance(c, str):
            blocks = [{"type": "text", "text": c}]
        else:
            blocks = [{"type": b.get("type", "text"), "text": b.get("text")} for b in c]
        out.append({"role": m["role"], "content": blocks})
    return out


def _attach_vision_diff(prompt: list[dict], before_text: str, draft_patch: str, renderer) -> tuple[list[dict], list[bytes]]:
    """Attach side-by-side BEFORE | AFTER diff PNG (image-before-text for Gemma 4 Vision)."""
    if renderer is None:
        return normalize_mm_prompt(prompt), []
    try:
        b_doc = parse(before_text)
        a_doc = apply_patch(b_doc, draft_patch)
        png = renderer.diff_screenshot(b_doc, a_doc)
    except Exception:  # noqa: BLE001
        return normalize_mm_prompt(prompt), []
    last = prompt[-1]
    txt = last["content"] if isinstance(last["content"], str) else ""
    mm_user = {
        "role": "user",
        "content": [{"type": "image", "text": None}, {"type": "text", "text": txt + VISION_NOTE}],
    }
    return normalize_mm_prompt(prompt[:-1] + [mm_user]), [png]


def build_rl_splits(
    rows: list[dict],
    traces: list[dict],
    *,
    n_heldout: int = 100,
    include_review_turns: bool = True,
    review_ratio: float = 0.7,
    confirm_share: float = 0.30,
    revert_share: float = 0.20,
    include_judge_items: bool = True,
    check_geometry: bool = False,
    review_vision: bool = False,
    seed: int = 11,
) -> tuple[list[dict], list[dict]]:
    renderer = None
    if check_geometry or review_vision:
        from design_edit.geometry import Renderer

        renderer = Renderer().__enter__()

    try:
        candidates = []
        flawed_by_idx: dict[int, list[str]] = {}
        good_by_idx: dict[int, list[str]] = {}
        for t in traces:
            idx = t["index"]
            r = dict(rows[idx])
            if not r.get("checks"):
                continue
            r["checks"] = strip_redundant_judge_checks(r["checks"], r.get("item_id", ""))
            if not include_judge_items and '"judge"' in r["checks"]:
                continue
            b_doc = parse(r["before"])
            if renderer is not None and check_geometry and r.get("after"):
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
                    if ok and renderer is not None and check_geometry:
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
                candidates.append({**r, "_idx": idx, "turn": "first", "base_solve_rate": round(n_ok / k, 4), "images": []})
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
        review_repair, review_revert, review_confirm = [], [], []
        geo_rend = renderer if check_geometry else None
        if include_review_turns and train_t1:
            for r in train_t1:
                idx = r["_idx"]
                p0 = r["prompt"]
                b_doc = parse(r["before"])
                if idx in flawed_by_idx:
                    draft = strip_fences(rng.choice(flawed_by_idx[idx])).strip()
                    conv = p0 + [{"role": "assistant", "content": draft},
                                 {"role": "user", "content": review_message(p0, draft, renderer=geo_rend)}]
                    imgs: list[bytes] = []
                    if review_vision:
                        conv, imgs = _attach_vision_diff(conv, r["before"], draft, renderer)
                    review_repair.append({**r, "prompt": conv, "turn": "review_repair", "images": imgs})
                if idx in good_by_idx:
                    draft_ok = strip_fences(rng.choice(good_by_idx[idx])).strip()
                    conv_ok = p0 + [{"role": "assistant", "content": draft_ok},
                                    {"role": "user", "content": review_message(p0, draft_ok, renderer=geo_rend)}]
                    imgs_ok: list[bytes] = []
                    if review_vision:
                        conv_ok, imgs_ok = _attach_vision_diff(conv_ok, r["before"], draft_ok, renderer)
                    review_confirm.append({**r, "prompt": conv_ok, "turn": "review_confirm", "images": imgs_ok})

                    over_draft = synthesize_over_edit(b_doc, draft_ok, r.get("allowed", "[]"), rng)
                    if over_draft:
                        conv_rev = p0 + [{"role": "assistant", "content": over_draft},
                                         {"role": "user", "content": review_message(p0, over_draft, renderer=geo_rend)}]
                        imgs_rev: list[bytes] = []
                        if review_vision:
                            conv_rev, imgs_rev = _attach_vision_diff(conv_rev, r["before"], over_draft, renderer)
                        review_revert.append({**r, "prompt": conv_rev, "turn": "review_revert", "images": imgs_rev})

            rng.shuffle(review_repair)
            rng.shuffle(review_revert)
            rng.shuffle(review_confirm)
            target_rev = int(len(train_t1) * review_ratio)
            n_conf = min(len(review_confirm), int(target_rev * confirm_share))
            n_revt = min(len(review_revert), int(target_rev * revert_share))
            n_rep = min(len(review_repair), max(0, target_rev - n_conf - n_revt))
            review_rows = review_repair[:n_rep] + review_revert[:n_revt] + review_confirm[:n_conf]
        else:
            review_rows = []
    finally:
        if renderer is not None:
            renderer.__exit__(None, None, None)

    cols = RL_COLS + (["images"] if review_vision else [])

    def clean(items: list[dict]) -> list[dict]:
        out = []
        for x in items:
            row = {k: x.get(k, "" if k != "base_solve_rate" else 0.0) for k in RL_COLS}
            if review_vision:
                row["prompt"] = normalize_mm_prompt(row["prompt"])
                row["images"] = x.get("images", [])
            out.append(row)
        return out

    train_all = clean(train_t1 + review_rows)
    rng.shuffle(train_all)
    _ = cols
    return train_all, clean(heldout_raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="Hub dataset or local .jsonl")
    ap.add_argument("--split", default="train")
    ap.add_argument("--traces", required=True, help="sample_traces.py k-sample jsonl")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-heldout", type=int, default=100)
    ap.add_argument("--no-review-turns", action="store_true", help="omit Turn-2 review-and-repair prompts")
    ap.add_argument("--review-ratio", type=float, default=0.7,
                    help="Turn-2 review prompts to add as a fraction of Turn-1 train prompts")
    ap.add_argument("--confirm-share", type=float, default=0.30,
                    help="share of Turn-2 rows that confirm an already-passing Turn-1 patch")
    ap.add_argument("--revert-share", type=float, default=0.20,
                    help="share of Turn-2 rows seeded with an unrequested decoy edit that must be reverted")
    ap.add_argument("--include-judge-items", action="store_true", default=True,
                    help="keep items after stripping redundant judge markers (default True; 0 external API needed)")
    ap.add_argument("--geometry", action="store_true", help="exclude references and sample passes with layout issues")
    ap.add_argument("--review-vision", action="store_true",
                    help="render side-by-side BEFORE | AFTER #id diff PNGs onto Turn-2 rows for Gemma 4 Vision GRPO")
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
        confirm_share=args.confirm_share,
        revert_share=args.revert_share,
        include_judge_items=args.include_judge_items,
        check_geometry=args.geometry,
        review_vision=args.review_vision,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split_rows in (("train.jsonl", train_rows), ("heldout.jsonl", heldout_rows)):
        serializable = [{k: v for k, v in r.items() if k != "images"} for r in split_rows]
        (out_dir / name).write_text("".join(json.dumps(r) + "\n" for r in serializable))
    print(f"train: {len(train_rows)} ({Counter(r['turn'] for r in train_rows)}) | heldout: {len(heldout_rows)} -> {out_dir}")
    print("train kinds:", Counter(r["kind"] for r in train_rows))
    print("remaining judge tags:", sum('"judge"' in r["checks"] for r in train_rows))

    if args.push:
        from datasets import Dataset, DatasetDict, Image, Sequence
        from huggingface_hub import HfApi

        def to_hf_ds(split_rows: list[dict]) -> Dataset:
            if args.review_vision:
                converted = [{**r, "images": [{"bytes": b, "path": None} for b in r.get("images", [])]}
                             for r in split_rows]
                ds_obj = Dataset.from_list(converted)
                return ds_obj.cast_column("images", Sequence(Image()))
            return Dataset.from_list(split_rows)

        DatasetDict({
            "train": to_hf_ds(train_rows),
            "heldout": to_hf_ds(heldout_rows),
        }).push_to_hub(args.push, private=True)
        for d in ("design_edit", "scripts", "eval_v3"):
            HfApi().upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(ROOT / d),
                                  path_in_repo=f"code/{d}", ignore_patterns=["__pycache__/*", "*.pyc"])
        print("pushed", args.push)


if __name__ == "__main__":
    main()
