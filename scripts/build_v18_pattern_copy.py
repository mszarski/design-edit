#!/usr/bin/env python3
"""Build the reproducible v18 pattern_copy + system_audit + anchor training pool (seed=18).

100% screen- and seed-disjoint from eval_v2 (9000+), eval_v3 (50000+), eval_v4 (80000+), and RL heldout.
Fixes all three v17 v3_pattern_copy bottlenecks:
  1. Applies CONVENTIONS Rule-3 ``text_or_name`` repair across all existing v3_pattern_copy & v3_structure checks so
     layer-name-only vs ``text=``-prop siblings never cause false-negative rewards.
  2. Synthesizes 240 validator-gated multi-level ``v3_pattern_copy`` items across three realistic regimes:
     - Deep nested container cloning (depth >= 2-4 with inner badges/buttons, rect/image children, align/justify/w/h,
       and mid-list positional insertion: ``at the top before X``, ``between X and Y``, ``right after X``).
     - Off-system sibling style preservation (CONVENTIONS Rule 6: existing siblings share custom pad/radius that must
       be matched rather than normalized away).
     - Equal-width horizontal row expansion (resizing 3 sibling cards equally to fit a newly added 4th card cleanly).
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from design_edit.checks import grade_checks, strip_redundant_judge_checks  # noqa: E402
from design_edit.design_system import user_message_ds  # noqa: E402
from design_edit.leak import dsl_violations  # noqa: E402
from design_edit.prompts import SYSTEM_PROMPT  # noqa: E402
from design_edit.rewards import new_lint_issues  # noqa: E402
from design_edit.schema import Node, diff, format_patch, parse, serialize, walk  # noqa: E402
from eval_v3.tool import text_or_name  # noqa: E402
from scripts.build_v17_audit_copy import (  # noqa: E402
    _node_name,
    _subtree_signature,
    _text_leaves,
    parse_ds_tokens,
    synthesize_system_audit_item,
)


def _subtree_depth(node: Node) -> int:
    if not node.get("children"):
        return 1
    return 1 + max(_subtree_depth(c) for c in node["children"])


def _non_text_counts(node: Node) -> Counter[str]:
    cnt: Counter[str] = Counter()
    for sub, _ in walk(node):
        if sub is not node and sub["type"] not in ("frame", "text"):
            cnt[sub["type"]] += 1
    return cnt


def synthesize_v18_pattern_copy_item(
    clean_doc: Node,
    ds_text: str,
    rng: random.Random,
    *,
    item_id: str,
    screen_id: str,
    mode: str = "deep_positional",
) -> dict[str, Any] | None:
    """Synthesize a validator-gated ``v3_pattern_copy`` item in one of three regimes:
    ``deep_positional``, ``off_system_sibling``, or ``equal_width_row``."""
    matches: list[tuple[Node, list[Node]]] = []
    for n, _ in walk(clean_doc):
        if n["type"] != "frame" or not _node_name(n):
            continue
        frame_chs = [c for c in n.get("children", []) if c["type"] == "frame" and 2 <= sum(1 for _ in walk(c)) <= 20]
        if len(frame_chs) < 3:
            continue
        by_sig: dict[tuple, list[Node]] = {}
        for fc in frame_chs:
            s = _subtree_signature(fc)
            if s is not None:
                by_sig.setdefault(s, []).append(fc)
        for grp in by_sig.values():
            if len(grp) < 3:
                continue
            leaves_per_ch = [_text_leaves(c) for c in grp]
            if any(not (1 <= len(lvs) <= 6) for lvs in leaves_per_ch):
                continue
            if any(any(len(str(t["props"]["text"])) > 65 for t in lvs) for lvs in leaves_per_ch):
                continue
            texts_tuples = [tuple(str(t["props"]["text"]).strip() for t in lvs) for lvs in leaves_per_ch]
            if len(set(texts_tuples)) != len(texts_tuples):
                continue
            # Ensure grp members are contiguous children inside n
            all_ids = [c["id"] for c in n["children"]]
            idxs = [all_ids.index(g["id"]) for g in grp]
            if idxs != list(range(idxs[0], idxs[0] + len(grp))):
                continue
            if mode == "equal_width_row":
                if n["props"].get("layout") != "row" or len(grp) < 4:
                    continue
                ws = [g["props"].get("w") for g in grp]
                if not all(isinstance(w, int) and 130 <= w <= 260 and w == ws[0] for w in ws):
                    continue
            elif mode == "deep_positional":
                if _subtree_depth(grp[0]) < 2 and sum(1 for _ in walk(grp[0])) < 3:
                    continue
            matches.append((n, grp))

    if not matches:
        return None

    # Prefer deeper multi-container subtrees when available
    matches.sort(key=lambda m: (_subtree_depth(m[1][0]), sum(1 for _ in walk(m[1][0]))), reverse=True)
    top_pool = matches[: max(1, min(4, len(matches)))]
    parent_orig, grp_orig = rng.choice(top_pool)
    pid = parent_orig["id"]

    doc_after = copy.deepcopy(clean_doc)
    p_after = next(n for n, _ in walk(doc_after) if n["id"] == pid)
    grp_ids = [g["id"] for g in grp_orig]

    # Mode-specific before/after construction
    custom_prop: tuple[str, int, int] | None = None  # (prop, sibling_val, ds_default_trap)
    if mode == "off_system_sibling":
        tokens = parse_ds_tokens(ds_text)
        if not tokens:
            return None
        g0_after = next(c for c in p_after["children"] if c["id"] == grp_ids[0])
        if isinstance(g0_after["props"].get("pad"), int):
            ds_pad = g0_after["props"]["pad"]
            sib_pad = 12 if ds_pad != 12 else 20
            for c in p_after["children"]:
                if c["id"] in grp_ids:
                    c["props"]["pad"] = sib_pad
            custom_prop = ("pad", sib_pad, ds_pad)
        elif isinstance(g0_after["props"].get("radius"), int):
            ds_rad = g0_after["props"]["radius"]
            sib_rad = 10 if ds_rad != 10 else 12
            for c in p_after["children"]:
                if c["id"] in grp_ids:
                    c["props"]["radius"] = sib_rad
            custom_prop = ("radius", sib_rad, ds_rad)
        else:
            return None

    doc_before = copy.deepcopy(doc_after)
    p_before = next(n for n, _ in walk(doc_before) if n["id"] == pid)

    if mode == "equal_width_row":
        # Hold out the 4th card and widen the remaining 3 cards so they filled the same row width
        chosen_grp_pos = 3
        target_id = grp_ids[chosen_grp_pos]
        t_idx = [c["id"] for c in p_before["children"]].index(target_id)
        removed = p_before["children"].pop(t_idx)
        w4 = int(removed["props"]["w"])
        gap = int(p_before["props"].get("gap") or 12)
        total_span = 4 * w4 + 3 * gap
        w3 = round((total_span - 2 * gap) / 3)
        kept_grp_ids = [gid for gid in grp_ids[:4] if gid != target_id]
        # Keep exactly first 4 in after as well if grp had >4
        if len(grp_ids) > 4:
            return None
        for c in p_before["children"]:
            if c["id"] in kept_grp_ids:
                c["props"]["w"] = w3
        pos_kind = "end"
        prev_sib_id = kept_grp_ids[-1]
        next_sib_id = None
    else:
        # Pick start, middle, or end position inside grp!
        pos_choices = ["end", "middle", "start"]
        pos_kind = rng.choice(pos_choices)
        if pos_kind == "start":
            chosen_grp_pos = 0
        elif pos_kind == "middle":
            chosen_grp_pos = rng.randrange(1, len(grp_ids) - 1)
        else:
            chosen_grp_pos = len(grp_ids) - 1
        target_id = grp_ids[chosen_grp_pos]
        t_idx = [c["id"] for c in p_before["children"]].index(target_id)
        prev_sib_id = p_before["children"][t_idx - 1]["id"] if t_idx > 0 else None
        next_sib_id = p_before["children"][t_idx + 1]["id"] if t_idx + 1 < len(p_before["children"]) else None
        removed = p_before["children"].pop(t_idx)
        kept_grp_ids = [gid for gid in grp_ids if gid != target_id]

    exemplar_node = next(c for c in p_before["children"] if c["id"] == kept_grp_ids[0])
    before_str = serialize(doc_before)
    after_str = serialize(doc_after)
    ref_patch = format_patch(diff(doc_before, doc_after))
    if not ref_patch.strip():
        return None

    frame_keys = ("layout", "gap", "pad", "radius", "fill", "stroke", "align", "justify", "w", "h")
    frame_check_props = {k: v for k, v in removed["props"].items() if k in frame_keys}
    if not frame_check_props:
        return None

    pos_anchor: dict[str, str] = {}
    if pos_kind == "start" and next_sib_id:
        pos_anchor["before"] = next_sib_id
    elif pos_kind == "middle" and prev_sib_id and next_sib_id:
        pos_anchor["after"] = prev_sib_id
        pos_anchor["before"] = next_sib_id
    elif prev_sib_id:
        pos_anchor["after"] = prev_sib_id

    checks: list[dict[str, Any]] = [
        {"new_node": {"parent": pid, "type": "frame", "props": frame_check_props}, **pos_anchor}
    ]
    if mode == "equal_width_row":
        w4 = int(removed["props"]["w"])
        for gid in kept_grp_ids:
            checks.append({"node": gid, "prop": "w", "eq": w4})

    leaf_texts: list[str] = []
    for ch in _text_leaves(removed):
        txt = str(ch["props"]["text"]).strip()
        leaf_texts.append(txt)
        t_props = {k: v for k, v in ch["props"].items() if k in ("size", "weight", "color")}
        if t_props:
            checks.append({"new_node": {"parent": pid, "type": "text", "text_contains": txt, "props": t_props}})

    for sub, _ in walk(removed):
        if sub is removed or sub["type"] == "text":
            continue
        sub_props = {k: v for k, v in sub["props"].items() if k in frame_keys}
        if sub_props:
            checks.append({"new_node": {"parent": pid, "type": sub["type"], "props": sub_props}})

    # Also enforce non-text visual leaf count (e.g. rect avatar/swatch/dot or image thumbnail)
    for ntype, extra_cnt in _non_text_counts(removed).items():
        before_cnt = sum(1 for sub, _ in walk(p_before) if sub is not p_before and sub["type"] == ntype)
        checks.append({"count": {"type": ntype, "parent": pid}, "eq": before_cnt + extra_cnt})

    checks = text_or_name(checks)
    allowed_ids = [pid] + (kept_grp_ids if mode == "equal_width_row" else [])
    allowed_json = json.dumps(sorted(set(allowed_ids)))
    checks_json = json.dumps(checks)

    if not grade_checks(before_str, ref_patch, checks_json, allowed_json, ds_text)["pass"]:
        return None
    if grade_checks(before_str, "", checks_json, allowed_json, ds_text)["pass"]:
        return None
    if mode != "off_system_sibling" and new_lint_issues(doc_before, doc_after, ds_text):
        return None
    if dsl_violations(doc_before, doc_after):
        return None

    # Build a mode-matched wrong trap and verify checks catch it
    ref_lines = ref_patch.splitlines()
    trap_patch = None
    if custom_prop is not None:
        cp_name, sib_val, ds_val = custom_prop
        cand = re.sub(rf"\b{cp_name}={sib_val}\b", f"{cp_name}={ds_val}", ref_patch, count=1)
        if cand != ref_patch and not grade_checks(before_str, cand, checks_json, allowed_json, ds_text)["pass"]:
            trap_patch = cand
    if trap_patch is None:
        for idx_l in range(len(ref_lines) - 1, -1, -1):
            for pat in (
                r"\s+align=\w+",
                r"\s+justify=\w+",
                r"\s+color=#[0-9A-Fa-f]{6}",
                r"\s+size=\d+",
                r"\s+pad=\d+",
                r"\s+gap=\d+",
                r"\s+radius=\d+",
            ):
                mod_l = re.sub(pat, "", ref_lines[idx_l])
                if mod_l != ref_lines[idx_l]:
                    cand_trap = "\n".join(ref_lines[:idx_l] + [mod_l] + ref_lines[idx_l + 1:])
                    if not grade_checks(before_str, cand_trap, checks_json, allowed_json, ds_text)["pass"]:
                        trap_patch = cand_trap
                        break
            if trap_patch:
                break
    if not trap_patch:
        return None

    container_name = _node_name(parent_orig)
    exemplar_name = _node_name(exemplar_node) or "item"
    quoted = ", ".join(f"'{t}'" for t in leaf_texts)

    def _sib_label(sid_opt: str | None) -> str:
        if not sid_opt:
            return "item"
        nd = next((c for c in p_before["children"] if c["id"] == sid_opt), None)
        if nd is None:
            return sid_opt
        lvs = _text_leaves(nd)
        if lvs:
            return str(lvs[0]["props"]["text"]).strip()
        return _node_name(nd) or sid_opt

    if mode == "equal_width_row":
        instr = (
            f"Add a fourth card at the end of '{container_name}' with {quoted}, matching the exact structure and "
            f"styling of the existing '{exemplar_name}' cards and resizing all four cards to equal width ({removed['props']['w']}px) "
            f"so the row stays aligned."
        )
    elif pos_kind == "start":
        instr = (
            f"Insert a new entry at the top of '{container_name}' (before '{_sib_label(next_sib_id)}') with {quoted}, "
            f"matching the exact nested structure, alignment, and styling of the existing '{exemplar_name}' items."
        )
    elif pos_kind == "middle":
        instr = (
            f"Insert a new entry in '{container_name}' between '{_sib_label(prev_sib_id)}' and '{_sib_label(next_sib_id)}' "
            f"with {quoted}, matching the exact nested structure, alignment, and styling of the existing '{exemplar_name}' items."
        )
    else:
        instr = (
            f"Add a new entry at the end of '{container_name}' (after '{_sib_label(prev_sib_id)}') with {quoted}, "
            f"matching the exact nested structure, alignment, and styling of the existing '{exemplar_name}' items."
        )

    user_txt = user_message_ds(before_str, ds_text, instr)
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
        "completion": [{"role": "assistant", "content": ref_patch}],
        "before": before_str,
        "after": after_str,
        "kind": "v3_pattern_copy",
        "instruction": instr,
        "orig_instruction": instr,
        "relax": "[]",
        "alts": "[]",
        "refs": "[]",
        "criteria": json.dumps([
            f"Insert the requested entry in {container_name} at the specified position matching sibling structure and styling.",
            "Nothing unrelated to the request changes.",
        ]),
        "design_system": ds_text,
        "screen": screen_id,
        "checks": checks_json,
        "allowed": allowed_json,
        "source": f"v18_synth_copy_{mode}",
        "item_id": item_id,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-jsonl", default="data/v16_caveling_rl/heldout.jsonl")
    ap.add_argument("--out-pool", default="data/v18_target_pool.jsonl")
    ap.add_argument("--push-pool", default="mszarski/design-edits-v18-pool")
    ap.add_argument("--n-synth-copy", type=int, default=240)
    ap.add_argument("--n-synth-audit", type=int, default=120)
    ap.add_argument("--seed", type=int, default=18)
    args = ap.parse_args()

    from datasets import Dataset, load_dataset
    from huggingface_hub import create_repo

    rng = random.Random(args.seed)
    held = [json.loads(l) for l in open(ROOT / args.heldout_jsonl) if l.strip()]
    held_screens = {r.get("screen") for r in held if r.get("screen")}
    held_befores = {r["before"][:160] for r in held}

    seen: set[tuple[str, str]] = set()
    by_kind: dict[str, list[dict]] = {}
    clean_v3_screens: dict[str, tuple[Node, str]] = {}

    for repo in ("mszarski/design-edits-v14-flash", "mszarski/design-edits-v14-flash2", "mszarski/design-edits-v14-train"):
        for r in load_dataset(repo, split="train"):
            if (r.get("screen") and r["screen"] in held_screens) or r["before"][:160] in held_befores:
                continue
            if not r.get("checks") or not r.get("design_system"):
                continue
            ch_clean = strip_redundant_judge_checks(r["checks"], r.get("item_id", ""))
            if '"judge"' in ch_clean:
                continue
            if r["kind"] in ("v3_pattern_copy", "v3_structure"):
                ch_clean = json.dumps(text_or_name(json.loads(ch_clean)))
            key = (r["before"][:160], r["instruction"])
            if key in seen:
                continue
            seen.add(key)
            rc = dict(r)
            rc["checks"] = ch_clean
            by_kind.setdefault(rc["kind"], []).append(rc)
            if rc.get("after"):
                skey = rc.get("screen") or rc["after"][:120]
                if skey not in clean_v3_screens:
                    try:
                        adoc = parse(rc["after"])
                        if sum(1 for _ in walk(adoc)) >= 25:
                            clean_v3_screens[skey] = (adoc, rc["design_system"])
                    except Exception:  # noqa: BLE001
                        pass

    screen_items = list(clean_v3_screens.items())
    rng.shuffle(screen_items)

    synth_copy: list[dict] = []
    modes = ["deep_positional", "deep_positional", "off_system_sibling", "equal_width_row"]
    for idx_c in range(args.n_synth_copy * 8):
        if len(synth_copy) >= args.n_synth_copy or not screen_items:
            break
        sid, (adoc, ds_txt) = screen_items[idx_c % len(screen_items)]
        mode = modes[idx_c % len(modes)]
        it = synthesize_v18_pattern_copy_item(
            adoc, ds_txt, rng,
            item_id=f"v18c_{len(synth_copy):03d}",
            screen_id=str(sid),
            mode=mode,
        )
        if it is not None:
            ckey = (it["before"][:160], it["instruction"])
            if ckey not in seen:
                seen.add(ckey)
                synth_copy.append(it)

    synth_audit: list[dict] = []
    for idx_a in range(args.n_synth_audit * 4):
        if len(synth_audit) >= args.n_synth_audit or not screen_items:
            break
        sid, (adoc, ds_txt) = screen_items[idx_a % len(screen_items)]
        it = synthesize_system_audit_item(
            adoc, ds_txt, rng,
            item_id=f"v18a_{len(synth_audit):03d}",
            screen_id=str(sid),
            scoped=(len(synth_audit) % 2 == 0),
        )
        if it is not None:
            synth_audit.append(it)

    caps = {
        "v3_pattern_copy": 9999,
        "v3_system_audit": 180,
        "v3_structure": 150,
        "v3_goal": 140,
        "v3_multi_step": 140,
        "v3_propagate": 120,
        "v2_consistency": 110,
        "v2_direct": 80,
        "v2_state": 70,
        "v2_structure": 70,
    }
    pool: list[dict] = list(synth_copy) + list(synth_audit)
    for k, items in sorted(by_kind.items()):
        rng.shuffle(items)
        pool.extend(items[: caps.get(k, 80)])
    rng.shuffle(pool)

    out_p = ROOT / args.out_pool
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "prompt", "completion", "before", "after", "kind", "instruction", "orig_instruction",
        "relax", "alts", "refs", "criteria", "design_system", "screen", "checks", "allowed", "source", "item_id",
    ]
    norm_pool = [{c: r.get(c, "") for c in cols} for r in pool]
    out_p.write_text("".join(json.dumps(r) + "\n" for r in norm_pool))
    print(
        f"Built v18 pool: {len(norm_pool)} rows (synth_copy={len(synth_copy)} [{Counter(r['source'] for r in synth_copy)}], "
        f"synth_audit={len(synth_audit)}) -> {out_p}",
        flush=True,
    )
    for k, cnt in sorted(Counter(r["kind"] for r in norm_pool).items()):
        print(f"  {k:22s}: {cnt:4d}", flush=True)

    if args.push_pool:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        tok = os.environ.get("HF_TOKEN") or (tok_path.read_text().strip() if tok_path.exists() else None)
        create_repo(args.push_pool, repo_type="dataset", private=True, exist_ok=True, token=tok)
        Dataset.from_list(norm_pool).push_to_hub(args.push_pool, split="train", private=True, token=tok)
        print(f"Pushed {len(norm_pool)} rows -> {args.push_pool}", flush=True)


if __name__ == "__main__":
    main()
