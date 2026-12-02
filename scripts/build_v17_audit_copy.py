#!/usr/bin/env python3
"""Build the v17 targeted audit + pattern_copy + anchor training pool (100% disjoint from eval_v2, eval_v3, and heldout).

Combines:
  1. All heldout-disjoint v3_system_audit, v3_pattern_copy, v2_consistency, and balanced v3_* / v2_* anchor items from
     mszarski/design-edits-v14-train, mszarski/design-edits-v14-flash, and mszarski/design-edits-v14-flash2.
  2. Deterministically synthesized contrastive v3_system_audit items (both full-screen and section-scoped with
     out-of-scope decoys + protected button/pill/disabled component exceptions) and sibling-exemplar v3_pattern_copy
     items mined from multi-sibling containers on disjoint v14-flash/flash2 screens (seeds 60000+).
  3. Validator-gates every synthesized item: reference passes grade_checks + 0 new lint + 0 DSL violations, unedited
     design fails, and an explicit over-edit / incomplete-copy trap fails grade_checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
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
from design_edit.schema import Node, apply_patch, diff, format_patch, parse, serialize, walk  # noqa: E402


def parse_ds_tokens(ds_text: str) -> dict[str, Any] | None:
    """Extract exact token values from a rendered ``design_system`` block."""
    if not ds_text:
        return None
    m_col = re.search(
        r"Colors: brand (#[0-9A-Fa-f]{6}).*?danger (#[0-9A-Fa-f]{6}), text (#[0-9A-Fa-f]{6}), "
        r"secondary text (#[0-9A-Fa-f]{6}), disabled text (#[0-9A-Fa-f]{6}), border (#[0-9A-Fa-f]{6}), "
        r"surface (#[0-9A-Fa-f]{6}), page (#[0-9A-Fa-f]{6})",
        ds_text,
    )
    m_sp = re.search(r"Spacing scale: ([0-9, ]+)\. Corner radius: (\d+)", ds_text)
    pairs = re.findall(r"(\w+)\s+(\d{1,2})/(\d{3})", ds_text)
    if not (m_col and m_sp and pairs):
        return None
    spacing = sorted(int(x.strip()) for x in m_sp.group(1).split(",") if x.strip().isdigit())
    sizes = sorted({int(sz) for _, sz, _ in pairs})
    return {
        "brand": m_col.group(1).upper(),
        "danger": m_col.group(2).upper(),
        "text": m_col.group(3).upper(),
        "text_secondary": m_col.group(4).upper(),
        "text_disabled": m_col.group(5).upper(),
        "border": m_col.group(6).upper(),
        "surface": m_col.group(7).upper(),
        "page": m_col.group(8).upper(),
        "spacing": spacing,
        "radius": int(m_sp.group(2)),
        "sizes": sizes,
    }


def _node_name(n: Node) -> str:
    return str(n["props"].get("name") or "")


def _protected_ids(doc: Node, tokens: dict[str, Any]) -> set[str]:
    """Identify button/pill/badge/disabled/selected subtrees whose styling intentionally differs from body defaults."""
    prot: set[str] = set()
    special_fills = {tokens["brand"], tokens["danger"]}
    for n, _ in walk(doc):
        p = n["props"]
        nm = _node_name(n).lower()
        fill = str(p.get("fill", "")).upper()
        rad = p.get("radius")
        op = p.get("opacity")
        is_special = (
            fill in special_fills
            or rad == 999
            or (isinstance(op, (int, float)) and op < 1.0)
            or any(k in nm for k in ("button", "btn", "badge", "pill", "chip", "tag", "tab", "toggle", "avatar"))
        )
        if is_special:
            for sub, _ in walk(n):
                prot.add(sub["id"])
    return prot


def _unique_off_scale(val: int, scale: list[int]) -> int | None:
    """Pick an off-scale integer whose strictly nearest element in ``scale`` is uniquely ``val``."""
    scale_set = set(scale)
    for delta in (-2, 2, -1, 1, -3, 3):
        cand = val + delta
        if cand <= 0 or cand in scale_set:
            continue
        dists = sorted((abs(cand - s), s) for s in scale)
        if len(dists) >= 2 and dists[0][0] < dists[1][0] and dists[0][1] == val:
            return cand
    return None


def synthesize_system_audit_item(
    clean_doc: Node,
    ds_text: str,
    rng: random.Random,
    *,
    item_id: str,
    screen_id: str,
    scoped: bool = False,
) -> dict[str, Any] | None:
    """Create a validator-gated ``v3_system_audit`` item with protected component exceptions (and optional scope decoy)."""
    tokens = parse_ds_tokens(ds_text)
    if not tokens:
        return None
    doc_after = copy.deepcopy(clean_doc)
    prot = _protected_ids(doc_after, tokens)

    scope_root = doc_after
    out_of_scope_roots: list[Node] = []
    if scoped:
        named_sections = [
            ch for ch in doc_after.get("children", [])
            if ch["type"] == "frame" and _node_name(ch) and sum(1 for _ in walk(ch)) >= 5
        ]
        if len(named_sections) < 2:
            for ch in doc_after.get("children", []):
                subs = [
                    g for g in ch.get("children", [])
                    if g["type"] == "frame" and _node_name(g) and sum(1 for _ in walk(g)) >= 5
                ]
                if len(subs) >= 2:
                    named_sections = subs
                    break
        if len(named_sections) < 2:
            return None
        scope_root = rng.choice(named_sections)
        out_of_scope_roots = [s for s in named_sections if s["id"] != scope_root["id"]]

    drift_cands: list[tuple[str, str, Any, Any]] = []
    for n, _ in walk(scope_root):
        nid = n["id"]
        if nid == doc_after["id"] or nid in prot:
            continue
        p = n["props"]
        if n["type"] == "frame":
            for sp_prop in ("pad", "gap"):
                v = p.get(sp_prop)
                if isinstance(v, int) and v in tokens["spacing"]:
                    bad = _unique_off_scale(v, tokens["spacing"])
                    if bad is not None:
                        drift_cands.append((nid, sp_prop, v, bad))
            rad = p.get("radius")
            if isinstance(rad, int) and rad == tokens["radius"]:
                bad_r = rad + (2 if rad <= 8 else -3)
                if bad_r > 0 and bad_r != 999:
                    drift_cands.append((nid, "radius", rad, bad_r))
            st = str(p.get("stroke", "")).upper()
            if st == tokens["border"]:
                bad_st = "#CBD5E1" if tokens["border"] != "#CBD5E1" else "#D4D4D8"
                drift_cands.append((nid, "stroke", p["stroke"], bad_st))
        elif n["type"] == "text":
            sz = p.get("size")
            if isinstance(sz, int) and sz in tokens["sizes"]:
                bad_sz = _unique_off_scale(sz, tokens["sizes"])
                if bad_sz is not None and bad_sz >= 11:
                    drift_cands.append((nid, "size", sz, bad_sz))
            col = str(p.get("color", "")).upper()
            if col == tokens["text"]:
                drift_cands.append((nid, "color", p["color"], "#334155" if col != "#334155" else "#27272A"))
            elif col == tokens["text_secondary"]:
                bad_sec = "#78716C" if col != "#78716C" else "#64748B"
                drift_cands.append((nid, "color", p["color"], bad_sec))

    if len(drift_cands) < 3:
        return None
    rng.shuffle(drift_cands)
    chosen: list[tuple[str, str, Any, Any]] = []
    used_nodes: set[str] = set()
    for nid, prop, good_v, bad_v in drift_cands:
        if nid in used_nodes:
            continue
        used_nodes.add(nid)
        chosen.append((nid, prop, good_v, bad_v))
        if len(chosen) >= rng.randint(3, min(5, len(drift_cands))):
            break
    if len(chosen) < 3:
        return None

    doc_before = copy.deepcopy(doc_after)
    by_id_before = {n["id"]: n for n, _ in walk(doc_before)}
    by_id_after = {n["id"]: n for n, _ in walk(doc_after)}
    for nid, prop, _good_v, bad_v in chosen:
        by_id_before[nid]["props"][prop] = bad_v

    decoy_trap_line: str | None = None
    if scoped and out_of_scope_roots:
        for oos in out_of_scope_roots:
            for n, _ in walk(oos):
                if n["id"] in prot or n["type"] != "frame":
                    continue
                if isinstance(n["props"].get("gap"), int) and n["props"]["gap"] in tokens["spacing"]:
                    bad_g = _unique_off_scale(n["props"]["gap"], tokens["spacing"])
                    if bad_g is not None:
                        orig_g = n["props"]["gap"]
                        by_id_before[n["id"]]["props"]["gap"] = bad_g
                        by_id_after[n["id"]]["props"]["gap"] = bad_g
                        decoy_trap_line = f"set {n['id']} gap={orig_g}"
                        break
            if decoy_trap_line:
                break

    if not decoy_trap_line:
        for n, _ in walk(doc_before):
            if n["id"] in prot and n["type"] == "text" and n["props"].get("weight") == 600:
                decoy_trap_line = f"set {n['id']} weight=400"
                break
    if not decoy_trap_line:
        for n, _ in walk(doc_before):
            if n["id"] not in used_nodes and n["id"] != doc_before["id"] and n["type"] == "frame" and "pad" in n["props"]:
                decoy_trap_line = f"set {n['id']} pad=24"
                break
    if not decoy_trap_line:
        return None

    before_str = serialize(doc_before)
    after_str = serialize(doc_after)
    ref_patch = format_patch(diff(doc_before, doc_after))
    if not ref_patch.strip():
        return None

    checks = [{"node": nid, "prop": prop, "eq": good_v} for nid, prop, good_v, _ in chosen]
    allowed = sorted(used_nodes)
    checks_json = json.dumps(checks)
    allowed_json = json.dumps(allowed)

    if not grade_checks(before_str, ref_patch, checks_json, allowed_json, ds_text)["pass"]:
        return None
    if grade_checks(before_str, "", checks_json, allowed_json, ds_text)["pass"]:
        return None
    trap_patch = f"{ref_patch}\n{decoy_trap_line}"
    if grade_checks(before_str, trap_patch, checks_json, allowed_json, ds_text)["pass"]:
        return None
    if new_lint_issues(doc_before, doc_after, ds_text) or dsl_violations(doc_before, doc_after):
        return None

    if scoped:
        sec_name = _node_name(scope_root) or "section"
        instr = (
            f"Do a design-system audit on the '{sec_name}' section only and fix any spacing, radius, type size, "
            f"border, or text color tokens that have drifted. Leave everything outside '{sec_name}' and all "
            f"button/badge/tab states untouched."
        )
    else:
        instr = (
            "Do a design-system pass over this page and snap any drifted spacing, corner radius, type size, border, "
            "or text color values back to our design system. Leave on-system elements and button/badge/tab component "
            "states untouched."
        )

    user_txt = user_message_ds(before_str, ds_text, instr)
    return {
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_txt}],
        "completion": [{"role": "assistant", "content": ref_patch}],
        "before": before_str,
        "after": after_str,
        "kind": "v3_system_audit",
        "instruction": instr,
        "orig_instruction": instr,
        "relax": "[]",
        "alts": "[]",
        "refs": "[]",
        "criteria": json.dumps(["Fix all drifted design-system tokens in scope.", "Nothing unrelated changes."]),
        "design_system": ds_text,
        "screen": screen_id,
        "checks": checks_json,
        "allowed": allowed_json,
        "source": "v17_synth_audit",
        "item_id": item_id,
    }


def _subtree_signature(node: Node) -> tuple | None:
    """Recursive structural + style signature of a candidate repeatable row/card/filter/lesson subtree."""
    style_keys = ("layout", "gap", "pad", "radius", "fill", "stroke", "size", "weight", "color")
    own_props = tuple(sorted((k, v) for k, v in node["props"].items() if k in style_keys))
    ch_sigs = []
    for ch in node.get("children", []):
        cs = _subtree_signature(ch)
        if cs is None:
            return None
        ch_sigs.append(cs)
    return (node["type"], own_props, tuple(ch_sigs))


def _text_leaves(node: Node) -> list[Node]:
    return [n for n, _ in walk(node) if n["type"] == "text" and str(n["props"].get("text", "")).strip()]


def synthesize_pattern_copy_item(
    clean_doc: Node,
    ds_text: str,
    rng: random.Random,
    *,
    item_id: str,
    screen_id: str,
) -> dict[str, Any] | None:
    """Hold out one sibling subtree (row/card/lesson/filter) from a >=3-sibling container so the model must copy exact nested sibling styling."""
    matches: list[tuple[Node, str, str]] = []
    for n, _ in walk(clean_doc):
        if n["type"] != "frame" or not _node_name(n):
            continue
        frame_chs = [c for c in n.get("children", []) if c["type"] == "frame" and 2 <= sum(1 for _ in walk(c)) <= 16]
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
            if any(not (1 <= len(lvs) <= 5) for lvs in leaves_per_ch):
                continue
            if any(any(len(str(t["props"]["text"])) > 65 for t in lvs) for lvs in leaves_per_ch):
                continue
            texts_tuples = [tuple(str(t["props"]["text"]).strip() for t in lvs) for lvs in leaves_per_ch]
            target, prev_grp_sib = grp[-1], grp[-2]
            ch_ids = [c["id"] for c in n["children"]]
            t_pos = ch_ids.index(target["id"])
            if t_pos > 0 and ch_ids[t_pos - 1] == prev_grp_sib["id"] and texts_tuples[-1] not in texts_tuples[:-1]:
                matches.append((n, target["id"], grp[0]["id"]))
    if not matches:
        return None

    parent_after, target_id, exemplar_id = rng.choice(matches)
    pid = parent_after["id"]
    doc_after = copy.deepcopy(clean_doc)
    doc_before = copy.deepcopy(clean_doc)
    p_before = next(n for n, _ in walk(doc_before) if n["id"] == pid)
    t_idx = [c["id"] for c in p_before["children"]].index(target_id)
    prev_sib_id = p_before["children"][t_idx - 1]["id"]
    removed = p_before["children"].pop(t_idx)
    exemplar_node = next(n for n, _ in walk(p_before) if n["id"] == exemplar_id)

    before_str = serialize(doc_before)
    after_str = serialize(doc_after)
    ref_patch = format_patch(diff(doc_before, doc_after))
    if not ref_patch.strip():
        return None

    frame_check_props = {k: v for k, v in removed["props"].items() if k in ("layout", "gap", "pad", "radius", "fill", "stroke")}
    if not frame_check_props:
        return None
    checks: list[dict[str, Any]] = [{"new_node": {"parent": pid, "type": "frame", "props": frame_check_props}, "after": prev_sib_id}]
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
        sub_props = {k: v for k, v in sub["props"].items() if k in ("layout", "gap", "pad", "radius", "fill", "stroke", "w", "h")}
        if sub_props:
            checks.append({"new_node": {"parent": pid, "type": sub["type"], "props": sub_props}})

    allowed_json = json.dumps([pid])
    checks_json = json.dumps(checks)

    if not grade_checks(before_str, ref_patch, checks_json, allowed_json, ds_text)["pass"]:
        return None
    if grade_checks(before_str, "", checks_json, allowed_json, ds_text)["pass"]:
        return None
    # Incomplete-copy trap: strip a checked color/size/pad/gap attribute from one inserted line
    ref_lines = ref_patch.splitlines()
    trap_patch = None
    for idx_l in range(len(ref_lines) - 1, -1, -1):
        for pat in (r"\s+color=#[0-9A-Fa-f]{6}", r"\s+size=\d+", r"\s+pad=\d+", r"\s+gap=\d+", r"\s+radius=\d+"):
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
    if new_lint_issues(doc_before, doc_after, ds_text) or dsl_violations(doc_before, doc_after):
        return None

    container_name = _node_name(parent_after)
    exemplar_name = _node_name(exemplar_node) or "item"
    quoted = ", ".join(f"'{t}'" for t in leaf_texts)
    if t_idx == len(p_before["children"]):
        pos_phrase = f"at the end of '{container_name}'"
    else:
        after_label = _node_name(p_before["children"][t_idx - 1]) or prev_sib_id
        pos_phrase = f"in '{container_name}' right after '{after_label}'"
    instr = (
        f"Add a new entry {pos_phrase} with {quoted}, matching the exact structure and styling "
        f"of the existing '{exemplar_name}' entries."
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
        "criteria": json.dumps([f"Insert new entry under {container_name} matching sibling pattern.", "Nothing unrelated changes."]),
        "design_system": ds_text,
        "screen": screen_id,
        "checks": checks_json,
        "allowed": allowed_json,
        "source": "v17_synth_pattern_copy",
        "item_id": item_id,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heldout-jsonl", default="data/v16_caveling_rl/heldout.jsonl")
    ap.add_argument("--out-pool", default="data/v17_target_pool.jsonl")
    ap.add_argument("--push-pool", default="mszarski/design-edits-v17-pool")
    ap.add_argument("--n-synth-audit", type=int, default=160)
    ap.add_argument("--n-synth-copy", type=int, default=140)
    ap.add_argument("--seed", type=int, default=17)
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
    synth_audit, synth_copy = [], []
    for idx_a in range(args.n_synth_audit * 4):
        if len(synth_audit) >= args.n_synth_audit or not screen_items:
            break
        sid, (adoc, ds_txt) = screen_items[idx_a % len(screen_items)]
        it = synthesize_system_audit_item(
            adoc, ds_txt, rng,
            item_id=f"v17a_{len(synth_audit):03d}",
            screen_id=str(sid),
            scoped=(len(synth_audit) % 2 == 0),
        )
        if it is not None:
            synth_audit.append(it)

    for idx_c in range(args.n_synth_copy * 6):
        if len(synth_copy) >= args.n_synth_copy or not screen_items:
            break
        sid, (adoc, ds_txt) = screen_items[idx_c % len(screen_items)]
        it = synthesize_pattern_copy_item(
            adoc, ds_txt, rng,
            item_id=f"v17c_{len(synth_copy):03d}",
            screen_id=str(sid),
        )
        if it is not None:
            ckey = (it["before"][:160], it["instruction"])
            if ckey not in seen:
                seen.add(ckey)
                synth_copy.append(it)

    # Assemble balanced v17 pool: ALL existing + synthesized audit & pattern_copy, plus strong anchor coverage
    caps = {
        "v3_system_audit": 9999,
        "v3_pattern_copy": 9999,
        "v2_consistency": 140,
        "v3_structure": 150,
        "v3_goal": 150,
        "v3_multi_step": 140,
        "v3_propagate": 120,
        "v2_direct": 100,
        "v2_state": 80,
        "v2_structure": 70,
    }
    pool: list[dict] = list(synth_audit) + list(synth_copy)
    for k, items in sorted(by_kind.items()):
        rng.shuffle(items)
        pool.extend(items[: caps.get(k, 100)])
    rng.shuffle(pool)

    out_p = ROOT / args.out_pool
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "prompt", "completion", "before", "after", "kind", "instruction", "orig_instruction",
        "relax", "alts", "refs", "criteria", "design_system", "screen", "checks", "allowed", "source", "item_id",
    ]
    norm_pool = [{c: r.get(c, "") for c in cols} for r in pool]
    out_p.write_text("".join(json.dumps(r) + "\n" for r in norm_pool))
    print(f"Built v17 pool: {len(norm_pool)} total rows (synth_audit={len(synth_audit)}, synth_copy={len(synth_copy)}) -> {out_p}", flush=True)
    for k, cnt in sorted(Counter(r["kind"] for r in norm_pool).items()):
        print(f"  {k:22s}: {cnt:4d}", flush=True)

    if args.push_pool:
        tok_path = Path.home() / ".cache" / "huggingface" / "token"
        tok = os.environ.get("HF_TOKEN") or (tok_path.read_text().strip() if tok_path.exists() else None)
        create_repo(args.push_pool, repo_type="dataset", private=True, exist_ok=True, token=tok)
        Dataset.from_list(norm_pool).push_to_hub(args.push_pool, split="train", private=True, token=tok)
        print(f"Pushed {len(norm_pool)} rows -> {args.push_pool}", flush=True)


if __name__ == "__main__":
    import os

    main()
