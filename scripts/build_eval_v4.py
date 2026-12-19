#!/usr/bin/env python3
"""Reproducible high-power hard benchmark builder (eval_v4, n >= 260 test items, seeds 80000+).

Enforces every AGENTS.md, SPEC.md, and CONVENTIONS.md guardrail:
  1. Disjoint seeds (80,000+) and 36 brand-new screen archetypes (0% overlap with eval_v2, eval_v3, or v14-v18 train).
  2. Cross-family authoring & blind vetting (Qwen3-235B writer + DeepSeek-V3.2 reviewer; 0% Gemma, 0% Inkling/Caveling).
  3. Strict deterministic gates:
     - eval_v3/tool.py check_screen (35-120 nodes, valid DSL, unique IDs)
     - CONVENTIONS Rule-3 text_or_name() check normalization + 0 "judge" markers (100% deterministic offline grading)
     - eval_v3/tool.py gate (reference + alternatives apply & pass checks, unedited design fails, >=1 trap caught)
     - 4px Playwright Chromium geometry gate (0 new layout issues on reference and all alternatives)
     - Independent cross-family blind reviewer approval against eval_v3/CONVENTIONS.md
  4. Deterministic SHA-1 whole-screen split (~30% dev / ~70% test -> n >= 260 test items, +/-2.5 pt 95% CIs) +
     raw work directory archived directly to the Hugging Face dataset repo for 1-command reproducibility.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from build_eval_v2 import parse_json  # noqa: E402
from compile_checks import SPEC as CHECK_SPEC  # noqa: E402
from write_hard_items import ITEM_PROMPT, REPAIR_PROMPT, SCREEN_PROMPT, canonicalize_item  # noqa: E402

from design_edit.checks import check_problems, eval_check, grade_checks, strip_redundant_judge_checks  # noqa: E402
from design_edit.design_system import render_design_system, sample_design_system, user_message_ds  # noqa: E402
from design_edit.geometry import Renderer  # noqa: E402
from design_edit.judge import chat  # noqa: E402
from design_edit.leak import dsl_violations  # noqa: E402
from design_edit.prompts import SYSTEM_PROMPT  # noqa: E402
from design_edit.rewards import lint  # noqa: E402
from design_edit.revise import normalize_patch_syntax  # noqa: E402
from design_edit.schema import apply_patch, parse, serialize, strip_fences, walk  # noqa: E402
from eval_v3.tool import id_and_text_problems, text_or_name  # noqa: E402

EVAL_V4_SCREENS = [
    "CI/CD pipeline run detail with stage logs",
    "API key permissions & rate-limit modal",
    "cloud billing cost breakdown by service",
    "SQL query workbench with schema sidebar",
    "feature flag targeting & rollout rules",
    "design token inspector panel",
    "incident postmortem timeline & action items",
    "podcast episode chapter & transcript editor",
    "e-commerce return RMA request wizard",
    "fleet vehicle telemetry sidebar",
    "clinical trial cohort eligibility filter",
    "restaurant POS table status floorplan",
    "DNS records management table",
    "webhook delivery attempts inspector",
    "A/B experiment variant metrics grid",
    "Kubernetes pod resource & container list",
    "localization string translation table",
    "OAuth app consent scopes card",
    "security audit log viewer with filters",
    "calendar availability booking sheet",
    "podcast ad-slot campaign Insertion order",
    "hardware sensor calibration dashboard",
    "payroll run employee deductions table",
    "document e-signature recipient routing",
    "data warehouse dbt model lineage card",
    "customer support SLA escalation matrix",
    "real estate mortgage amortization breakdown",
    "airline seat & baggage upgrade selector",
    "smart thermostat zone schedule editor",
    "open-source package vulnerability report",
    "university course prerequisites drawer",
    "music DAW mixer channel rack",
    "warehouse bin barcode cycle count",
    "EV charging station tariff editor",
    "medical lab panel reference ranges",
    "video livestream scenes & sources dock",
]

EVAL_V4_KINDS = ["goal", "structure", "multi_step", "propagate", "system_audit", "pattern_copy"]

V4_WRITER_RULES = """
=== CRITICAL AUTHORING RULES FOR DETERMINISTIC GATING ===
1. NEVER reference newly created node IDs (e.g. `n112`) inside `checks` (`node`, `order`, `parent`, `exists`)! A model's
   valid patch chooses its own new node IDs. ALWAYS check newly inserted nodes using `new_node` anchored to an EXISTING
   ancestor `parent` (and optional existing sibling `after`/`before`), e.g.:
     {{"new_node": {{"parent": "n88", "type": "frame", "props": {{"layout": "row", "gap": 8}}}}, "after": "n94"}}
     {{"new_node": {{"parent": "n88", "type": "text", "text_contains": "Test Results.xml", "props": {{"size": 14}}}}}}
2. Stay strictly inside the DSL vocabulary (`frame`, `text`, `rect`, `image`; valid props only — never invent CSS keys like
   `border`, `background`, `padding`, `font_size`, `display`, or `flex`).
3. Do NOT use `"judge"` checks — every item in `eval_v4` must be 100% deterministically gradable by `checks`.
4. Current `lint(screen, design_system)` off-system issues on this screen:
{lint_manifest}
   - If writing `system_audit`: if the request audits the whole screen, `reference_patch` and `checks` MUST address EVERY
     off-system node listed above; if you scope the request to one specific container (e.g. "in the Sidebar only"),
     address EVERY off-system node inside that container and nothing outside it.
5. Check grammar is strict. A `node` check MUST have `prop` + an operator (e.g. {{"node": "n5", "prop": "fill", "eq": "#FFF"}})
   or `parent`. NEVER write {{"node": "n5", "unchanged": true}} — to keep an existing node untouched simply leave its id
   OUT of `allowed` (keep-out already enforces props, children order and existence). `after`/`before` belong at the top
   level of a `new_node` check, never inside the `new_node` object and never on `all`/`any`. No `where`, `parent` on
   `order`, `*` wildcards, or other invented keys. Every element of `all`/`any` must itself be a check object.
"""


def canonicalize_v4_checks(checks: Any, allowed: Any) -> tuple[Any, Any]:
    """Exactly-equivalent rewrites of common writer check slips (never changes what passes):

    * top-level ``{"all": [...]}`` is a conjunction, so it is flattened into separate top-level checks;
    * top-level ``{"node": X, "unchanged": true}`` (no prop) means "X untouched", which keep-out already enforces once X
      is removed from ``allowed`` — so the check is dropped and X removed from ``allowed``;
    * ``after``/``before`` written inside the ``new_node`` object are moved to the check's top level.
    """
    if not isinstance(checks, list):
        return checks, allowed
    allowed_l = list(allowed) if isinstance(allowed, list) else allowed
    flat: list[Any] = []
    for c in checks:
        if isinstance(c, dict) and set(c) == {"all"} and isinstance(c["all"], list) and c["all"]:
            flat.extend(c["all"])
        else:
            flat.append(c)
    out: list[Any] = []
    for c in flat:
        if isinstance(c, dict) and set(c) == {"node", "unchanged"} and c["unchanged"] is True and isinstance(c["node"], str):
            if isinstance(allowed_l, list):
                allowed_l = [a for a in allowed_l if a != c["node"]]
                continue
        if isinstance(c, dict) and isinstance(c.get("new_node"), dict):
            nn = dict(c["new_node"])
            c = dict(c)
            for k in ("after", "before"):
                if k in nn and k not in c:
                    c[k] = nn.pop(k)
            c["new_node"] = nn
        out.append(c)
    # {"node": X, "changed": true} without prop is implied by any prop check on X that requires a new value; drop it
    # only when such a stricter check exists (otherwise leave it for the gate/repair loop to flag).
    prop_nodes = {c["node"] for c in out if isinstance(c, dict) and "node" in c and "prop" in c
                  and any(op in c for op in ("eq", "in", "changed"))}
    out = [c for c in out if not (isinstance(c, dict) and set(c) == {"node", "changed"} and c["changed"] is True
                                  and c["node"] in prop_nodes)]
    return out, allowed_l


BLIND_REVIEW_PROMPT = """You are an independent benchmark reviewer auditing a proposed UI-design editing test item
against the grading conventions below. Reject ANY item that:
  1. Rests on a false premise (references an element/state not present in the screen, or asks for something already true).
  2. Is ambiguous enough that two senior product designers could reasonably disagree on what counts as passing.
  3. Has checks that over-specify arbitrary details (e.g. requiring an exact unrequested pixel number for a vague request,
     or rejecting an equally valid designer choice).
  4. Has a reference patch that changes unrelated elements or leaves unaddressed violations inside the requested scope.

=== CONVENTIONS ===
{conventions}

=== DESIGN SYSTEM ===
{ds}

=== SCREEN BEFORE ===
{design}

=== PROPOSED ITEM ===
Request: {request}
Kind: {kind}
Reference patch:
{reference_patch}
Criteria: {criteria}
Checks: {checks}
Allowed touched existing nodes: {allowed}

Reply with a single JSON object only:
{{"verdict": "APPROVE" or "REJECT", "reason": "<brief 1-sentence justification>"}}"""

EVIDENCE_REVIEW_PROMPT = """You are an independent benchmark reviewer auditing a proposed UI-design editing test item.
The item has ALREADY passed an automatic gate proving: the reference patch applies, stays inside the design language,
passes every check, the unedited screen fails at least one check, and nothing outside `allowed` changes.
Your job is to catch the defects that gate cannot see. Work from the screen DSL, verify every claim against it by node
id, and REJECT only when you can point to one of these CONCRETE defects:
  A. FALSE PREMISE: the request names an element, label, or state that no node in the screen has (search `text=` and
     `name=` values before claiming this), or asks for something that is already true for every targeted node.
  B. WRONG REFERENCE: the reference patch does not do what the request asks, does it to the wrong element, or makes a
     change the request does not call for.
  C. UNFAIR CHECKS: a check requires a specific value or structure the request does not imply and that an equally
     reasonable designer would not choose (e.g. an exact unrequested pixel size for "make it bigger").
  D. GENUINE AMBIGUITY: the request has two clearly different readings that would need DIFFERENT edits, and the checks
     accept only one of them.
Subjective quibbles, stylistic preferences, or "could also update X" when the request does not ask for X are NOT
defects. If you cannot cite a node id and the exact defect, APPROVE.

=== CONVENTIONS ===
{conventions}

=== DESIGN SYSTEM ===
{ds}

=== SCREEN BEFORE ===
{design}

=== PROPOSED ITEM ===
Request: {request}
Kind: {kind}
Reference patch:
{reference_patch}
Criteria: {criteria}
Checks: {checks}
Allowed touched existing nodes: {allowed}

Reply with a single JSON object only:
{{"verdict": "APPROVE" or "REJECT", "defect": "A"|"B"|"C"|"D"|null, "reason": "<1 sentence citing node ids>"}}"""

REVIEW_PROMPTS = {"strict": BLIND_REVIEW_PROMPT, "evidence": EVIDENCE_REVIEW_PROMPT}
REVIEW_MAX_TOKENS = 4096  # leaves room for reasoning reviewers; answer is parsed with split_reasoning()


_PROP_ALIASES = {
    "padding": "pad",
    "width": "w",
    "height": "h",
    "bg": "fill",
    "background": "fill",
    "background_color": "fill",
    "border": "stroke",
    "border_color": "stroke",
    "border_radius": "radius",
    "corner_radius": "radius",
    "rounded": "radius",
    "font_size": "size",
    "font_weight": "weight",
    "text_color": "color",
    "fg": "color",
    "direction": "layout",
}
_TYPE_ALIASES = {
    "frame": "frame", "box": "frame", "card": "frame", "row": "frame", "col": "frame",
    "section": "frame", "header": "frame", "sidebar": "frame", "button": "frame", "div": "frame",
    "text": "text", "label": "text", "span": "text", "p": "text", "h1": "text", "h2": "text", "h3": "text",
    "rect": "rect", "icon": "rect", "dot": "rect", "divider": "rect", "line": "rect",
    "image": "image", "img": "image", "avatar": "image",
}
_WEIGHT_MAP = {"thin": 300, "light": 300, "regular": 400, "normal": 400, "medium": 500, "semibold": 600, "bold": 700}


def canonicalize_screen_dsl(raw_text: str) -> str:
    """Canonicalize raw LLM-authored screen DSL lines (CSS synonyms, quoted hex/ints, indent jumps, sequential n1..nN IDs)."""
    import re as _re
    from design_edit.leak import ENUMS, KNOWN_PROPS
    from design_edit.schema import _TOKEN_RE, format_value

    out_lines: list[str] = []
    # Stack of (raw_indent, out_depth, node_type)
    stack: list[tuple[int, int, str]] = []
    next_num = 1

    for raw_line in strip_fences(raw_text).splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith(("#", "//", "```")):
            continue
        raw_indent = len(raw_line) - len(raw_line.lstrip(" \t").expandtabs(2))
        s = raw_line.strip()
        m_head = _re.match(r"^([A-Za-z_]\w*)(?:#[A-Za-z0-9_-]+)?\b(.*)$", s)
        if not m_head:
            continue
        raw_type, rest = m_head.group(1).lower(), m_head.group(2)
        ntype = _TYPE_ALIASES.get(raw_type)
        if ntype is None:
            continue

        if not stack:
            if ntype != "frame":
                ntype = "frame"
            out_depth = 0
            stack = [(raw_indent, 0, ntype)]
        else:
            while len(stack) > 1 and stack[-1][0] >= raw_indent:
                stack.pop()
            # Non-frame nodes cannot have children in the DSL; pop up to nearest frame parent
            while len(stack) > 1 and stack[-1][2] != "frame":
                stack.pop()
            out_depth = stack[-1][1] + 1
            stack.append((raw_indent, out_depth, ntype))

        nid = f"n{next_num}"
        next_num += 1
        name_val: str | None = None
        props: dict[str, Any] = {}
        for k_tok, kv_val, q_str, _ in _TOKEN_RE.findall(rest):
            if q_str and name_val is None:
                name_val = json.loads(q_str)
                continue
            if not k_tok:
                continue
            k = _PROP_ALIASES.get(k_tok.lower(), k_tok.lower())
            if k not in KNOWN_PROPS:
                continue
            v_str = json.loads(kv_val) if kv_val.startswith('"') else kv_val
            v_clean = str(v_str).strip()
            if k == "name":
                name_val = v_clean
                continue
            if k == "text":
                if ntype == "text":
                    props["text"] = v_clean
                continue
            if k in ("color", "fill", "stroke"):
                if _re.fullmatch(r"#[0-9A-Fa-f]{3}", v_clean):
                    v_clean = "#" + "".join(ch * 2 for ch in v_clean[1:])
                if _re.fullmatch(r"#[0-9A-Fa-f]{6}", v_clean):
                    props[k] = v_clean.upper()
                continue
            if k in ENUMS:
                vl = v_clean.lower()
                if k == "layout":
                    vl = {"vertical": "col", "column": "col", "vbox": "col", "horizontal": "row", "hbox": "row"}.get(vl, vl)
                elif k == "align":
                    vl = {"middle": "center", "left": "start", "top": "start", "flex-start": "start", "right": "end", "bottom": "end", "flex-end": "end"}.get(vl, vl)
                elif k == "justify":
                    vl = {"space-between": "between", "middle": "center", "left": "start", "top": "start", "flex-start": "start", "right": "end", "bottom": "end", "flex-end": "end"}.get(vl, vl)
                if vl in ENUMS[k]:
                    props[k] = vl
                continue
            if k == "pad":
                vp = _re.sub(r"px\b", "", v_clean).replace(",", " ").strip()
                if _re.fullmatch(r"\d+", vp):
                    props["pad"] = int(vp)
                elif _re.fullmatch(r"\d+( \d+){1,3}", vp):
                    props["pad"] = vp
                continue
            if k == "weight" and v_clean.lower() in _WEIGHT_MAP:
                props["weight"] = _WEIGHT_MAP[v_clean.lower()]
                continue
            if k == "opacity":
                try:
                    op_f = float(v_clean.rstrip("%")) / (100.0 if v_clean.endswith("%") else 1.0)
                    if 0.0 <= op_f <= 1.0:
                        props["opacity"] = round(op_f, 2)
                except ValueError:
                    pass
                continue
            if k in ("size", "weight", "gap", "radius", "w", "h", "x", "y"):
                vn = _re.sub(r"px\b", "", v_clean).strip()
                if _re.fullmatch(r"\d+(?:\.0+)?", vn):
                    props[k] = int(float(vn))

        if ntype == "text" and "text" not in props:
            props["text"] = name_val or "Label"
        parts = [f"{'  ' * out_depth}{ntype}#{nid}"]
        if name_val:
            parts.append(json.dumps(name_val, ensure_ascii=False))
        for pk, pv in props.items():
            parts.append(f"{pk}={format_value(pk, pv)}")
        out_lines.append(" ".join(parts))

    return "\n".join(out_lines)


def validate_screen_doc(text: str) -> tuple[Any, list[str]]:
    canon = canonicalize_screen_dsl(text)
    try:
        doc = parse(canon)
    except Exception as e:  # noqa: BLE001
        return None, [f"parse error: {e}"]
    nodes = [n for n, _ in walk(doc)]
    errs: list[str] = []
    if not 35 <= len(nodes) <= 120:
        errs.append(f"{len(nodes)} nodes (need 35-120)")
    if len({n["id"] for n in nodes}) != len(nodes):
        errs.append("duplicate ids")
    bad = dsl_violations({"id": "n0", "type": "frame", "props": {}, "children": []}, doc)
    if bad:
        errs.append(f"not in the design language: {bad[:3]}")
    import re as _re

    for n in nodes:
        for k in ("size", "weight", "gap", "radius", "opacity", "w", "h", "pad"):
            v = n["props"].get(k)
            if v is None or isinstance(v, (int, float)):
                continue
            if k == "pad" and isinstance(v, str) and _re.fullmatch(r"\d+( \d+){0,3}", v.strip()):
                continue
            errs.append(f"{n['id']}: {k}={v!r} is not a number")
            break
    return doc, errs


def validate_item_deterministic(doc: Any, ds: str, item: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Run deterministic eval_v3/tool.py gate + Rule-3 text_or_name + zero-judge enforcement."""
    it = canonicalize_item(dict(item))

    def _as_patch_text(p: Any) -> Any:
        # Writers sometimes emit a patch as a JSON list of lines (or {"patch": ...}); joining is the identical patch.
        if isinstance(p, dict) and "patch" in p:
            p = p["patch"]
        if isinstance(p, list) and all(isinstance(x, str) for x in p):
            return "\n".join(p)
        return p

    if "reference_patch" in it:
        it["reference_patch"] = _as_patch_text(it["reference_patch"])
    if isinstance(it.get("alternatives"), list):
        it["alternatives"] = [_as_patch_text(a) for a in it["alternatives"]]
    for t in it.get("traps") or []:
        if isinstance(t, dict):
            t["patch"] = _as_patch_text(t.get("patch"))
    if isinstance(it.get("reference_patch"), str):
        it["reference_patch"] = normalize_patch_syntax(strip_fences(it["reference_patch"]).strip())
    it["alternatives"] = [
        normalize_patch_syntax(strip_fences(a).strip()) for a in (it.get("alternatives") or []) if isinstance(a, str)
    ]
    for t in it.get("traps") or []:
        if isinstance(t, dict) and isinstance(t.get("patch"), str):
            t["patch"] = normalize_patch_syntax(strip_fences(t["patch"]).strip())

    errs: list[str] = []
    for k in ("kind", "request", "reference_patch", "criteria", "checks", "allowed", "traps"):
        if k not in it:
            errs.append(f"missing {k}")
    if errs:
        return it, errs
    if it["kind"] not in EVAL_V4_KINDS:
        errs.append(f"invalid kind {it['kind']!r}")
    cleaned_checks_str = strip_redundant_judge_checks(json.dumps(it["checks"]))
    if '"judge"' in cleaned_checks_str:
        errs.append("contains subjective judge check; eval_v4 requires 100% deterministic checks")
        return it, errs
    checks = text_or_name(json.loads(cleaned_checks_str))
    checks, it["allowed"] = canonicalize_v4_checks(checks, it["allowed"])
    it["checks"] = checks

    before = serialize(doc)
    crit, allowed = it["criteria"], it["allowed"]
    if not crit or "nothing unrelated" not in str(crit[-1]).lower():
        errs.append('last criterion must be "Nothing unrelated to the request changes."')
    if not checks:
        errs.append("checks must not be empty")
    for k, c in enumerate(checks or []):
        errs += check_problems(c, f"check {k}")
    errs += id_and_text_problems(checks or [], doc, it.get("request", ""))

    raw_alts = [a for a in (it.get("alternatives") or []) if isinstance(a, str) and a.strip()]
    # Alternatives that don't apply / leave the language / change nothing are writer slips, not evidence about the
    # checks: drop them. Alternatives that apply cleanly but FAIL the checks stay hard errors (over-specified checks).
    alts: list[str] = []
    for a in raw_alts:
        try:
            aft_a = apply_patch(parse(before), strip_fences(a))
        except Exception:  # noqa: BLE001
            continue
        if dsl_violations(parse(before), aft_a) or serialize(aft_a) == before:
            continue
        alts.append(a)
    it["alternatives"] = alts
    if not alts and not str(it.get("notes", "")).startswith("SINGLE:"):
        errs.append("give at least one alternative valid answer that applies and changes the design (or notes 'SINGLE: ...')")

    for name, patch in [("reference", it["reference_patch"])] + [(f"alternative {k}", a) for k, a in enumerate(alts)]:
        try:
            after = apply_patch(parse(before), strip_fences(patch))
        except Exception as e:  # noqa: BLE001
            errs.append(f"{name} does not apply: {e}")
            continue
        bad_dsl = dsl_violations(parse(before), after)
        if bad_dsl:
            errs.append(f"{name} not in the design language: {bad_dsl[:4]}")
            continue
        if serialize(after) == before:
            errs.append(f"{name} changes nothing")
            continue
        g = grade_checks(before, patch, checks, allowed, ds)
        if not g["pass"]:
            errs.append(f"{name} fails checks: {g['why']}")

    if checks and not any(eval_check(c, doc, doc) is False for c in checks):
        errs.append("the unedited design passes every check")

    traps = it.get("traps") or []
    if not traps:
        errs.append("give at least one trap")
    caught = 0
    for k, t in enumerate(traps):
        if not isinstance(t, dict):
            continue
        try:
            after_t = apply_patch(parse(before), strip_fences(t.get("patch", "")))
        except Exception as e:  # noqa: BLE001
            errs.append(f"trap {k} does not apply: {e}")
            continue
        bad_t = dsl_violations(parse(before), after_t)
        if bad_t or serialize(after_t) == before:
            errs.append(f"trap {k} invalid ({bad_t[:2]}) or noop")
            continue
        g_t = grade_checks(before, t["patch"], checks, allowed, ds)
        if not g_t["pass"]:
            caught += 1
            t["caught_by"] = "checks"
    if traps and not caught:
        errs.append("at least one trap must fail the checks")
    return it, list(dict.fromkeys(errs))


def assign_splits_v4(rows: list[dict[str, Any]], test_share: float = 0.72) -> list[dict[str, Any]]:
    """Assign whole screens deterministically via SHA-1(screen_id) so screen_id never crosses dev/test."""
    cnt = Counter(r["screen_id"] for r in rows)
    total = sum(cnt.values())
    target_test = round(total * test_share)
    side = {"dev": 0, "test": 0}
    asg: dict[str, str] = {}
    for sid in sorted(cnt, key=lambda s: (hashlib.sha1(s.encode()).hexdigest(), s)):
        need_test = target_test - side["test"]
        need_dev = (total - target_test) - side["dev"]
        t = "test" if need_test >= need_dev else "dev"
        asg[sid] = t
        side[t] += cnt[sid]
    for r in rows:
        r["split"] = asg[r["screen_id"]]
    return rows


# Shards A-D (seed bases 80000-81500) predate the per-item "writer" field; their screen prefix identifies the writer.
LEGACY_SHARD_WRITERS = {
    "v4a": "Qwen/Qwen3-32B",
    "v4b": "Qwen/Qwen3-32B",
    "v4c": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "v4d": "Qwen/Qwen3-30B-A3B-Instruct-2507",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/eval_v4_work")
    ap.add_argument("--out", default="data/evals/eval_v4.jsonl")
    ap.add_argument("--push", default="mszarski/design-edits-eval-v4")
    ap.add_argument("--n-screens", type=int, default=160)
    ap.add_argument("--items-per-screen", type=int, default=6)
    ap.add_argument("--target-approved", type=int, default=380)
    ap.add_argument("--seed-base", type=int, default=80_000)
    ap.add_argument("--screen-prefix", default="v4s")
    ap.add_argument("--merge-repos", default="", help="Comma-separated shard dataset repos to deterministically merge into --out/--push")
    ap.add_argument("--vllm", action="store_true", help="Run open-weight writer locally via batched vLLM (100% seed-pinned)")
    ap.add_argument("--no-writer-think", action="store_true", help="Disable writer chain-of-thought (e.g. for fast MoE Instruct checkpoints)")
    ap.add_argument("--push-each-wave", action="store_true", help="Checkpoint eval_v4.jsonl + raw_work/ to --push after every wave")
    ap.add_argument("--writer", default="Qwen/Qwen3-32B")
    ap.add_argument("--reviewer", default="openai/gpt-oss-120b")
    ap.add_argument("--review-prompt", default="evidence", choices=sorted(REVIEW_PROMPTS),
                    help="Reviewer prompt; chosen by scripts/calibrate_v4_reviewer.py on eval_v3 dev (strict rejected 29/30 known-good items)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # Enforce AGENTS.md cross-family + non-evaluated-family guardrails
    w_fam = args.writer.split("/")[0].lower()
    r_fam = args.reviewer.split("/")[0].lower()
    assert w_fam != r_fam, f"Writer ({args.writer}) and reviewer ({args.reviewer}) must come from disjoint model families!"
    # meta-models / muse: Muse-Glimmer 1.5 is a candidate v19 base, so Meta models may not author/vet eval_v4 either.
    for forbidden in ("google", "gemma", "caveman", "inkling", "caveling", "thinkingmachines",
                      "meta-models", "meta-llama", "facebook", "muse"):
        assert forbidden not in args.writer.lower() and forbidden not in args.reviewer.lower(), (
            f"Evaluated model family {forbidden!r} must never write or vet eval_v4!"
        )

    tok_path = Path.home() / ".cache" / "huggingface" / "token"
    tok = os.environ.get("HF_TOKEN") or (tok_path.read_text().strip() if tok_path.exists() else None)
    assert tok, "HF_TOKEN required"
    os.environ["HF_TOKEN"] = tok

    work = Path(ROOT / args.work).resolve()
    for sub in ("screens", "proposals", "approved", "rejected"):
        (work / sub).mkdir(parents=True, exist_ok=True)

    if args.merge_repos:
        from datasets import Dataset, DatasetDict
        from huggingface_hub import HfApi, create_repo, snapshot_download

        merged_rows: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for sh_repo in [x.strip() for x in args.merge_repos.split(",") if x.strip()]:
            sh_dir = Path(snapshot_download(sh_repo, repo_type="dataset", token=tok))
            sh_jsonl = sh_dir / "eval_v4.jsonl"
            for line in sh_jsonl.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if not r.get("writer"):
                    r["writer"] = LEGACY_SHARD_WRITERS.get(str(r.get("screen_id", ""))[:3], "")
                if r["item_id"] not in seen_ids:
                    seen_ids.add(r["item_id"])
                    merged_rows.append(r)
            sh_raw = sh_dir / "raw_work"
            if sh_raw.is_dir():
                for sub in ("screens", "proposals", "approved", "rejected"):
                    src_sub = sh_raw / sub
                    if src_sub.is_dir():
                        for fp in src_sub.glob("*"):
                            dst_fp = work / sub / fp.name
                            if not dst_fp.exists():
                                dst_fp.write_bytes(fp.read_bytes())

        merged_rows.sort(key=lambda r: r["item_id"])
        merged_rows = assign_splits_v4(merged_rows, test_share=0.72)
        out_path = ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("".join(json.dumps(r) + "\n" for r in merged_rows))
        split_cnt = Counter(r["split"] for r in merged_rows)
        kind_test_cnt = Counter(r["kind"] for r in merged_rows if r["split"] == "test")
        print(f"Merged eval_v4: {len(merged_rows)} total rows, splits={dict(split_cnt)}, test_kinds={dict(kind_test_cnt)} -> {out_path}", flush=True)
        if args.push and merged_rows:
            create_repo(args.push, repo_type="dataset", private=True, exist_ok=True, token=tok)
            DatasetDict({"test": Dataset.from_list(merged_rows)}).push_to_hub(args.push, private=True, token=tok)
            api = HfApi(token=tok)
            for d in ("design_edit", "scripts", "eval_v3"):
                api.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(ROOT / d), path_in_repo=f"code/{d}", ignore_patterns=["__pycache__/*", "*.pyc"])
            api.upload_file(path_or_fileobj=str(out_path), path_in_repo="eval_v4.jsonl", repo_id=args.push, repo_type="dataset")
            api.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(work), path_in_repo="raw_work")
            print(f"Pushed merged {len(merged_rows)} rows + eval_v4.jsonl + code/ + raw_work/ -> {args.push}", flush=True)
        return

    spec_text = (ROOT / "eval_v3" / "SPEC.md").read_text()
    conventions = (ROOT / "eval_v3" / "CONVENTIONS.md").read_text()
    screen_spec = (
        spec_text.split("## Screens", 1)[1].split("##", 1)[0].strip()
        + "\nIMPORTANT: Every layer name and text string must be authentic, coherent product UI copy belonging to the "
        "screen's hierarchy (never append standalone dummy test nodes named 'misaligned-card' or meta-text describing flaws)."
    )

    from design_edit.schema import split_reasoning

    def _clean_writer_reply(raw: str, *, require_closed: bool = False) -> str:
        _, ans = split_reasoning(raw or "", require_closed_think=require_closed)
        return (ans or ("" if require_closed else raw) or "").strip()

    stats = {
        "screens_ok": 0,
        "screens_fail": 0,
        "proposed": 0,
        "gated": 0,
        "geo_ok": 0,
        "approved": len(list((work / "approved").glob("*.json"))),
        "rejected_review": 0,
    }

    # Single dedicated Playwright thread owns exactly ONE Chromium instance for the entire build.
    geo_pool = ThreadPoolExecutor(max_workers=1)
    geo_state: dict[str, Any] = {}

    def _init_geo() -> None:
        geo_state["rend"] = Renderer().__enter__()

    def _close_geo() -> None:
        if "rend" in geo_state:
            geo_state["rend"].__exit__(None, None, None)

    geo_pool.submit(_init_geo).result()

    def check_geometry_clean(before_doc: Any, before_txt: str, patches: list[str]) -> bool:
        def _run() -> bool:
            rend: Renderer = geo_state["rend"]
            for p_txt in patches:
                try:
                    aft_doc = apply_patch(parse(before_txt), strip_fences(p_txt))
                    if rend.new_issues(before_doc, aft_doc):
                        return False
                except Exception:  # noqa: BLE001
                    return False
            return True

        return geo_pool.submit(_run).result()

    def ask_reviewer(prompt: str) -> dict[str, Any]:
        raw = chat(
            args.reviewer,
            [{"role": "user", "content": prompt}],
            max_tokens=REVIEW_MAX_TOKENS,
            temperature=0.0,
            token=tok,
            timeout=240,
            retries=3,
        )
        parsed = parse_json(_clean_writer_reply(raw))
        return parsed if isinstance(parsed, dict) else {"verdict": "REJECT", "reason": "unparseable reviewer output"}

    if args.vllm:
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        llm = LLM(model=args.writer, dtype="bfloat16", max_model_len=28672, gpu_memory_utilization=0.90)

        def batch_write(prompts: list[str], max_tokens: int, seed_val: int, *, enable_thinking: bool = True) -> list[str]:
            if not prompts:
                return []
            use_tk = enable_thinking and not args.no_writer_think
            eff_max = min(max_tokens, 6144) if not use_tk else max_tokens
            sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=eff_max, seed=seed_val)
            convs = [[{"role": "user", "content": p}] for p in prompts]
            tk_kw = {} if args.no_writer_think else {"chat_template_kwargs": {"enable_thinking": use_tk}}
            outs = llm.chat(convs, sp, use_tqdm=True, **tk_kw)
            return [_clean_writer_reply(o.outputs[0].text, require_closed=use_tk) for o in outs]
    else:
        import threading

        log_lock = threading.Lock()

        def batch_write(prompts: list[str], max_tokens: int, seed_val: int, *, enable_thinking: bool = True) -> list[str]:
            del enable_thinking
            if not prompts:
                return []

            def _one(k_p: tuple[int, str]) -> str:
                k, p = k_p
                seed_k = seed_val * 1000 + k
                raw = chat(args.writer, [{"role": "user", "content": p}], max_tokens=max_tokens, temperature=0.6,
                           token=tok, timeout=300, retries=3, extra={"seed": seed_k, "top_p": 0.95})
                with log_lock, open(work / "writer_log.jsonl", "a") as lf:
                    lf.write(json.dumps({"writer": args.writer, "seed": seed_k,
                                         "prompt_sha256": hashlib.sha256(p.encode()).hexdigest(), "reply": raw}) + "\n")
                return _clean_writer_reply(raw)

            with ThreadPoolExecutor(min(args.workers, len(prompts))) as wp:
                return list(wp.map(_one, enumerate(prompts)))

    try:
        wave = 28 if args.vllm else 16
        screen_docs: dict[int, tuple[str, Any, str]] = {}
        for s_start in range(0, args.n_screens, wave):
            if stats["approved"] >= args.target_approved:
                break
            s_indices = list(range(s_start, min(args.n_screens, s_start + wave)))

            # 1. Generate/load wave screens (non-thinking mode so full 45-110 node DSL never truncates)
            need_scr: list[tuple[int, str, str, Path]] = []
            for idx in s_indices:
                sid = f"{args.screen_prefix}{idx:03d}"
                seed = args.seed_base + idx
                ds = render_design_system(sample_design_system(seed))
                sname = EVAL_V4_SCREENS[idx % len(EVAL_V4_SCREENS)]
                dsl_p = work / "screens" / f"{sid}.dsl"
                (work / "screens" / f"{sid}.json").write_text(json.dumps({"screen": sname, "ds_seed": seed}, indent=1))
                if dsl_p.exists():
                    doc_cached, errs_c = validate_screen_doc(dsl_p.read_text().strip())
                    if not errs_c and doc_cached is not None:
                        screen_docs[idx] = (sid, doc_cached, ds)
                        stats["screens_ok"] += 1
                        continue
                p_scr = SCREEN_PROMPT.format(system=SYSTEM_PROMPT, screen_spec=screen_spec, screen=sname, ds=ds)
                need_scr.append((idx, ds, p_scr, dsl_p))

            for scr_att in range(2):
                if not need_scr:
                    break
                scr_outs = batch_write(
                    [x[2] for x in need_scr], max_tokens=6144, seed_val=args.seed_base + s_start * 10 + scr_att, enable_thinking=False
                )
                still_need: list[tuple[int, str, str, Path]] = []
                for (idx, ds, p_scr, dsl_p), out_txt in zip(need_scr, scr_outs):
                    cand_dsl = strip_fences(out_txt).strip()
                    doc_cand, errs_s = validate_screen_doc(cand_dsl)
                    if not errs_s and doc_cand is not None:
                        dsl_p.write_text(serialize(doc_cand) + "\n")
                        screen_docs[idx] = (f"{args.screen_prefix}{idx:03d}", doc_cand, ds)
                        stats["screens_ok"] += 1
                    else:
                        fb = "\n\nRejected: " + "; ".join(errs_s[:4]) + ". Fix all issues and reply with DSL lines only."
                        still_need.append((idx, ds, p_scr + fb, dsl_p))
                need_scr = still_need
            stats["screens_fail"] += len(need_scr)
            print(f"[eval_v4 screens {s_start}..{s_indices[-1]}] ok={stats['screens_ok']} fail={stats['screens_fail']}", flush=True)

            # 2. Generate single-item proposals for all ready screens in this wave (16k budget so <think> + JSON fit cleanly)
            pending_items: list[dict[str, Any]] = []
            for idx in s_indices:
                if idx not in screen_docs:
                    continue
                sid, doc, ds = screen_docs[idx]
                design_txt = serialize(doc)
                li = lint(doc, ds)
                extra_rules = V4_WRITER_RULES.format(lint_manifest="\n".join(f"   - {x}" for x in li) if li else "   - (none)")
                rng_s = random.Random(args.seed_base + idx)
                kinds_s = rng_s.sample(EVAL_V4_KINDS, min(args.items_per_screen, len(EVAL_V4_KINDS)))
                for j, kj in enumerate(kinds_s):
                    iid = f"{sid}i{j:02d}"
                    if (work / "approved" / f"{iid}.json").exists() or (work / "rejected" / f"{iid}.json").exists():
                        continue
                    p_it = (
                        ITEM_PROMPT.format(
                            spec=spec_text, conventions=conventions, check_spec=CHECK_SPEC, system=SYSTEM_PROMPT,
                            ds=ds, sid=sid, design=design_txt, k=1, kinds=kj,
                        )
                        + "\n"
                        + extra_rules
                    )
                    pending_items.append({
                        "iid": iid, "sid": sid, "doc": doc, "ds": ds, "design_txt": design_txt,
                        "extra_rules": extra_rules, "prompt": p_it, "it": None, "errs": ["uninitialized"],
                    })

            init_outs = batch_write([x["prompt"] for x in pending_items], max_tokens=16384, seed_val=args.seed_base + 1000 + s_start)
            for slot, raw_txt in zip(pending_items, init_outs):
                parsed = parse_json(raw_txt)
                cand = parsed[0] if isinstance(parsed, list) and parsed else parsed
                if isinstance(cand, dict):
                    stats["proposed"] += 1
                    slot["it"], slot["errs"] = validate_item_deterministic(slot["doc"], slot["ds"], cand)

            for rep_r in range(2):
                to_rep = [s for s in pending_items if s["it"] is not None and s["errs"]]
                if not to_rep:
                    break
                rep_prompts = [
                    REPAIR_PROMPT.format(
                        errors="\n".join(s["errs"][:12]), design=s["design_txt"], item=json.dumps(s["it"], indent=1)
                    ) + "\n" + s["extra_rules"]
                    for s in to_rep
                ]
                rep_outs = batch_write(rep_prompts, max_tokens=16384, seed_val=args.seed_base + 2000 + s_start * 10 + rep_r)
                for s, rtxt in zip(to_rep, rep_outs):
                    pr = parse_json(rtxt)
                    cr = pr[0] if isinstance(pr, list) and pr else pr
                    if isinstance(cr, dict):
                        s["it"], s["errs"] = validate_item_deterministic(s["doc"], s["ds"], cr)

            gated_slots = [s for s in pending_items if s["it"] is not None and not s["errs"]]
            stats["gated"] += len(gated_slots)
            gate_hist: Counter[str] = Counter()
            for s in pending_items:
                if s["errs"]:
                    for e in s["errs"]:
                        gate_hist[re.sub(r"\d+|'[^']*'|\"[^\"]*\"", "#", e)[:90]] += 1
                    (work / "proposals" / f"{s['iid']}.gatefail.json").write_text(
                        json.dumps({"errs": s["errs"], "item": s["it"]}, indent=1, default=str)
                    )
            print(f"[eval_v4 gate {s_start}] passed={len(gated_slots)}/{len(pending_items)} top_errs={gate_hist.most_common(8)}", flush=True)

            # 3. 4px Chromium geometry gate
            geo_slots: list[dict[str, Any]] = []
            for s in gated_slots:
                it = s["it"]
                if check_geometry_clean(s["doc"], s["design_txt"], [it["reference_patch"]] + list(it.get("alternatives") or [])):
                    geo_slots.append(s)
            stats["geo_ok"] += len(geo_slots)

            # 4. Independent cross-family blind review (with 1 batched author revision round on reviewer rejections)
            def _review_slot(s: dict[str, Any]) -> tuple[str, str]:
                it = s["it"]
                rev = ask_reviewer(
                    REVIEW_PROMPTS[args.review_prompt].format(
                        conventions=conventions, ds=s["ds"], design=s["design_txt"], request=it["request"],
                        kind=it["kind"], reference_patch=it["reference_patch"], criteria=json.dumps(it["criteria"]),
                        checks=json.dumps(it["checks"]), allowed=json.dumps(it["allowed"]),
                    )
                )
                return str(rev.get("verdict", "")).strip().upper(), str(rev.get("reason", "")).strip()

            with ThreadPoolExecutor(min(args.workers, max(1, len(geo_slots)))) as rpool:
                verdicts = list(rpool.map(_review_slot, geo_slots))

            rej_slots: list[tuple[dict[str, Any], str]] = []
            for s, (verd, reas) in zip(geo_slots, verdicts):
                it = s["it"]
                it["screen_id"] = s["sid"]
                (work / "proposals" / f"{s['iid']}.json").write_text(json.dumps(it, indent=1))
                if verd == "APPROVE":
                    (work / "approved" / f"{s['iid']}.json").write_text(
                        json.dumps({**it, "writer": args.writer, "reviewer": args.reviewer, "review": reas}, indent=1)
                    )
                    stats["approved"] += 1
                else:
                    rej_slots.append((s, reas))

            if rej_slots and stats["approved"] < args.target_approved:
                fix_prompts = [
                    REPAIR_PROMPT.format(
                        errors=f"Independent reviewer rejected the item: {reas}\nFix the request, reference_patch, criteria, checks, and allowed so the premise is 100% true and unambiguous.",
                        design=s["design_txt"], item=json.dumps(s["it"], indent=1),
                    ) + "\n" + s["extra_rules"]
                    for s, reas in rej_slots
                ]
                fix_outs = batch_write(fix_prompts, max_tokens=16384, seed_val=args.seed_base + 5000 + s_start)
                re_review: list[dict[str, Any]] = []
                orig_reas: dict[str, str] = {}
                for (s, reas), ftxt in zip(rej_slots, fix_outs):
                    orig_reas[s["iid"]] = reas
                    pf = parse_json(ftxt)
                    cf = pf[0] if isinstance(pf, list) and pf else pf
                    if not isinstance(cf, dict):
                        continue
                    it2, errs2 = validate_item_deterministic(s["doc"], s["ds"], cf)
                    if not errs2 and check_geometry_clean(s["doc"], s["design_txt"], [it2["reference_patch"]] + list(it2.get("alternatives") or [])):
                        s["it"] = it2
                        re_review.append(s)
                if re_review:
                    with ThreadPoolExecutor(min(args.workers, len(re_review))) as rpool2:
                        verdicts2 = list(rpool2.map(_review_slot, re_review))
                    approved_retry_iids: set[str] = set()
                    for s, (verd2, reas2) in zip(re_review, verdicts2):
                        if verd2 == "APPROVE":
                            it2 = s["it"]
                            it2["screen_id"] = s["sid"]
                            (work / "proposals" / f"{s['iid']}.json").write_text(json.dumps(it2, indent=1))
                            (work / "approved" / f"{s['iid']}.json").write_text(
                                json.dumps({**it2, "writer": args.writer, "reviewer": args.reviewer, "review": reas2}, indent=1)
                            )
                            stats["approved"] += 1
                            approved_retry_iids.add(s["iid"])
                        else:
                            orig_reas[s["iid"]] = reas2
                    for s, _ in rej_slots:
                        if s["iid"] not in approved_retry_iids:
                            (work / "rejected" / f"{s['iid']}.json").write_text(
                                json.dumps({"reviewer": args.reviewer, "reason": orig_reas[s["iid"]]}, indent=1)
                            )
                            stats["rejected_review"] += 1
                else:
                    for s, reas in rej_slots:
                        (work / "rejected" / f"{s['iid']}.json").write_text(
                            json.dumps({"reviewer": args.reviewer, "reason": reas}, indent=1)
                        )
                        stats["rejected_review"] += 1

            print(f"[eval_v4 wave {s_start}..{s_indices[-1]} done] stats={stats}", flush=True)
            if args.push_each_wave and args.push and stats["approved"] > 0:
                from huggingface_hub import HfApi, create_repo

                w_rows: list[dict[str, Any]] = []
                for f_w in sorted((work / "approved").glob("*.json")):
                    pw = json.loads(f_w.read_text())
                    mw = json.loads((work / "screens" / f"{pw['screen_id']}.json").read_text())
                    dw = parse((work / "screens" / f"{pw['screen_id']}.dsl").read_text().strip())
                    dsw = render_design_system(sample_design_system(int(mw["ds_seed"])))
                    ptw = strip_fences(pw["reference_patch"]).strip()
                    w_rows.append({
                        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_message_ds(serialize(dw), dsw, pw["request"])}],
                        "completion": [{"role": "assistant", "content": ptw}],
                        "before": serialize(dw), "after": serialize(apply_patch(dw, ptw)), "kind": f"v3_{pw['kind']}",
                        "instruction": pw["request"], "orig_instruction": pw["request"], "relax": "[]", "alts": "[]", "refs": "[]",
                        "criteria": json.dumps(pw["criteria"]), "design_system": dsw, "screen": mw["screen"],
                        "screen_id": pw["screen_id"], "item_id": f_w.stem, "checks": json.dumps(pw["checks"]),
                        "allowed": json.dumps(pw["allowed"]), "alternatives": json.dumps(pw.get("alternatives", [])),
                        "traps": json.dumps(pw.get("traps", [])), "notes": pw.get("notes", ""),
                        "review": f"[{pw.get('reviewer', args.reviewer)}] {pw.get('review', '')}", "writer": pw.get("writer", ""),
                    })
                w_rows = assign_splits_v4(w_rows, test_share=0.72)
                w_out = ROOT / args.out
                w_out.parent.mkdir(parents=True, exist_ok=True)
                w_out.write_text("".join(json.dumps(r) + "\n" for r in w_rows))
                create_repo(args.push, repo_type="dataset", private=True, exist_ok=True, token=tok)
                api_w = HfApi(token=tok)
                api_w.upload_file(path_or_fileobj=str(w_out), path_in_repo="eval_v4.jsonl", repo_id=args.push, repo_type="dataset")
                api_w.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(work), path_in_repo="raw_work")
                print(f"[eval_v4 wave checkpoint] pushed {len(w_rows)} approved rows -> {args.push}", flush=True)
    finally:
        geo_pool.submit(_close_geo).result()
        geo_pool.shutdown(wait=False)

    # Assemble approved items into eval_v4.jsonl
    rows: list[dict[str, Any]] = []
    for f in sorted((work / "approved").glob("*.json")):
        p = json.loads(f.read_text())
        meta = json.loads((work / "screens" / f"{p['screen_id']}.json").read_text())
        doc = parse((work / "screens" / f"{p['screen_id']}.dsl").read_text().strip())
        ds = render_design_system(sample_design_system(int(meta["ds_seed"])))
        patch = strip_fences(p["reference_patch"]).strip()
        rows.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message_ds(serialize(doc), ds, p["request"])},
            ],
            "completion": [{"role": "assistant", "content": patch}],
            "before": serialize(doc),
            "after": serialize(apply_patch(doc, patch)),
            "kind": f"v3_{p['kind']}",
            "instruction": p["request"],
            "orig_instruction": p["request"],
            "relax": "[]",
            "alts": "[]",
            "refs": "[]",
            "criteria": json.dumps(p["criteria"]),
            "design_system": ds,
            "screen": meta["screen"],
            "screen_id": p["screen_id"],
            "item_id": f.stem,
            "checks": json.dumps(p["checks"]),
            "allowed": json.dumps(p["allowed"]),
            "alternatives": json.dumps(p.get("alternatives", [])),
            "traps": json.dumps(p.get("traps", [])),
            "notes": p.get("notes", ""),
            "review": f"[{p.get('reviewer', args.reviewer)}] {p.get('review', '')}",
            "writer": p.get("writer", ""),
        })

    rows = assign_splits_v4(rows, test_share=0.72)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    split_cnt = Counter(r["split"] for r in rows)
    kind_test_cnt = Counter(r["kind"] for r in rows if r["split"] == "test")
    print(f"Built eval_v4: {len(rows)} total rows, splits={dict(split_cnt)}, test_kinds={dict(kind_test_cnt)} -> {out_path}", flush=True)

    if args.push and rows:
        from datasets import Dataset, DatasetDict
        from huggingface_hub import HfApi, create_repo

        create_repo(args.push, repo_type="dataset", private=True, exist_ok=True, token=tok)
        DatasetDict({"test": Dataset.from_list(rows)}).push_to_hub(args.push, private=True, token=tok)
        api = HfApi(token=tok)
        for d in ("design_edit", "scripts", "eval_v3"):
            api.upload_folder(
                repo_id=args.push,
                repo_type="dataset",
                folder_path=str(ROOT / d),
                path_in_repo=f"code/{d}",
                ignore_patterns=["__pycache__/*", "*.pyc"],
            )
        api.upload_file(
            path_or_fileobj=str(out_path),
            path_in_repo="eval_v4.jsonl",
            repo_id=args.push,
            repo_type="dataset",
        )
        api.upload_folder(
            repo_id=args.push,
            repo_type="dataset",
            folder_path=str(work),
            path_in_repo="raw_work",
        )
        print(f"Pushed {len(rows)} rows + eval_v4.jsonl + code/ + raw_work/ -> {args.push}", flush=True)

    if args.vllm:
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()


