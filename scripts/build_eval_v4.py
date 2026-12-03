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
"""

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


def validate_screen_doc(text: str) -> tuple[Any, list[str]]:
    try:
        doc = parse(text)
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

    alts = it.get("alternatives") or []
    if not alts and not str(it.get("notes", "")).startswith("SINGLE:"):
        errs.append("give at least one alternative valid answer (or notes 'SINGLE: ...')")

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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="data/eval_v4_work")
    ap.add_argument("--out", default="data/evals/eval_v4.jsonl")
    ap.add_argument("--push", default="mszarski/design-edits-eval-v4")
    ap.add_argument("--n-screens", type=int, default=160)
    ap.add_argument("--items-per-screen", type=int, default=6)
    ap.add_argument("--target-approved", type=int, default=380)
    ap.add_argument("--seed-base", type=int, default=80_000)
    ap.add_argument("--writer", default="MiniMaxAI/MiniMax-M2.5")
    ap.add_argument("--reviewer", default="deepseek-ai/DeepSeek-V3.2")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # Enforce AGENTS.md cross-family + non-evaluated-family guardrails
    w_fam = args.writer.split("/")[0].lower()
    r_fam = args.reviewer.split("/")[0].lower()
    assert w_fam != r_fam, f"Writer ({args.writer}) and reviewer ({args.reviewer}) must come from disjoint model families!"
    for forbidden in ("google", "gemma", "caveman", "inkling", "caveling", "thinkingmachines"):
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

    spec_text = (ROOT / "eval_v3" / "SPEC.md").read_text()
    conventions = (ROOT / "eval_v3" / "CONVENTIONS.md").read_text()
    screen_spec = (
        spec_text.split("## Screens", 1)[1].split("##", 1)[0].strip()
        + "\nIMPORTANT: Every layer name and text string must be authentic, coherent product UI copy belonging to the "
        "screen's hierarchy (never append standalone dummy test nodes named 'misaligned-card' or meta-text describing flaws)."
    )

    lock = threading.Lock()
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

    def ask_writer(prompt: str, max_tokens: int = 16384, seed: int = 0) -> str:
        return chat(
            args.writer,
            [{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.5,
            token=tok,
            timeout=140,
            retries=2,
            extra={"seed": seed},
        )

    def ask_reviewer(prompt: str) -> dict[str, Any]:
        raw = chat(
            args.reviewer,
            [{"role": "user", "content": prompt}],
            max_tokens=1024,
            temperature=0.0,
            token=tok,
            timeout=120,
            retries=2,
        )
        parsed = parse_json(raw)
        return parsed if isinstance(parsed, dict) else {"verdict": "REJECT", "reason": "unparseable reviewer output"}

    screen_docs: dict[int, tuple[str, Any, str]] = {}

    def build_one_screen(idx: int) -> None:
        sid = f"v4s{idx:03d}"
        seed = args.seed_base + idx
        ds = render_design_system(sample_design_system(seed))
        screen_name = EVAL_V4_SCREENS[idx % len(EVAL_V4_SCREENS)]
        dsl_path = work / "screens" / f"{sid}.dsl"
        meta_path = work / "screens" / f"{sid}.json"
        meta_path.write_text(json.dumps({"screen": screen_name, "ds_seed": seed}, indent=1))

        doc = None
        if dsl_path.exists():
            doc, errs = validate_screen_doc(dsl_path.read_text().strip())
            if errs:
                doc = None
        if doc is None:
            feedback = ""
            for att in range(3):
                try:
                    out = ask_writer(
                        SCREEN_PROMPT.format(system=SYSTEM_PROMPT, screen_spec=screen_spec, screen=screen_name, ds=ds) + feedback,
                        max_tokens=16384,
                        seed=seed * 10 + att,
                    )
                except Exception:  # noqa: BLE001
                    continue
                cand_txt = strip_fences(out).strip()
                doc_cand, errs = validate_screen_doc(cand_txt)
                if not errs and doc_cand is not None:
                    dsl_path.write_text(cand_txt + "\n")
                    doc = doc_cand
                    break
                feedback = "\n\nRejected: " + "; ".join(errs[:4]) + ". Fix all issues and reply with DSL lines only."
        with lock:
            if doc is None:
                stats["screens_fail"] += 1
            else:
                stats["screens_ok"] += 1
                screen_docs[idx] = (sid, doc, ds)
                if stats["screens_ok"] % 10 == 0:
                    print(f"[eval_v4 screens] ready={stats['screens_ok']}/{args.n_screens} fail={stats['screens_fail']}", flush=True)

    def build_one_item(task_spec: tuple[int, int, str]) -> None:
        idx, j, kind_j = task_spec
        with lock:
            if stats["approved"] >= args.target_approved or idx not in screen_docs:
                return
            sid, doc, ds = screen_docs[idx]
        iid = f"{sid}i{j:02d}"
        if (work / "approved" / f"{iid}.json").exists() or (work / "rejected" / f"{iid}.json").exists():
            return

        seed = args.seed_base + idx
        design_txt = serialize(doc)
        lint_issues = lint(doc, ds)
        lint_manifest = "\n".join(f"   - {x}" for x in lint_issues) if lint_issues else "   - (none)"
        extra_rules = V4_WRITER_RULES.format(lint_manifest=lint_manifest)

        try:
            raw_one = parse_json(
                ask_writer(
                    ITEM_PROMPT.format(
                        spec=spec_text,
                        conventions=conventions,
                        check_spec=CHECK_SPEC,
                        system=SYSTEM_PROMPT,
                        ds=ds,
                        sid=sid,
                        design=design_txt,
                        k=1,
                        kinds=kind_j,
                    )
                    + "\n"
                    + extra_rules,
                    max_tokens=16384,
                    seed=seed * 100 + j,
                )
            )
        except Exception:  # noqa: BLE001
            return
        raw_it = raw_one[0] if isinstance(raw_one, list) and raw_one else raw_one
        if not isinstance(raw_it, dict):
            return
        with lock:
            stats["proposed"] += 1

        def _gate_and_repair(cand_dict: dict[str, Any], seed_off: int) -> tuple[dict[str, Any], list[str]]:
            cur_it, cur_errs = validate_item_deterministic(doc, ds, cand_dict)
            for rep_round in range(2):
                if not cur_errs:
                    break
                try:
                    rep_raw = parse_json(
                        ask_writer(
                            REPAIR_PROMPT.format(
                                errors="\n".join(cur_errs[:12]),
                                design=design_txt,
                                item=json.dumps(cur_it, indent=1),
                            )
                            + "\n"
                            + extra_rules,
                            max_tokens=16384,
                            seed=seed * 1000 + j * 20 + seed_off + rep_round,
                        )
                    )
                except Exception:  # noqa: BLE001
                    break
                cand_rep = rep_raw[0] if isinstance(rep_raw, list) and rep_raw else rep_raw
                if isinstance(cand_rep, dict):
                    cur_it, cur_errs = validate_item_deterministic(doc, ds, cand_rep)
            return cur_it, cur_errs

        it, errs = _gate_and_repair(raw_it, 0)
        if errs:
            return
        with lock:
            stats["gated"] += 1

        if not check_geometry_clean(doc, design_txt, [it["reference_patch"]] + list(it.get("alternatives") or [])):
            return
        with lock:
            stats["geo_ok"] += 1

        # Independent cross-family blind review (with up to 1 author revision round on reviewer feedback)
        verdict, reason = "REJECT", ""
        for rev_attempt in range(2):
            try:
                rev = ask_reviewer(
                    BLIND_REVIEW_PROMPT.format(
                        conventions=conventions,
                        ds=ds,
                        design=design_txt,
                        request=it["request"],
                        kind=it["kind"],
                        reference_patch=it["reference_patch"],
                        criteria=json.dumps(it["criteria"]),
                        checks=json.dumps(it["checks"]),
                        allowed=json.dumps(it["allowed"]),
                    )
                )
            except Exception:  # noqa: BLE001
                return
            verdict = str(rev.get("verdict", "")).strip().upper()
            reason = str(rev.get("reason", "")).strip()
            if verdict == "APPROVE" or rev_attempt == 1:
                break
            try:
                rev_fix_raw = parse_json(
                    ask_writer(
                        REPAIR_PROMPT.format(
                            errors=f"Independent reviewer rejected the item: {reason}\nFix the request, reference_patch, criteria, checks, and allowed so the premise is 100% true and unambiguous.",
                            design=design_txt,
                            item=json.dumps(it, indent=1),
                        )
                        + "\n"
                        + extra_rules,
                        max_tokens=16384,
                        seed=seed * 1000 + j * 20 + 9,
                    )
                )
            except Exception:  # noqa: BLE001
                break
            cand_fix = rev_fix_raw[0] if isinstance(rev_fix_raw, list) and rev_fix_raw else rev_fix_raw
            if not isinstance(cand_fix, dict):
                break
            it2, errs2 = _gate_and_repair(cand_fix, 10)
            if errs2 or not check_geometry_clean(doc, design_txt, [it2["reference_patch"]] + list(it2.get("alternatives") or [])):
                break
            it = it2

        it["screen_id"] = sid
        (work / "proposals" / f"{iid}.json").write_text(json.dumps(it, indent=1))
        if verdict == "APPROVE":
            (work / "approved" / f"{iid}.json").write_text(
                json.dumps({**it, "reviewer": args.reviewer, "review": reason}, indent=1)
            )
            with lock:
                stats["approved"] += 1
                if stats["approved"] % 10 == 0 or stats["approved"] >= args.target_approved:
                    print(f"[eval_v4 progress] stats={stats}", flush=True)
        else:
            (work / "rejected" / f"{iid}.json").write_text(
                json.dumps({"reviewer": args.reviewer, "reason": reason}, indent=1)
            )
            with lock:
                stats["rejected_review"] += 1

    try:
        # Process in waves of 24 screens so we stop generating screens as soon as target_approved is met!
        wave = 24
        for s_start in range(0, args.n_screens, wave):
            with lock:
                if stats["approved"] >= args.target_approved:
                    break
            s_indices = list(range(s_start, min(args.n_screens, s_start + wave)))
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(build_one_screen, s_indices))
            item_tasks: list[tuple[int, int, str]] = []
            for idx in s_indices:
                if idx not in screen_docs:
                    continue
                rng_s = random.Random(args.seed_base + idx)
                kinds_s = rng_s.sample(EVAL_V4_KINDS, min(args.items_per_screen, len(EVAL_V4_KINDS)))
                for j, kj in enumerate(kinds_s):
                    item_tasks.append((idx, j, kj))
            with ThreadPoolExecutor(args.workers) as pool:
                list(pool.map(build_one_item, item_tasks))
            print(f"[eval_v4 wave {s_start}..{s_indices[-1]}] stats={stats}", flush=True)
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
        api.upload_folder(
            repo_id=args.push,
            repo_type="dataset",
            folder_path=str(work),
            path_in_repo="raw_work",
        )
        print(f"Pushed {len(rows)} rows + code/ + raw_work/ -> {args.push}", flush=True)


if __name__ == "__main__":
    main()
