#!/usr/bin/env python3
"""Grade model outputs on eval v2 (build_eval_v2.py) against each item's criteria with an LLM judge.

Input: the eval_test.json that eval_model.py / eval_baseline.py write for the eval-v2 dataset (rows in dataset
order, each with "output"). An item passes when the patch applies, introduces nothing the design language lacks,
and the judge passes every criterion. Verdicts are cached per (item, resulting design), so identical answers from
different models are judged once.

    python scripts/grade_eval_v2.py --dataset user/design-edits-eval-v2 --outputs a.json b.json --names A B
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_eval_v2 import JUDGE, grade  # noqa: E402

from design_edit.leak import dsl_violations  # noqa: E402
from design_edit.schema import PatchError, apply_patch, parse, serialize, strip_fences  # noqa: E402


def grade_row(row: dict, output: str, cache: dict, judge: str, show_checks: bool = False,
              checks_only: bool = False) -> dict:
    d = None
    if row.get("checks"):  # deterministic keep-in/keep-out grade (design_edit.checks), where the item has one
        from design_edit.checks import grade_checks

        d = grade_checks(row["before"], strip_fences(output).strip(), row["checks"], row["allowed"],
                         row.get("design_system"))
    if checks_only:
        if not d:
            return {"pass": None, "frac": None, "why": "no deterministic checks"}
        before = parse(row["before"])
        patch = strip_fences(output).strip()
        if not patch or not d["valid"]:
            return {"pass": False, "frac": 0.0, "det_pass": False, "det_score": 0.0, "why": d.get("why", "invalid")}
        try:
            after = apply_patch(before, patch)
        except (PatchError, ValueError, KeyError, IndexError) as e:
            return {"pass": False, "frac": 0.0, "det_pass": False, "det_score": 0.0, "why": f"invalid: {str(e)[:80]}"}
        if dsl_violations(before, after):
            return {"pass": False, "frac": 0.0, "det_pass": False, "det_score": 0.0, "why": "not in the design language"}
        if serialize(after) == serialize(before):
            return {"pass": False, "frac": 0.0, "det_pass": False, "det_score": 0.0, "why": "no change"}
        return {"pass": bool(d["pass"]), "frac": float(d["score"]), "det_pass": bool(d["pass"]),
                "det_score": float(d["score"]), "why": d.get("why", "")}
    note = ""
    if show_checks and d and d["valid"]:
        note = ("Automatic structural checks (exact, but they encode one reading of the request and can be stricter "
                "or looser than the criteria): " + ("all passed." if d["pass"] else f"failed: {d['why']}."))
    g = _grade_row(row, output, cache, judge, note)
    if d:
        g |= {"det_pass": d["pass"], "det_score": d["score"]}
    return g


def _grade_row(row: dict, output: str, cache: dict, judge: str, note: str = "") -> dict:
    before = parse(row["before"])
    patch = strip_fences(output).strip()
    if not patch:
        return {"pass": False, "frac": 0.0, "why": "empty"}
    try:
        after = apply_patch(before, patch)
    except (PatchError, ValueError, KeyError, IndexError) as e:
        return {"pass": False, "frac": 0.0, "why": f"invalid: {str(e)[:80]}"}
    if dsl_violations(before, after):
        return {"pass": False, "frac": 0.0, "why": "not in the design language"}
    if serialize(after) == serialize(before):
        return {"pass": False, "frac": 0.0, "why": "no change"}
    salt = row["criteria"] + note if (row.get("repair") or note) else ""  # eval v2.1: criteria are part of the key
    key = hashlib.sha1((row["instruction"] + row["before"] + serialize(after) + salt).encode()).hexdigest()
    if not cache.get(key):
        crit = json.loads(row["criteria"])
        v = None
        for _ in range(2):  # the judge occasionally returns unparseable output
            v = grade(row["design_system"], before, row["instruction"], crit, after, model=judge, note=note)
            if v:
                break
        if v:
            cache[key] = v
    v = cache.get(key)
    if not v:
        return {"pass": None, "frac": None, "why": "judge unavailable"}
    return {"pass": all(v), "frac": sum(v) / len(v), "why": "" if all(v) else
            "failed: " + "; ".join(c for c, ok in zip(json.loads(row["criteria"]), v) if not ok)[:300]}


def _paired_ci(diffs: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    import random

    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", default=None)
    ap.add_argument("--judge", default=JUDGE)
    ap.add_argument("--cache", default="eval_v2_judge_cache.json")
    ap.add_argument("--save", default=None, help="write per-row grades here (JSON)")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all",
                    help="restrict grading strictly to dev or test rows (default: all)")
    ap.add_argument("--paired-baseline", default=None,
                    help="compute paired differences + 95%% bootstrap CIs against this named output")
    ap.add_argument("--show-checks", action="store_true", help="tell the judge the deterministic check result")
    ap.add_argument("--checks-only", action="store_true",
                    help="grade deterministically via design_edit.checks + dsl_violations (no LLM judge API calls)")
    ap.add_argument("--geometry", action="store_true",
                    help="render before/after (Chromium) and report answers that introduce clipping, overlap, text "
                         "overflow or off-page content; 'pass_geo' = pass and no new layout issue")
    args = ap.parse_args()
    from datasets import load_dataset

    rows = (list(load_dataset(args.dataset, split="test")) if not args.dataset.endswith(".jsonl")
            else [json.loads(line) for line in open(args.dataset)])
    cache = json.loads(Path(args.cache).read_text()) if os.path.exists(args.cache) else {}
    names = args.names or [Path(p).stem for p in args.outputs]
    report = {}
    all_grades = {}

    def _active(r: dict) -> bool:
        if r.get("adjudication") == "drop":
            return False
        if args.split != "all" and r.get("split") != args.split:
            return False
        return True

    for name, path in zip(names, args.outputs):
        outs = [r["output"] for r in json.load(open(path))["rows"]]
        assert len(outs) == len(rows), f"{path}: {len(outs)} outputs for {len(rows)} items"
        with ThreadPoolExecutor(16) as pool:
            grades = list(pool.map(
                lambda i: grade_row(rows[i], outs[i], cache, args.judge, args.show_checks, args.checks_only)
                if _active(rows[i]) else {"pass": None, "frac": None, "why": "skipped"},
                range(len(rows)),
            ))
        if not args.checks_only:
            Path(args.cache).write_text(json.dumps(cache))
        by = defaultdict(list)
        for r, g in zip(rows, grades):
            if g["pass"] is not None:
                by[r["kind"]].append(g)
                by["ALL"].append(g)
        report[name] = {k: {"pass": round(sum(g["pass"] for g in v) / len(v), 3),
                            "criteria": round(sum(g["frac"] for g in v) / len(v), 3), "n": len(v)}
                        for k, v in sorted(by.items())}
        det = [g for g in grades if "det_pass" in g and g["pass"] is not None]
        if det:
            report[name]["ALL"] |= {
                "det_pass": round(sum(g["det_pass"] for g in det) / len(det), 3),
                "det_score": round(sum(g["det_score"] for g in det) / len(det), 3),
                "judge_pass_same_items": round(sum(g["pass"] for g in det) / len(det), 3),
                "agreement": round(sum(g["det_pass"] == g["pass"] for g in det) / len(det), 3), "n_det": len(det)}
        if args.geometry:
            from design_edit.geometry import Renderer

            with Renderer() as R:
                for r, g, out in zip(rows, grades, outs):
                    if g["pass"] is None:
                        continue
                    try:
                        b = parse(r["before"])
                        g["geo_new"] = sorted(R.new_issues(b, apply_patch(b, strip_fences(out).strip())))
                    except Exception:  # noqa: BLE001  invalid patches are already failed
                        g["geo_new"] = []
            gg = [g for g in grades if g["pass"] is not None]
            report[name]["ALL"] |= {
                "geo_issue_rate": round(sum(bool(g.get("geo_new")) for g in gg) / len(gg), 3),
                "pass_geo": round(sum(bool(g["pass"]) and not g.get("geo_new") for g in gg) / len(gg), 3)}
        all_grades[name] = grades
        if args.save:
            Path(args.save.replace(".json", f"_{name}.json")).write_text(json.dumps(grades, indent=1))
        print(name, json.dumps(report[name]["ALL"]), flush=True)
    kinds = sorted({k for r in report.values() for k in r})
    print(f"\n{'model':28}" + "".join(f"{k[3:] if k.startswith('v2_') else k:>13}" for k in kinds))
    for name, r in report.items():
        print(f"{name:28}" + "".join(f"{r.get(k, {}).get('pass', float('nan')):>13.3f}" for k in kinds))
    if args.paired_baseline and args.paired_baseline in all_grades:
        base_g = all_grades[args.paired_baseline]
        print(f"\nPaired vs {args.paired_baseline} (split={args.split}):")
        for name, grades in all_grades.items():
            if name == args.paired_baseline:
                continue
            pairs = [(g, b) for g, b in zip(grades, base_g) if g["pass"] is not None and b["pass"] is not None]
            if not pairs:
                continue
            diffs = [float(bool(g["pass"])) - float(bool(b["pass"])) for g, b in pairs]
            wins = sum(1 for d in diffs if d > 0)
            losses = sum(1 for d in diffs if d < 0)
            m, lo, hi = _paired_ci(diffs)
            line = f"  {name:24} pass: {m:+.3f} [{lo:+.3f}, {hi:+.3f}] (+{wins}/-{losses}, n={len(pairs)})"
            if args.geometry:
                gdiffs = [float(bool(g["pass"]) and not g.get("geo_new")) -
                          float(bool(b["pass"]) and not b.get("geo_new")) for g, b in pairs]
                gm, glo, ghi = _paired_ci(gdiffs)
                line += f" | pass_geo: {gm:+.3f} [{glo:+.3f}, {ghi:+.3f}]"
            print(line)


if __name__ == "__main__":
    main()
