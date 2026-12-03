#!/usr/bin/env python3
"""Calibrate the eval_v4 blind reviewer on eval_v3 *dev* items only (never test).

Positives: N known-good eval_v3 dev items (should APPROVE).
Negatives (seeded, deterministic): the same items corrupted two ways (should REJECT):
  * ``swap_request``  - the request is taken from an item on a different screen (false premise / mismatch);
  * ``trap_patch``    - the reference patch is replaced by one of the item's own trap patches (wrong answer).

Reports TPR (approve good) / TNR (reject broken) per (reviewer, prompt) so the reviewer used by build_eval_v4.py is
chosen by a reproducible, measured criterion instead of by fiat. Zero Gemma / Inkling / Caveling / Qwen reviewers are
allowed (writer family is Qwen).

  HF_TOKEN=... python3 scripts/calibrate_v4_reviewer.py --reviewers deepseek-ai/DeepSeek-V3.2 --prompts strict,evidence
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]

from build_eval_v2 import parse_json  # noqa: E402
import build_eval_v4 as b4  # noqa: E402

from design_edit.judge import chat  # noqa: E402
from design_edit.schema import split_reasoning  # noqa: E402


def build_cases(rows: list[dict], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: r["item_id"])
    rng.shuffle(rows)
    pos = rows[:n]
    cases = [{"label": 1, "corrupt": "none", "row": r, "request": r["instruction"],
              "patch": r["completion"][-1]["content"]} for r in pos]
    for k, r in enumerate(pos):
        if k % 2 == 0:
            others = [o for o in rows if o["screen_id"] != r["screen_id"]]
            o = others[rng.randrange(len(others))]
            cases.append({"label": 0, "corrupt": "swap_request", "row": r, "request": o["instruction"],
                          "patch": r["completion"][-1]["content"]})
        else:
            traps = [t for t in json.loads(r["traps"] or "[]") if isinstance(t, dict) and t.get("patch")]
            if not traps:
                continue
            cases.append({"label": 0, "corrupt": "trap_patch", "row": r, "request": r["instruction"],
                          "patch": traps[rng.randrange(len(traps))]["patch"]})
    return cases


def review(reviewer: str, prompt_name: str, case: dict, conv: str, tok: str) -> str:
    r = case["row"]
    tmpl = b4.REVIEW_PROMPTS[prompt_name]
    p = tmpl.format(conventions=conv, ds=r["design_system"], design=r["before"], request=case["request"],
                    kind=r["kind"].replace("v3_", ""), reference_patch=case["patch"], criteria=r["criteria"],
                    checks=r["checks"], allowed=r["allowed"])
    raw = chat(reviewer, [{"role": "user", "content": p}], max_tokens=b4.REVIEW_MAX_TOKENS, temperature=0.0,
               token=tok, timeout=240, retries=3)
    _, ans = split_reasoning(raw or "")
    d = parse_json(ans or raw or "")
    return str((d or {}).get("verdict", "?")).strip().upper() if isinstance(d, dict) else "?"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewers", default="deepseek-ai/DeepSeek-V3.2")
    ap.add_argument("--prompts", default="strict,evidence")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=4040)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="data/evals/v4_reviewer_calibration.json")
    args = ap.parse_args()
    tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()

    from datasets import load_dataset

    rows = [r for r in load_dataset("mszarski/design-edits-eval-v3", token=tok)["test"] if r["split"] == "dev"]
    cases = build_cases(rows, args.n, args.seed)
    conv = (ROOT / "eval_v3" / "CONVENTIONS.md").read_text()
    report = json.loads((ROOT / args.out).read_text()) if (ROOT / args.out).exists() else {}
    for rev in [x.strip() for x in args.reviewers.split(",") if x.strip()]:
        fam = rev.split("/")[0].lower()
        assert not any(f in rev.lower() for f in ("qwen", "gemma", "google", "inkling", "caveling", "caveman")), rev
        del fam
        for pn in [x.strip() for x in args.prompts.split(",") if x.strip()]:
            with ThreadPoolExecutor(args.workers) as ex:
                verdicts = list(ex.map(lambda c, rev=rev, pn=pn: review(rev, pn, c, conv, tok), cases))
            pos = [v for v, c in zip(verdicts, cases) if c["label"] == 1]
            neg = [(v, c["corrupt"]) for v, c in zip(verdicts, cases) if c["label"] == 0]
            tpr = sum(v == "APPROVE" for v in pos) / max(1, len(pos))
            tnr = sum(v != "APPROVE" for v, _ in neg) / max(1, len(neg))
            by = {k: round(sum(v != "APPROVE" for v, kk in neg if kk == k) / max(1, sum(kk == k for _, kk in neg)), 3)
                  for k in ("swap_request", "trap_patch")}
            key = f"{rev}|{pn}"
            report[key] = {"tpr": round(tpr, 3), "tnr": round(tnr, 3), "tnr_by": by, "n_pos": len(pos),
                           "n_neg": len(neg), "unparsed": sum(v == "?" for v in verdicts), "seed": args.seed}
            print(key, report[key], flush=True)
    (ROOT / args.out).parent.mkdir(parents=True, exist_ok=True)
    (ROOT / args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
