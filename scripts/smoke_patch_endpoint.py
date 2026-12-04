#!/usr/bin/env python3
"""Smoke-test an OpenAI-compatible endpoint (vLLM / llama-server --jinja) on N eval_v3 *dev* items.

Sends the item's exact system+user prompt, splits reasoning with design_edit.schema.split_reasoning(), applies the
patch, and grades it with grade_checks (design_system passed through). Exits non-zero unless every reply yields a
patch that applies and at least --min-pass items pass their checks.

  python3 scripts/smoke_patch_endpoint.py --base-url http://127.0.0.1:8080/v1 --label gguf-Q4_K_M --n 4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from design_edit.checks import grade_checks  # noqa: E402
from design_edit.schema import apply_patch, parse, split_reasoning, strip_fences  # noqa: E402


def wait_ready(base_url: str, timeout_s: int) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=10) as r:
                if r.status == 200:
                    return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(10)
    raise TimeoutError(f"{base_url} not ready after {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="local")
    ap.add_argument("--label", default="endpoint")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--min-pass", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--ready-timeout", type=int, default=1800)
    ap.add_argument("--out", default="/tmp/smoke.json")
    args = ap.parse_args()
    wait_ready(args.base_url, args.ready_timeout)

    from datasets import load_dataset

    tok = os.environ.get("HF_TOKEN")
    rows = sorted([r for r in load_dataset("mszarski/design-edits-eval-v3", token=tok)["test"] if r["split"] == "dev"],
                  key=lambda r: r["item_id"])[: args.n]
    results = []
    for r in rows:
        body = json.dumps({"model": args.model, "messages": r["prompt"], "max_tokens": args.max_tokens,
                           "temperature": 0.0, "skip_special_tokens": False}).encode()
        req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1800) as resp:
            msg = json.loads(resp.read())["choices"][0]["message"]
        raw = (("<think>" + msg["reasoning_content"] + "</think>") if msg.get("reasoning_content") else "") + (msg.get("content") or "")
        _, ans = split_reasoning(raw)
        patch = strip_fences(ans or "").strip()
        applies, passed, why = False, False, ""
        try:
            apply_patch(parse(r["before"]), patch)
            applies = True
            g = grade_checks(r["before"], patch, json.loads(r["checks"]), json.loads(r["allowed"]), r["design_system"])
            passed, why = bool(g["pass"]), str(g.get("why", ""))[:160]
        except Exception as e:  # noqa: BLE001
            why = f"{type(e).__name__}: {e}"[:160]
        results.append({"item_id": r["item_id"], "applies": applies, "pass": passed, "secs": round(time.time() - t0, 1),
                        "patch_head": patch[:200], "why": why})
        print(f"[{args.label}] {r['item_id']} applies={applies} pass={passed} {results[-1]['secs']}s {why}", flush=True)
    summ = {"label": args.label, "n": len(results), "applies": sum(x["applies"] for x in results),
            "pass": sum(x["pass"] for x in results), "items": results}
    Path(args.out).write_text(json.dumps(summ, indent=1))
    print(f"[{args.label}] SUMMARY applies={summ['applies']}/{summ['n']} pass={summ['pass']}/{summ['n']}", flush=True)
    if summ["applies"] < summ["n"] or summ["pass"] < args.min_pass:
        sys.exit(1)


if __name__ == "__main__":
    main()
