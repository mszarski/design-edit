#!/usr/bin/env python3
"""Gate 1 zero-shot evaluation & complementarity diagnostic for caveman-so/caveling-2-mini on eval_v3 dev.

Launches detached RTX PRO 6000 Blackwell (SM120 NVFP4) jobs using ``vllm/vllm-openai:nightly``, downloads
predictions, grades **strictly ``--split dev`` (n=88)** with ``--checks-only --geometry``, and classifies
zero-shot failure modes + item-overlap complementarity against ``v15_ck10_structvis`` and ``gemma_review``
without inspecting ``test``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("HF_TOKEN not found")


def env_with_token() -> dict[str, str]:
    env = dict(os.environ)
    env["HF_TOKEN"] = load_hf_token()
    env["HF_HUB_DISABLE_EXPERIMENTAL_WARNING"] = "1"
    return env


def launch_rtx_eval(name: str, tag: str, extra_flags: list[str], model: str = "caveman-so/caveling-2-mini",
                    ev3_repo: str = "mszarski/design-edits-eval-v3", flavor: str = "rtx-pro-6000",
                    timeout: str = "2h") -> str:
    extra_str = " ".join(extra_flags)
    inner = f"""set -euo pipefail
python3 -c 'from transformers import AutoConfig; AutoConfig.from_pretrained("{model}")' || uv pip install --system --no-deps "transformers>=5.25.0"
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.17" playwright || pip install -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.17" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {ev3_repo} \\
  --model {model} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --results-repo {ev3_repo} --tag {tag} {extra_str}
"""
    cmd = [
        "hf", "jobs", "run", "--detach",
        "--name", name, "--flavor", flavor, "--timeout", timeout,
        "--secrets", "HF_TOKEN", "--",
        "vllm/vllm-openai:nightly", "bash", "-lc", inner,
    ]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"Failed launching {name}: {p.stderr[-500:]}\n{p.stdout[-500:]}")
    m = re.search(r"\bid:\s*([0-9a-f]{24})\b", p.stdout + "\n" + p.stderr)
    if not m:
        raise RuntimeError(f"Could not parse job id:\n{p.stdout}")
    return m.group(1)


def inspect_stage(job_id: str) -> str:
    p = subprocess.run(
        ["hf", "jobs", "inspect", "--format", "json", job_id],
        capture_output=True, text=True, env=env_with_token(), timeout=60,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return "UNKNOWN"
    d = json.loads(p.stdout)
    info = d[0] if isinstance(d, list) and d else d
    st = info.get("status")
    return str(st.get("stage", "UNKNOWN") if isinstance(st, dict) else st).upper()


def analyze_dev_complementarity(ev3_repo: str, v15_path: Path, cav_paths: dict[str, Path]) -> str:
    from datasets import load_dataset
    from design_edit.checks import grade_checks
    from design_edit.geometry import Renderer
    from design_edit.leak import dsl_violations
    from design_edit.schema import PatchError, apply_patch, parse, serialize, split_reasoning, strip_fences

    ds = list(load_dataset(ev3_repo, split="test"))
    dev_indices = [i for i, r in enumerate(ds) if r.get("split") == "dev"]

    def score_dev(pred_path: Path, rend: Renderer) -> dict[int, dict]:
        rows = json.loads(pred_path.read_text())["rows"]
        out = {}
        for i in dev_indices:
            r = ds[i]
            raw = rows[i].get("output", "")
            th, patch = split_reasoning(raw, require_closed_think=True)
            patch = strip_fences(raw).strip()
            th_words = len(th.split())
            if not patch:
                out[i] = {"pass_geo": False, "cat": "empty_or_unclosed_think", "why": "empty", "th_words": th_words}
                continue
            d = grade_checks(r["before"], patch, r["checks"], r["allowed"], r.get("design_system"))
            if not d["valid"]:
                why = d.get("why", "invalid")
                cat = "hash_id_syntax" if ("#" in patch and "no node" in why) else "syntax_invalid"
                out[i] = {"pass_geo": False, "cat": cat, "why": why, "th_words": th_words}
                continue
            before = parse(r["before"])
            try:
                after = apply_patch(before, patch)
            except (PatchError, ValueError, KeyError, IndexError) as e:
                out[i] = {"pass_geo": False, "cat": "apply_error", "why": str(e)[:80], "th_words": th_words}
                continue
            viol = dsl_violations(before, after)
            if viol:
                out[i] = {"pass_geo": False, "cat": "dsl_vocab_violation", "why": "; ".join(viol)[:100], "th_words": th_words}
                continue
            if serialize(after) == serialize(before):
                out[i] = {"pass_geo": False, "cat": "no_op", "why": "no change", "th_words": th_words}
                continue
            n_geo = len(rend.new_issues(before, after))
            if not d["pass"]:
                if d.get("keep_out", 1.0) < 1.0 and d.get("keep_in", 0.0) == 1.0 and d.get("lint", 1.0) == 1.0:
                    cat = "keep_out_only"
                elif d.get("lint", 1.0) < 1.0 and d.get("keep_in", 0.0) == 1.0:
                    cat = "ds_lint_only"
                else:
                    cat = "keep_in_or_mixed"
                out[i] = {"pass_geo": False, "cat": cat, "why": d.get("why", ""), "th_words": th_words}
                continue
            if n_geo > 0:
                out[i] = {"pass_geo": False, "cat": "geometry_only", "why": f"{n_geo} geo issues", "th_words": th_words}
                continue
            out[i] = {"pass_geo": True, "cat": "pass", "why": "", "th_words": th_words}
        return out

    lines = ["### Dev-Only Complementarity & Failure-Taxonomy Diagnostic (`n=88` `dev` rows)"]
    with Renderer() as rend:
        v15 = score_dev(v15_path, rend) if v15_path.exists() else {}
        v15_missed = {i for i, res in v15.items() if not res["pass_geo"]}
        lines.append(f"- `v15_ck10_structvis` `dev` `pass_geo`: `{sum(x['pass_geo'] for x in v15.values())}/{len(dev_indices)}` "
                     f"(missed `{len(v15_missed)}` items: `{[ds[i].get('item_id', i) for i in sorted(v15_missed)]}`)")
        for tag, p in cav_paths.items():
            if not p.exists():
                continue
            sc = score_dev(p, rend)
            n_ok = sum(x["pass_geo"] for x in sc.values())
            rescued = [ds[i].get("item_id", i) for i in sorted(v15_missed) if sc[i]["pass_geo"]]
            th_sorted = sorted(x["th_words"] for x in sc.values())
            med_th = th_sorted[len(th_sorted) // 2] if th_sorted else 0
            cats: dict[str, int] = {}
            for x in sc.values():
                if not x["pass_geo"]:
                    cats[x["cat"]] = cats.get(x["cat"], 0) + 1
            lines.append(
                f"- **`{tag}`**: `pass_geo = {n_ok}/{len(dev_indices)} ({n_ok / len(dev_indices):.3f})`, "
                f"median thinking words = `{med_th}`, rescues `{len(rescued)}/{len(v15_missed)}` `v15` misses (`{rescued}`), "
                f"failure breakdown = `{json.dumps(cats, sort_keys=True)}`"
            )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="caveman-so/caveling-2-mini")
    ap.add_argument("--ev3-repo", default="mszarski/design-edits-eval-v3")
    ap.add_argument("--state-file", default="data/evals/caveling_gate1_state.json")
    ap.add_argument("--report-file", default="data/evals/caveling_gate1_report.md")
    ap.add_argument("--poll-seconds", type=int, default=30)
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download

    specs = {
        "caveling_1pass": ["--revise-rounds", "0"],
        "caveling_revgeo": ["--revise-rounds", "1", "--review-geometry"],
        "caveling_visdiff": ["--revise-rounds", "1", "--review-image", "--review-geometry"],
        "caveling_structvis": ["--revise-rounds", "1", "--review-image-structural", "--review-geometry"],
    }

    state_path = ROOT / args.state_file
    state = json.loads(state_path.read_text()) if state_path.exists() else {"jobs": {}}
    for tag, flags in specs.items():
        cur = state["jobs"].get(tag, {})
        if not cur.get("job_id") or cur.get("stage") in ("ERROR", "CANCELED"):
            jid = launch_rtx_eval(
                name=tag.replace("_", "-"),
                tag=tag,
                extra_flags=flags,
                model=args.model,
                ev3_repo=args.ev3_repo,
            )
            state["jobs"][tag] = {"job_id": jid, "stage": "RUNNING", "flags": flags}
            print(f"Launched {tag}: {jid}", flush=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2))

    while True:
        pending = []
        for tag, info in state["jobs"].items():
            st = inspect_stage(info["job_id"])
            info["stage"] = st
            if st not in ("COMPLETED", "ERROR", "CANCELED"):
                pending.append(f"{tag}:{st}")
        state_path.write_text(json.dumps(state, indent=2))
        print("Gate 1 status:", {k: v["stage"] for k, v in state["jobs"].items()}, flush=True)
        if not pending:
            break
        time.sleep(args.poll_seconds)

    model_slug = args.model.replace("/", "__")
    cav_paths: dict[str, Path] = {}
    for tag, info in state["jobs"].items():
        if info["stage"] == "COMPLETED":
            dest = ROOT / "data" / "evals" / f"{tag}.json"
            src = hf_hub_download(
                args.ev3_repo,
                f"{model_slug}/{tag}/eval_test.json",
                repo_type="dataset",
                token=load_hf_token(),
            )
            shutil.copyfile(src, dest)
            cav_paths[tag] = dest
            print(f"Downloaded {dest}", flush=True)

    baselines = [
        (ROOT / "data/evals/gemma_review.json", "gemma_review"),
        (ROOT / "data/evals/ck20_review.json", "v14_ck20_review"),
        (ROOT / "data/evals/ev3_v15_ck10_structvis.json", "v15_ck10_structvis"),
    ]
    outs = [str(p) for p, _ in baselines if p.exists()] + [str(p) for p in cav_paths.values()]
    names = [n for p, n in baselines if p.exists()] + list(cav_paths.keys())
    grade_cmd = [
        sys.executable, "scripts/grade_eval_v2.py",
        "--dataset", args.ev3_repo,
        "--outputs", *outs,
        "--names", *names,
        "--split", "dev",
        "--paired-baseline", "gemma_review",
        "--checks-only",
        "--geometry",
    ]
    g_out = subprocess.run(grade_cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=600)
    grade_txt = (g_out.stdout + ("\n" + g_out.stderr if g_out.returncode != 0 else "")).strip()
    diag_txt = analyze_dev_complementarity(
        args.ev3_repo,
        ROOT / "data/evals/ev3_v15_ck10_structvis.json",
        cav_paths,
    )
    report = "\n\n".join([
        "# Gate 1: `caveman-so/caveling-2-mini` Zero-Shot on `eval_v3` `dev` (`n=88`)",
        f"Jobs: `{json.dumps(state['jobs'], indent=2)}`",
        f"```\n{grade_txt}\n```",
        diag_txt,
    ]) + "\n"
    (ROOT / args.report_file).write_text(report)
    print("\n" + report, flush=True)


if __name__ == "__main__":
    main()
