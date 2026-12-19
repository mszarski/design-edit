#!/usr/bin/env python3
"""Muse-Glimmer 1.5 (30B) base-model probe for v19 — dev/heldout only, fully pinned and resumable.

Question: is ``meta-models/Muse-Glimmer-1.5-30B`` a better v19 base than Caveling (v18)?

Stages (state in ``data/evals/glimmer15_probe_state.json``; rerun the script to resume):
  0. smoke     4 heldout prompts x k=1 with the Turn-2 review round -> check the to=self / to=user parse.
  1. zeroshot  heldout k=4 + eval_v3 + eval_v2.2 single-shot suites (same flags as the v17/v18 suites).
  2. sft       LoRA SFT on the union of the Caveling v16+v17+v18 SFT sets (identical rows Caveling learned from).
  3. sft_eval  the same suites on the SFT adapter.
  4. grade     eval_v3 / eval_v2.2 graded on ``--split dev`` ONLY (paired vs the locked v18), heldout pass rates.

Decision rule (fixed before any result): adopt Glimmer 1.5 as the v19 base only if the SFT model is >= v18 on
eval_v3 dev pass_geo (0.886) AND better than v18 on heldout. Test splits are never graded here.

Pins: Glimmer weights @ GLIMMER_REV (snapshot to /tmp/glimmer15), vLLM image ``nightly-<sha>`` with the single-file
model patch from vllm-project/vllm#75696 @ VLLM_PR_SHA (Glimmer 1.5 ij image position encoding; not yet merged),
transformers==5.27.1 (checked: all 1,436 checkpoint tensors map onto MuseGlimmerForConditionalGeneration).

  HF_TOKEN=... python3 scripts/run_glimmer15_probe.py [--smoke-only]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_caveling_gate2_gate3 import (  # noqa: E402
    env_with_token,
    grade_dev,
    inspect_stage,
    load_hf_token,
    sync_code_to_dataset,
)

GLIMMER = "meta-models/Muse-Glimmer-1.5-30B"
GLIMMER_REV = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
LOCAL_MODEL = "/tmp/glimmer15"
MODEL_SLUG = LOCAL_MODEL.replace("/", "__")
VLLM_IMAGE = "vllm/vllm-openai:nightly-9192bb291ca9f67c264152a46458a9dbf97daf48"
VLLM_PR_SHA = "9a768a06047ee64ea7c9b8598d4f3c67e3174162"
TRANSFORMERS_PIN = "transformers==5.27.1"
# Meta recommends reasoning_effort high/xhigh for coding; "high" keeps 2-turn episodes inside the 12k token budget.
TKW = '{"reasoning_effort": "high"}'

SFT_SOURCES = (
    "mszarski/design-edits-v16-sft-caveling",
    "mszarski/design-edits-v17-sft-caveling",
    "mszarski/design-edits-v18-sft-caveling",
)
SFT_DS = "mszarski/design-edits-glimmer15-sft"
SFT_OUT = "mszarski/design-edit-sft-glimmer15"
RL_DS = "mszarski/design-edits-v18-rl-caveling"  # heldout split (same prompts every Caveling candidate was scored on)
EV3 = "mszarski/design-edits-eval-v3"
EV22_REPO = "mszarski/design-edits-eval-v2"
EV22_LOCAL = ROOT / "data/evals/eval_v22.jsonl"
V18_EV3 = ROOT / "data/evals/ev3_v18_ck10.json"
V18_EV22 = ROOT / "data/evals/ev22_v18_ck10.json"
V18_HELD = ROOT / "data/traces/v18_ck10_heldout_k4.jsonl"
STATE = ROOT / "data/evals/glimmer15_probe_state.json"


def prelude(code_repo: str, *, train: bool = False) -> str:
    deps = ('"trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" bitsandbytes' if train
            else '"datasets>=3.0" "huggingface_hub>=0.34" "trl>=1.17.1" "peft>=0.20" accelerate playwright')
    return f"""set -euo pipefail
uv pip install --system -q -U {deps} "{TRANSFORMERS_PIN}"
VLLM_DIR=$(python3 -c 'import os, vllm; print(os.path.dirname(vllm.__file__))')
curl -fsSL https://raw.githubusercontent.com/ruanslv/vllm/{VLLM_PR_SHA}/vllm/model_executor/models/muse_glimmer.py \\
  -o "$VLLM_DIR/model_executor/models/muse_glimmer.py"
python3 -c 'import vllm, transformers; print("vllm", vllm.__version__, "transformers", transformers.__version__)'
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{GLIMMER}", revision="{GLIMMER_REV}", local_dir="{LOCAL_MODEL}")'
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{code_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
"""


def launch(name: str, flavor: str, timeout: str, bash: str) -> str:
    cmd = ["hf", "jobs", "run", "--detach", "--name", name, "--flavor", flavor, "--timeout", timeout,
           "--secrets", "HF_TOKEN", "--", VLLM_IMAGE, "bash", "-lc", bash]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=120)
    m = re.search(r"\bid:\s*([0-9a-f]{24})\b", p.stdout + "\n" + p.stderr)
    if p.returncode != 0 or not m:
        raise RuntimeError(f"launch {name} failed: {p.stderr[-800:]}\n{p.stdout[-800:]}")
    print(f"launched {name}: {m.group(1)}", flush=True)
    return m.group(1)


def heldout_cmd(code_repo: str, out_name: str, adapter: str | None, n: int | None = None, k: int = 4,
                extra: str = "") -> str:
    ad = f"--adapter {adapter}" if adapter else ""
    nn = f"--n {n}" if n else ""
    return prelude(code_repo) + f"""python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {RL_DS} --split heldout --model {LOCAL_MODEL} {ad} {nn} {extra} --template-kwargs '{TKW}' \\
  --k {k} --temperature 1.0 --max-new-tokens 8192 --max-model-len 20480 \\
  --out-repo mszarski/design-edit-traces --out-name {out_name}
"""


def eval_cmd(code_repo: str, dataset: str, tag: str, adapter: str | None) -> str:
    ad = f"--adapter {adapter}" if adapter else ""
    return prelude(code_repo) + f"""python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {dataset} --model {LOCAL_MODEL} {ad} --template-kwargs '{TKW}' \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry \\
  --retry-invalid 2 --retry-temperature 0.5 --retry-presence-penalty 0.1 \\
  --results-repo {EV3} --tag {tag}
"""


def launch_suite(prefix: str, adapter: str | None) -> dict[str, str]:
    return {
        "heldout_job": launch(f"{prefix}-held", "rtx-pro-6000", "3h", heldout_cmd(RL_DS, f"{prefix}_heldout_k4.jsonl", adapter)),
        "ev3_job": launch(f"{prefix}-ev3", "rtx-pro-6000", "3h", eval_cmd(EV3, EV3, f"ev3_{prefix}", adapter)),
        "ev22_job": launch(f"{prefix}-ev22", "rtx-pro-6000", "3h", eval_cmd(EV3, EV22_REPO, f"ev22_{prefix}", adapter)),
        "prefix": prefix,
        "adapter": adapter or "",
    }


def build_sft_union() -> dict[str, int]:
    """Concatenate the Caveling SFT sets (dedup on prompt+completion), keeping design_system (AGENTS.md)."""
    from datasets import Dataset, concatenate_datasets, load_dataset

    cols = ["prompt", "completion", "before", "after", "kind", "instruction", "design_system", "turn", "episode"]
    parts = []
    for rid in SFT_SOURCES:
        d = load_dataset(rid, split="train", token=load_hf_token())
        parts.append(d.select_columns(cols).add_column("source", [rid.split("/")[-1]] * len(d)))
    allr = concatenate_datasets(parts)
    seen, keep = set(), []
    for i, r in enumerate(allr):
        key = json.dumps([r["prompt"], r["completion"]], sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            keep.append(i)
    uni = allr.select(keep)
    assert "design_system" in uni.column_names
    uni.push_to_hub(SFT_DS, private=True, token=load_hf_token())
    sync_code_to_dataset(SFT_DS)
    return {"rows": len(uni), "raw": len(allr), **{rid.split("/")[-1]: sum(1 for s in uni["source"] if s == rid.split("/")[-1]) for rid in SFT_SOURCES}}


def done(jid: str) -> str:
    st = inspect_stage(jid)
    return st if st in ("COMPLETED", "ERROR", "CANCELED") else ""


def grade_suite(suite: dict) -> dict:
    from huggingface_hub import hf_hub_download

    tok = load_hf_token()
    prefix = suite["prefix"]
    sub = (suite["adapter"].split(",")[-1].strip().rsplit("/", 1)[1] + "/") if suite["adapter"] else ""
    res_slug = MODEL_SLUG
    p_held = ROOT / "data/traces" / f"{prefix}_heldout_k4.jsonl"
    shutil.copyfile(hf_hub_download("mszarski/design-edit-traces", p_held.name, repo_type="dataset", token=tok), p_held)
    out = {}
    for key, tag, ds_spec, base in (("ev3_dev", f"ev3_{prefix}", EV3, V18_EV3),
                                    ("ev22_dev", f"ev22_{prefix}", str(EV22_LOCAL), V18_EV22)):
        dst = ROOT / "data/evals" / f"{tag}.json"
        shutil.copyfile(hf_hub_download(EV3, f"{res_slug}/{sub}{tag}/eval_test.json", repo_type="dataset", token=tok), dst)
        out[key] = grade_dev(ds_spec, dst, prefix, base, "v18_ck10")  # grade_dev hard-codes --split dev
    held = subprocess.run([sys.executable, "scripts/score_heldout.py", "--dataset", RL_DS, "--traces", str(V18_HELD), str(p_held)],
                          cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), check=True)
    out["heldout"] = held.stdout.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true", help="proceed after a manually-verified smoke run")
    args = ap.parse_args()
    state = json.loads(STATE.read_text()) if STATE.exists() else {}

    def save() -> None:
        STATE.write_text(json.dumps(state, indent=2))

    state.setdefault("pins", {"glimmer_rev": GLIMMER_REV, "vllm_image": VLLM_IMAGE, "vllm_pr_sha": VLLM_PR_SHA,
                              "transformers": TRANSFORMERS_PIN, "template_kwargs": TKW})
    if not state.get("code_synced"):
        sync_code_to_dataset(RL_DS)
        sync_code_to_dataset(EV3)
        state["code_synced"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        save()

    if not state.get("smoke_job"):
        # Text 2-turn path (sample_traces --review) + the vision review path (eval_model --review-image) on 4 heldout
        # prompts; no eval_v3/eval_v2.2 rows are touched.
        smoke = heldout_cmd(RL_DS, "glimmer15_smoke.jsonl", None, n=4, k=1, extra="--review --review-geometry")
        smoke += f"""python3 /tmp/repo/code/scripts/eval_model.py --dataset {RL_DS} --splits heldout --n 4 --no-push \\
  --model {LOCAL_MODEL} --template-kwargs '{TKW}' --vllm --batch 4 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry
"""
        state["smoke_job"] = launch("glimmer15-smoke", "rtx-pro-6000", "90m", smoke)
        save()
    if args.smoke_only:
        return
    if not args.skip_smoke:
        while not done(state["smoke_job"]):
            time.sleep(30)
        if inspect_stage(state["smoke_job"]) != "COMPLETED":
            raise SystemExit(f"smoke failed: {state['smoke_job']}")

    if not state.get("zeroshot"):
        state["zeroshot"] = launch_suite("glimmer15_zs", None)
        save()
    if not state.get("sft_counts"):
        state["sft_counts"] = build_sft_union()
        save()
    if not state.get("sft_job"):
        state["sft_job"] = launch("glimmer15-sft", "h200", "5h", prelude(SFT_DS, train=True) + f"""python3 /tmp/repo/code/scripts/train_sft.py \\
  --dataset {SFT_DS} --model {LOCAL_MODEL} --output {SFT_OUT} --template-kwargs '{TKW}' \\
  --epochs 1.0 --lr 1e-4 --lora-r 32 --batch-size 1 --grad-accum 16 \\
  --max-length 8192 --val-frac 0.05 --adapter-only --report-to none --seed 0
""")
        save()

    state.setdefault("grades", {})
    while True:
        if not state.get("sft_suite") and done(state["sft_job"]) == "COMPLETED":
            state["sft_suite"] = launch_suite("glimmer15_sft", f"{SFT_OUT}/adapter")
            save()
        elif done(state["sft_job"]) in ("ERROR", "CANCELED") and not state.get("sft_suite"):
            print("SFT job failed:", state["sft_job"], flush=True)
            state["grades"].setdefault("glimmer15_sft", {"error": "sft failed"})
            save()
        for key in ("zeroshot", "sft_suite"):
            suite = state.get(key)
            if not suite or suite["prefix"] in state["grades"]:
                continue
            sts = {k: done(suite[k]) for k in ("heldout_job", "ev3_job", "ev22_job")}
            if all(sts.values()):
                if any(v != "COMPLETED" for v in sts.values()):
                    state["grades"][suite["prefix"]] = {"error": sts}
                else:
                    g = grade_suite(suite)
                    state["grades"][suite["prefix"]] = g
                    print(f"=== {suite['prefix']} ===\n{g['heldout']}\n{g['ev3_dev']['text']}\n{g['ev22_dev']['text']}", flush=True)
                save()
        if "glimmer15_zs" in state["grades"] and "glimmer15_sft" in state["grades"]:
            print("Glimmer 1.5 probe complete.", flush=True)
            return
        time.sleep(60)


if __name__ == "__main__":
    main()
