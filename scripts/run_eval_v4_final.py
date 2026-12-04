#!/usr/bin/env python3
"""Single-shot eval_v4 final evaluation (#4B), resumable via a state file.

  1. wait for the 4 authoring shards (data/evals/eval_v4_shards.json) to finish;
  2. deterministically merge them -> mszarski/design-edits-eval-v4 (SHA-1 whole-screen dev/test split);
  3. launch ONE eval per model on the full benchmark (identical flags to the eval_v3 / eval_v2.2 runs):
       v17   mszarski/design-edit-caveling-v17   --revise-rounds 1 --review-image --review-geometry --retry-invalid 2
       v18   mszarski/design-edit-caveling-v18   (standalone export, no adapter; same flags)
       v15   google/gemma-4-31B-it + v14 ck20 + v15 ck10 adapters  --revise-rounds 1 --review-image-structural --review-geometry
  4. download, build reference-free cascades (v17->v15, v18->v15) with scripts/cascade_eval.py --geometry, and grade
     --split test and --split all ONCE with paired bootstrap CIs vs v17 -> data/evals/final_v18/test_grades_ev4.txt.

  HF_TOKEN=... python3 -u scripts/run_eval_v4_final.py
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_caveling_gate2_gate3 import env_with_token, inspect_stage, launch_docker_job, load_hf_token  # noqa: E402

EV4 = "mszarski/design-edits-eval-v4"
STATE = ROOT / "data/evals/eval_v4_final_state.json"
OUT = ROOT / "data/evals/final_v18"
TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "CANCELLED", "DELETED"}
CAV_FLAGS = "--revise-rounds 1 --review-image --review-geometry --retry-invalid 2 --retry-temperature 0.5 --retry-presence-penalty 0.1"
MODELS = {
    "v17": ("mszarski/design-edit-caveling-v17", "", CAV_FLAGS),
    "v18": ("mszarski/design-edit-caveling-v18", "", CAV_FLAGS),
    "v15": ("google/gemma-4-31B-it",
            "mszarski/design-edit-grpo-v14-gemma-31b-ckpt/checkpoint-20,mszarski/design-edit-grpo-gemma-v15-ckpt/checkpoint-10",
            "--revise-rounds 1 --review-image-structural --review-geometry"),
}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=1))


def run(cmd: list[str], timeout: int = 3600) -> str:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=timeout)
    out = p.stdout + ("\n" + p.stderr if p.returncode else "")
    if p.returncode:
        raise RuntimeError(f"{' '.join(cmd[:4])} failed:\n{out[-3000:]}")
    return out


def main() -> None:
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    OUT.mkdir(parents=True, exist_ok=True)
    shards = {k: v for k, v in json.loads((ROOT / "data/evals/eval_v4_shards.json").read_text()).items() if k.startswith("shard")}

    while not st.get("shards_done"):
        stages = {k: inspect_stage(v) for k, v in shards.items()}
        print(f"[{time.strftime('%H:%M:%S')}] shards {stages}", flush=True)
        if all(s in TERMINAL for s in stages.values()):
            st["shards_done"], st["shard_stages"] = True, stages
            save(st)
            break
        time.sleep(300)

    if not st.get("merged"):
        from huggingface_hub import HfApi

        api = HfApi(token=load_hf_token())
        repos = []
        for k in sorted(shards):
            rid = f"mszarski/design-edits-eval-v4-{k}"
            try:
                if "eval_v4.jsonl" in api.list_repo_files(rid, repo_type="dataset"):
                    repos.append(rid)
            except Exception:  # noqa: BLE001
                print(f"no data in {rid}", flush=True)
        out = run([sys.executable, "-u", "scripts/build_eval_v4.py", "--merge-repos", ",".join(repos),
                   "--work", "data/eval_v4_work_merged", "--out", "data/evals/eval_v4.jsonl", "--push", EV4])
        print(out[-1500:], flush=True)
        rows = [json.loads(x) for x in (ROOT / "data/evals/eval_v4.jsonl").read_text().splitlines() if x.strip()]
        n_test = sum(r["split"] == "test" for r in rows)
        dev_s = {r["screen_id"] for r in rows if r["split"] == "dev"}
        test_s = {r["screen_id"] for r in rows if r["split"] == "test"}
        assert not (dev_s & test_s), "screen leaked across dev/test"
        assert not any('"judge"' in r["checks"] for r in rows), "judge check in eval_v4"
        st.update(merged=True, n_total=len(rows), n_test=n_test, shard_repos=repos)
        save(st)
        print(f"eval_v4 merged: total={len(rows)} test={n_test}", flush=True)

    if not st.get("eval_jobs"):
        jobs = {}
        for name, (model, adapter, flags) in MODELS.items():
            ad = f"--adapter {adapter}" if adapter else ""
            jobs[name] = launch_docker_job(
                name=f"ev4-final-{name}", flavor="rtx-pro-6000", timeout="4h",
                inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -m playwright install --with-deps chromium >/dev/null
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{EV4}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {EV4} --model {model} {ad} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  {flags} \\
  --results-repo {EV4} --tag ev4_{name}
""")
            print(f"launched ev4 {name}: {jobs[name]}", flush=True)
        st["eval_jobs"] = jobs
        save(st)

    while not st.get("evals_done"):
        stages = {k: inspect_stage(v) for k, v in st["eval_jobs"].items()}
        print(f"[{time.strftime('%H:%M:%S')}] evals {stages}", flush=True)
        if all(s in TERMINAL for s in stages.values()):
            st["evals_done"], st["eval_stages"] = True, stages
            save(st)
            break
        time.sleep(120)

    from huggingface_hub import hf_hub_download

    paths = {}
    for name, (model, adapter, _) in MODELS.items():
        sub = (adapter.split(",")[-1].strip().rsplit("/", 1)[1] + "/") if adapter else ""
        dst = OUT / f"ev4_{name}.json"
        shutil.copyfile(hf_hub_download(EV4, f"{model.replace('/', '__')}/{sub}ev4_{name}/eval_test.json",
                                        repo_type="dataset", token=load_hf_token()), dst)
        paths[name] = str(dst)
    report = []
    for fast in ("v17", "v18"):
        o = run([sys.executable, "scripts/cascade_eval.py", "--dataset", "data/evals/eval_v4.jsonl", "--fast", paths[fast],
                 "--slow", paths["v15"], "--geometry", "--out", str(OUT / f"ev4_cascade_{fast}_v15.json")])
        report.append(o.strip().splitlines()[-2] if len(o.strip().splitlines()) > 1 else o)
        paths[f"casc_{fast}_v15"] = str(OUT / f"ev4_cascade_{fast}_v15.json")
    names = ["v17", "v18", "v15", "casc_v17_v15", "casc_v18_v15"]
    for sp in ("test", "all"):
        o = run([sys.executable, "scripts/grade_eval_v2.py", "--dataset", "data/evals/eval_v4.jsonl",
                 "--outputs", *[paths[n] for n in names], "--names", *names, "--split", sp,
                 "--paired-baseline", "v17", "--checks-only", "--geometry"])
        report.append(f"##### eval_v4 split={sp}\n" + o)
    (OUT / "test_grades_ev4.txt").write_text("\n".join(report))
    st["graded"] = True
    save(st)
    print("\n".join(report), flush=True)


if __name__ == "__main__":
    main()
