#!/usr/bin/env python3
"""Idempotent Gate 2 (on-policy SFT) + Gate 3 (multimodal zero-judge GRPO) orchestrator for Caveling-2-Mini.

Persists state to ``data/evals/caveling_gate2_gate3_state.json`` after every milestone so restarts resume
cleanly without re-submitting completed Hugging Face Jobs. Keeps ``eval_v3`` and ``eval_v2.2`` ``test`` splits
100% uninspected until a single final checkpoint is locked on ``dev``.
"""

from __future__ import annotations

import argparse
import ast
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


def launch_docker_job(name: str, flavor: str, timeout: str, inner_bash: str) -> str:
    cmd = [
        "hf", "jobs", "run", "--detach",
        "--name", name, "--flavor", flavor, "--timeout", timeout,
        "--secrets", "HF_TOKEN", "--",
        "vllm/vllm-openai:nightly", "bash", "-lc", inner_bash,
    ]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"Failed launching {name}: {p.stderr[-500:]}\n{p.stdout[-500:]}")
    m = re.search(r"\bid:\s*([0-9a-f]{24})\b", p.stdout + "\n" + p.stderr)
    if not m:
        raise RuntimeError(f"Could not parse job id:\n{p.stdout}")
    return m.group(1)


def sync_code_to_dataset(repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=load_hf_token())
    for folder in ("design_edit", "scripts", "eval_v3"):
        if (ROOT / folder).is_dir():
            api.upload_folder(folder_path=str(ROOT / folder), path_in_repo=f"code/{folder}",
                              repo_id=repo_id, repo_type="dataset")


def wait_jobs(job_map: dict[str, str], poll_s: int = 25) -> dict[str, str]:
    while True:
        stages = {k: inspect_stage(jid) for k, jid in job_map.items()}
        print("Jobs:", stages, flush=True)
        if all(st in ("COMPLETED", "ERROR", "CANCELED") for st in stages.values()):
            return stages
        time.sleep(poll_s)


def grade_dev(dataset_spec: str, pred_path: Path, name: str, baseline_path: Path, baseline_name: str) -> dict:
    cmd = [
        sys.executable, "scripts/grade_eval_v2.py",
        "--dataset", dataset_spec,
        "--outputs", str(baseline_path), str(pred_path),
        "--names", baseline_name, name,
        "--split", "dev",
        "--paired-baseline", baseline_name,
        "--checks-only", "--geometry",
    ]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=600)
    out = (p.stdout + ("\n" + p.stderr if p.returncode != 0 else "")).strip()
    summary = {}
    for line in out.splitlines():
        if line.startswith(name + " {"):
            summary = json.loads(line[len(name) + 1:])
    return {"text": out, "summary": summary}


def launch_eval_suite(prefix: str, model: str, adapter: str | None, rl_ds: str,
                      ev3_repo: str, ev2_repo: str, temperature: float = 0.0) -> dict[str, str]:
    ad_flag = f"--adapter {adapter}" if adapter else ""
    temp_flag = f"--temperature {temperature}" if temperature > 0 else ""
    held_name = f"{prefix}_heldout_k4.jsonl"
    j_held = launch_docker_job(
        name=f"{prefix.replace('_', '-')}-held",
        flavor="rtx-pro-6000",
        timeout="2h",
        inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{rl_ds}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {rl_ds} --split heldout --model {model} {ad_flag} \\
  --k 4 --temperature 1.0 --max-new-tokens 8192 --max-model-len 20480 \\
  --out-repo mszarski/design-edit-traces --out-name {held_name}
""",
    )
    ev3_tag = f"ev3_{prefix}_visdiff"
    j_ev3 = launch_docker_job(
        name=f"{prefix.replace('_', '-')}-ev3",
        flavor="rtx-pro-6000",
        timeout="2h",
        inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {ev3_repo} --model {model} {ad_flag} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry {temp_flag} \\
  --results-repo {ev3_repo} --tag {ev3_tag}
""",
    )
    ev22_tag = f"ev22_{prefix}_visdiff"
    j_ev22 = launch_docker_job(
        name=f"{prefix.replace('_', '-')}-ev22",
        flavor="rtx-pro-6000",
        timeout="3h",
        inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {ev2_repo} --model {model} {ad_flag} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry {temp_flag} \\
  --results-repo {ev3_repo} --tag {ev22_tag}
""",
    )
    return {
        "heldout_job": j_held, "heldout_name": held_name,
        "ev3_job": j_ev3, "ev3_tag": ev3_tag,
        "ev22_job": j_ev22, "ev22_tag": ev22_tag,
        "adapter": adapter or "",
    }


def download_eval_suite(suite: dict, model: str, ev3_repo: str) -> tuple[Path, Path, Path]:
    from huggingface_hub import hf_hub_download

    tok = load_hf_token()
    model_slug = model.replace("/", "__")
    ad = suite.get("adapter", "")
    sub_prefix = (ad.split(",")[-1].strip().rsplit("/", 1)[1] + "/") if ad else ""
    p_held = ROOT / "data" / "traces" / suite["heldout_name"]
    p_held.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(hf_hub_download("mszarski/design-edit-traces", suite["heldout_name"], repo_type="dataset", token=tok), p_held)

    p_ev3 = ROOT / "data" / "evals" / f"{suite['ev3_tag']}.json"
    shutil.copyfile(
        hf_hub_download(ev3_repo, f"{model_slug}/{sub_prefix}{suite['ev3_tag']}/eval_test.json", repo_type="dataset", token=tok),
        p_ev3,
    )
    p_ev22 = ROOT / "data" / "evals" / f"{suite['ev22_tag']}.json"
    shutil.copyfile(
        hf_hub_download(ev3_repo, f"{model_slug}/{sub_prefix}{suite['ev22_tag']}/eval_test.json", repo_type="dataset", token=tok),
        p_ev22,
    )
    return p_held, p_ev3, p_ev22


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="caveman-so/caveling-2-mini")
    ap.add_argument("--pool-repo", default="mszarski/design-edits-v14-rl-pool")
    ap.add_argument("--sft-ds-repo", default="mszarski/design-edits-v16-sft-caveling")
    ap.add_argument("--rl-ds-repo", default="mszarski/design-edits-v16-rl-caveling")
    ap.add_argument("--rl-vis-ds-repo", default="mszarski/design-edits-v16-rl-caveling-vision")
    ap.add_argument("--sft-out-repo", default="mszarski/design-edit-sft-caveling-v16")
    ap.add_argument("--grpo-out-repo", default="mszarski/design-edit-grpo-caveling-v16")
    ap.add_argument("--ev3-repo", default="mszarski/design-edits-eval-v3")
    ap.add_argument("--ev2-repo", default="mszarski/design-edits-eval-v2")
    ap.add_argument("--state-file", default="data/evals/caveling_gate2_gate3_state.json")
    ap.add_argument("--eval-temp", type=float, default=0.0)
    args = ap.parse_args()

    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi, create_repo, hf_hub_download

    state_path = ROOT / args.state_file
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    def save() -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2))

    # 1. Wait for 4 rollout shards
    sample_state = json.loads((ROOT / "data/evals/caveling_sample_state.json").read_text())
    merged_traces = ROOT / "data/traces/v16_caveling_review_all.jsonl"
    if not state.get("traces_merged") or not merged_traces.exists():
        stages = wait_jobs({k: v["job_id"] for k, v in sample_state.items()})
        if any(st != "COMPLETED" for st in stages.values()):
            raise RuntimeError(f"Rollout shard failed: {stages}")
        all_rows = []
        for k in sorted(sample_state):
            fn = sample_state[k]["out_name"]
            src = hf_hub_download("mszarski/design-edit-traces", fn, repo_type="dataset", token=load_hf_token())
            all_rows.extend(json.loads(line) for line in open(src) if line.strip())
        all_rows.sort(key=lambda r: r["index"])
        merged_traces.parent.mkdir(parents=True, exist_ok=True)
        merged_traces.write_text("".join(json.dumps(r) + "\n" for r in all_rows))
        state["traces_merged"] = True
        state["n_trace_prompts"] = len(all_rows)
        save()
        print(f"Merged {len(all_rows)} rollout prompts -> {merged_traces}", flush=True)

    # 2. Build SFT & RL datasets (text + vision) with per-substep checkpoints
    if not state.get("datasets_built"):
        sft_jsonl = ROOT / "data/v16_caveling_sft.jsonl"
        if not state.get("sft_ds_pushed"):
            if not sft_jsonl.exists() or sft_jsonl.stat().st_size == 0:
                subprocess.run(
                    [
                        sys.executable, "scripts/filter_traces.py",
                        "--dataset", args.pool_repo,
                        "--traces", str(merged_traces),
                        "--review", "--review-geometry", "--select", "median", "--max-confirm-ratio", "0.25",
                        "--out", str(sft_jsonl),
                    ],
                    cwd=str(ROOT), env=env_with_token(), check=True,
                )
            sft_rows = [json.loads(line) for line in open(sft_jsonl) if line.strip()]
            create_repo(args.sft_ds_repo, repo_type="dataset", private=True, exist_ok=True, token=load_hf_token())
            Dataset.from_list(sft_rows).push_to_hub(args.sft_ds_repo, split="train", private=True, token=load_hf_token())
            sync_code_to_dataset(args.sft_ds_repo)
            state["n_sft_rows"] = len(sft_rows)
            state["sft_ds_pushed"] = True
            save()
            print(f"Pushed {len(sft_rows)} SFT rows -> {args.sft_ds_repo}", flush=True)

        if not state.get("rl_ds_pushed"):
            subprocess.run(
                [
                    sys.executable, "scripts/build_v14_rl.py",
                    "--dataset", args.pool_repo,
                    "--traces", str(merged_traces),
                    "--out-dir", str(ROOT / "data/v16_caveling_rl"),
                    "--geometry", "--confirm-share", "0.30", "--revert-share", "0.20",
                    "--push", args.rl_ds_repo,
                ],
                cwd=str(ROOT), env=env_with_token(), check=True,
            )
            sync_code_to_dataset(args.rl_ds_repo)
            state["rl_ds_pushed"] = True
            save()
            print(f"Pushed text RL dataset -> {args.rl_ds_repo}", flush=True)

        if not state.get("rl_vis_ds_pushed"):
            subprocess.run(
                [
                    sys.executable, "scripts/build_v14_rl.py",
                    "--dataset", args.pool_repo,
                    "--traces", str(merged_traces),
                    "--out-dir", str(ROOT / "data/v16_caveling_rl_vis"),
                    "--geometry", "--review-vision", "--confirm-share", "0.30", "--revert-share", "0.20",
                    "--push", args.rl_vis_ds_repo,
                ],
                cwd=str(ROOT), env=env_with_token(), check=True,
            )
            sync_code_to_dataset(args.rl_vis_ds_repo)
            state["rl_vis_ds_pushed"] = True
            save()
            print(f"Pushed multimodal RL dataset -> {args.rl_vis_ds_repo}", flush=True)

        state["datasets_built"] = True
        save()
        print("Built & pushed SFT + RL + RL-Vision datasets!", flush=True)

    # 3. Launch Base Heldout + Base ev22 + Gate 2 SFT in parallel
    if not state.get("sft_job") or inspect_stage(state["sft_job"]) in ("ERROR", "CANCELED"):
        for repo_to_sync in (args.sft_ds_repo, args.rl_ds_repo, args.rl_vis_ds_repo, args.ev3_repo):
            sync_code_to_dataset(repo_to_sync)
        j_sft = launch_docker_job(
            name="caveling-v16-sft",
            flavor="rtx-pro-6000",
            timeout="3h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20"
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.sft_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_sft.py \\
  --dataset {args.sft_ds_repo} \\
  --model {args.model} \\
  --output {args.sft_out_repo} \\
  --epochs 1.0 --lr 1e-4 --lora-r 32 \\
  --batch-size 1 --grad-accum 16 --max-length 8192 \\
  --val-frac 0.05 --adapter-only --report-to none
""",
        )
        state["sft_job"] = j_sft
        save()
        print(f"Launched Gate 2 SFT: {j_sft}", flush=True)

    if not state.get("base_heldout_job"):
        j_bh = launch_docker_job(
            name="caveling-base-heldout",
            flavor="rtx-pro-6000",
            timeout="2h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.rl_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {args.rl_ds_repo} --split heldout --model {args.model} \\
  --k 4 --temperature 1.0 --max-new-tokens 8192 --max-model-len 20480 \\
  --out-repo mszarski/design-edit-traces --out-name v16_caveling_base_heldout_k4.jsonl
""",
        )
        j_bev22 = launch_docker_job(
            name="caveling-base-ev22",
            flavor="rtx-pro-6000",
            timeout="3h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {args.ev2_repo} --model {args.model} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry \\
  --results-repo {args.ev3_repo} --tag ev22_caveling_base_visdiff
""",
        )
        state["base_heldout_job"] = j_bh
        state["base_ev22_job"] = j_bev22
        save()

    api = HfApi(token=load_hf_token())
    state.setdefault("grpo_ck_evals", {})
    state.setdefault("grpo_ck_grades", {})

    def _grade_suite_if_ready(ck_name: str, suite: dict) -> bool:
        if ck_name in state["grpo_ck_grades"]:
            return True
        st_ck = {
            "held": inspect_stage(suite["heldout_job"]),
            "ev3": inspect_stage(suite["ev3_job"]),
            "ev22": inspect_stage(suite["ev22_job"]),
        }
        if any(v not in ("COMPLETED", "ERROR", "CANCELED") for v in st_ck.values()):
            return False
        if any(v != "COMPLETED" for v in st_ck.values()):
            print(f"Warning: {ck_name} eval failed: {st_ck}", flush=True)
            state["grpo_ck_grades"][ck_name] = {"error": st_ck}
            save()
            return True
        p_h, p_3, p_2 = download_eval_suite(suite, args.model, args.ev3_repo)
        h_txt = subprocess.run(
            [sys.executable, "scripts/score_heldout.py", "--dataset", args.rl_ds_repo,
             "--traces", str(ROOT / "data/traces/v16_caveling_base_heldout_k4.jsonl"), str(p_h)],
            cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), check=True,
        ).stdout.strip()
        g3 = grade_dev(args.ev3_repo, p_3, ck_name, ROOT / "data/evals/caveling_visdiff.json", "caveling_visdiff")
        g2 = grade_dev(
            str(ROOT / "data/evals/eval_v22.jsonl"), p_2, ck_name,
            ROOT / "data/evals/ev22_caveling_base_visdiff.json", "caveling_base_visdiff",
        )
        state["grpo_ck_grades"][ck_name] = {"heldout": h_txt, "ev3_dev": g3, "ev22_dev": g2}
        save()
        print(f"=== {ck_name} ===\n{h_txt}\n{g3['text']}\n{g2['text']}", flush=True)
        return True

    # Unified concurrent polling across SFT, Direct-from-Base GRPO, and (if SFT >= 0.830) SFT->GRPO
    while True:
        st_sft = inspect_stage(state["sft_job"])
        st_bh = inspect_stage(state["base_heldout_job"])
        st_b2 = inspect_stage(state["base_ev22_job"])
        st_dir = inspect_stage(state["grpo_direct_job"]) if state.get("grpo_direct_job") else "NONE"
        st_sgrpo = inspect_stage(state["grpo_job"]) if state.get("grpo_job") else "NONE"
        print(f"Poll: sft={st_sft} grpo_direct={st_dir} sft_grpo={st_sgrpo}", flush=True)

        # Launch SFT eval suite immediately upon SFT completion
        if st_sft == "COMPLETED" and not state.get("sft_eval_suite"):
            state["sft_eval_suite"] = launch_eval_suite(
                prefix="v16_caveling_sft",
                model=args.model,
                adapter=f"{args.sft_out_repo}/adapter",
                rl_ds=args.rl_ds_repo,
                ev3_repo=args.ev3_repo,
                ev2_repo=args.ev2_repo,
                temperature=args.eval_temp,
            )
            save()
            print("Launched SFT eval suite!", flush=True)

        # Grade SFT eval suite once ready, and optionally kick off SFT->GRPO if SFT >= 0.830 on dev
        if state.get("sft_eval_suite") and not state.get("sft_graded") and st_bh == "COMPLETED" and st_b2 == "COMPLETED":
            ste = state["sft_eval_suite"]
            st_se = {k: inspect_stage(ste[f"{k}_job"]) for k in ("heldout", "ev3", "ev22")}
            if all(v == "COMPLETED" for v in st_se.values()):
                p_bh = ROOT / "data/traces/v16_caveling_base_heldout_k4.jsonl"
                if not p_bh.exists():
                    shutil.copyfile(
                        hf_hub_download("mszarski/design-edit-traces", "v16_caveling_base_heldout_k4.jsonl",
                                        repo_type="dataset", token=load_hf_token()),
                        p_bh,
                    )
                p_bev22 = ROOT / "data/evals/ev22_caveling_base_visdiff.json"
                if not p_bev22.exists():
                    shutil.copyfile(
                        hf_hub_download(args.ev3_repo, f"{args.model.replace('/', '__')}/ev22_caveling_base_visdiff/eval_test.json",
                                        repo_type="dataset", token=load_hf_token()),
                        p_bev22,
                    )
                p_sh, p_sev3, p_sev22 = download_eval_suite(ste, args.model, args.ev3_repo)
                h_out = subprocess.run(
                    [sys.executable, "scripts/score_heldout.py", "--dataset", args.rl_ds_repo,
                     "--traces", str(p_bh), str(p_sh)],
                    cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), check=True,
                ).stdout.strip()
                g_ev3 = grade_dev(args.ev3_repo, p_sev3, "v16_caveling_sft",
                                  ROOT / "data/evals/caveling_visdiff.json", "caveling_visdiff")
                g_ev22 = grade_dev(str(ROOT / "data/evals/eval_v22.jsonl"), p_sev22, "v16_caveling_sft",
                                   p_bev22, "caveling_base_visdiff")
                state["sft_heldout_txt"] = h_out
                state["sft_ev3_dev"] = g_ev3
                state["sft_ev22_dev"] = g_ev22
                state["sft_graded"] = True
                sft_pg = float(g_ev3["summary"].get("pass_geo", 0.0))
                state["grpo_use_sft_init"] = sft_pg >= 0.830
                save()
                print("SFT Heldout:\n", h_out, "\nSFT ev3 dev:\n", g_ev3["text"], "\nSFT ev22 dev:\n", g_ev22["text"], flush=True)
                if state["grpo_use_sft_init"] and not state.get("grpo_job"):
                    j_grpo = launch_docker_job(
                        name="caveling-v16-grpo-sft-vis",
                        flavor="rtx-pro-6000x2",
                        timeout="6h",
                        inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.rl_vis_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_grpo.py \\
  --dataset {args.rl_vis_ds_repo} \\
  --model {args.model} --sft-adapter {args.sft_out_repo}/adapter \\
  --output {args.grpo_out_repo} \\
  --vllm-server --vision --max-image-width 1440 --reward checks --geometry \\
  --uncovered-penalty 0.10 --keep-out-penalty 0.25 \\
  --lr 2e-5 --beta 0.0 --lora-r 32 \\
  --num-generations 8 --batch-size 1 --grad-accum 32 \\
  --max-completion-length 5120 --max-model-len 14336 \\
  --max-steps 20 --save-steps 5 --logging-steps 2 \\
  --adapter-only --report-to none
""",
                    )
                    state["grpo_job"] = j_grpo
                    save()
                    print(f"Launched SFT->GRPO Multimodal: {j_grpo}", flush=True)

        # Check Direct-from-Base GRPO checkpoints (direct_ck10, direct_ck20)
        if state.get("grpo_direct_job"):
            dir_out = state["grpo_direct_out_repo"]
            dir_ckpt = f"{dir_out}-ckpt"
            try:
                dfiles = set(api.list_repo_files(dir_ckpt))
            except Exception:  # noqa: BLE001
                dfiles = set()
            if "checkpoint-10/adapter_model.safetensors" in dfiles and "direct_ck10" not in state["grpo_ck_evals"]:
                state["grpo_ck_evals"]["direct_ck10"] = launch_eval_suite(
                    prefix="v16_caveling_direct_ck10", model=args.model, adapter=f"{dir_ckpt}/checkpoint-10",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                    temperature=args.eval_temp,
                )
                save()
                print("Launched direct_ck10 evals!", flush=True)
            if st_dir == "COMPLETED" and "direct_ck20" not in state["grpo_ck_evals"]:
                state["grpo_ck_evals"]["direct_ck20"] = launch_eval_suite(
                    prefix="v16_caveling_direct_ck20", model=args.model, adapter=f"{dir_out}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                    temperature=args.eval_temp,
                )
                save()
                print("Launched direct_ck20 evals!", flush=True)

        # Check Fast Direct GRPO checkpoints (fast_ck5, fast_ck10, fast_ck15, fast_ck20) if launched
        st_fast = inspect_stage(state["grpo_fast_job"]) if state.get("grpo_fast_job") else "NONE"
        print(f"  grpo_fast={st_fast}", flush=True)
        if state.get("grpo_fast_job"):
            f_out = state["grpo_fast_out_repo"]
            f_ckpt = f"{f_out}-ckpt"
            try:
                ffiles = set(api.list_repo_files(f_ckpt))
            except Exception:  # noqa: BLE001
                ffiles = set()
            for step_n in (5, 10, 15):
                ck_key = f"fast_ck{step_n}"
                if f"checkpoint-{step_n}/adapter_model.safetensors" in ffiles and ck_key not in state["grpo_ck_evals"]:
                    state["grpo_ck_evals"][ck_key] = launch_eval_suite(
                        prefix=f"v16_caveling_{ck_key}", model=args.model, adapter=f"{f_ckpt}/checkpoint-{step_n}",
                        rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                        temperature=args.eval_temp,
                    )
                    save()
                    print(f"Launched {ck_key} evals!", flush=True)
            if st_fast == "COMPLETED" and "fast_ck20" not in state["grpo_ck_evals"]:
                state["grpo_ck_evals"]["fast_ck20"] = launch_eval_suite(
                    prefix="v16_caveling_fast_ck20", model=args.model, adapter=f"{f_out}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                    temperature=args.eval_temp,
                )
                save()
                print("Launched fast_ck20 evals!", flush=True)

        # Check SFT->GRPO checkpoints (sft_ck10, sft_ck20) if launched
        if state.get("grpo_job"):
            s_ckpt = f"{args.grpo_out_repo}-ckpt"
            try:
                sfiles = set(api.list_repo_files(s_ckpt))
            except Exception:  # noqa: BLE001
                sfiles = set()
            if "checkpoint-10/adapter_model.safetensors" in sfiles and "sft_ck10" not in state["grpo_ck_evals"]:
                state["grpo_ck_evals"]["sft_ck10"] = launch_eval_suite(
                    prefix="v16_caveling_sft_ck10", model=args.model,
                    adapter=f"{args.sft_out_repo}/adapter,{s_ckpt}/checkpoint-10",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                    temperature=args.eval_temp,
                )
                save()
                print("Launched sft_ck10 evals!", flush=True)
            if st_sgrpo == "COMPLETED" and "sft_ck20" not in state["grpo_ck_evals"]:
                state["grpo_ck_evals"]["sft_ck20"] = launch_eval_suite(
                    prefix="v16_caveling_sft_ck20", model=args.model,
                    adapter=f"{args.sft_out_repo}/adapter,{args.grpo_out_repo}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                    temperature=args.eval_temp,
                )
                save()
                print("Launched sft_ck20 evals!", flush=True)

        all_ck_done = all(_grade_suite_if_ready(k, v) for k, v in state["grpo_ck_evals"].items())
        sft_done = state.get("sft_graded", False) or st_sft in ("ERROR", "CANCELED")
        dir_done = (not state.get("grpo_direct_job")) or st_dir in ("COMPLETED", "ERROR", "CANCELED")
        fast_done = (not state.get("grpo_fast_job")) or st_fast in ("COMPLETED", "ERROR", "CANCELED")
        sgrpo_done = (not state.get("grpo_job")) or st_sgrpo in ("COMPLETED", "ERROR", "CANCELED")
        if sft_done and dir_done and fast_done and sgrpo_done and all_ck_done:
            print("All Gate 2 & Gate 3 training + dev evals completed!", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
