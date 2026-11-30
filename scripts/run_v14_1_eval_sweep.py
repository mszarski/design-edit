#!/usr/bin/env python3
"""Automated checkpoint watcher and strict dev-only evaluation orchestrator for v14.1 GRPO.

Watches a running Hugging Face Jobs GRPO run, launches detached ``h200`` evaluation jobs
(``heldout`` k=4 sampling, ``eval_v3`` + 1 review round, and ``eval_v2.2`` + 1 review round)
as each ``checkpoint-N`` lands on the Hub, downloads results locally, and scores **only**
``heldout`` and ``dev`` splits (leaving ``test`` splits 100% untouched for single-shot final
reporting after checkpoint selection).

Example:
    python3 scripts/run_v14_1_eval_sweep.py \
        --train-job-id 6b0bbbbd54072e8b716fc933 \
        --ckpt-repo mszarski/design-edit-grpo-gemma-v14-1-ckpt \
        --final-repo mszarski/design-edit-grpo-gemma-v14-1 \
        --checkpoints 10,20,30,40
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
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if token_path.exists():
        return token_path.read_text().strip()
    raise RuntimeError("HF_TOKEN not found in environment or ~/.cache/huggingface/token")


def env_with_token() -> dict[str, str]:
    env = dict(os.environ)
    env["HF_TOKEN"] = load_hf_token()
    env["HF_HUB_DISABLE_EXPERIMENTAL_WARNING"] = "1"
    return env


def parse_job_id(stdout: str) -> str:
    m = re.search(r"\bid:\s*([0-9a-f]{24})\b", stdout)
    if not m:
        raise RuntimeError(f"Could not parse HF job ID from output:\n{stdout[-600:]}")
    return m.group(1)


def inspect_job(job_id: str) -> dict:
    p = subprocess.run(
        ["hf", "jobs", "inspect", "--format", "json", job_id],
        capture_output=True, text=True, env=env_with_token(), timeout=60,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return {"status": {"stage": "UNKNOWN", "message": p.stderr.strip()[:200]}}
    data = json.loads(p.stdout)
    return data[0] if isinstance(data, list) and data else data


def job_stage(info: dict) -> str:
    st = info.get("status")
    if isinstance(st, dict):
        return str(st.get("stage", "UNKNOWN")).upper()
    return str(st or "UNKNOWN").upper()


def parse_step_metrics(log_text: str) -> list[dict]:
    rows = []
    seen = set()
    for line in log_text.splitlines():
        s = line.strip()
        if s.startswith("{'loss':") and s.endswith("}"):
            try:
                d = ast.literal_eval(s)
            except Exception:  # noqa: BLE001
                continue
            ep = d.get("epoch")
            if ep not in seen:
                seen.add(ep)
                rows.append(d)
    return rows


def fetch_train_metrics(job_id: str) -> list[dict]:
    try:
        p = subprocess.run(
            ["hf", "jobs", "logs", job_id],
            capture_output=True, text=True, env=env_with_token(), timeout=120,
        )
        return parse_step_metrics(p.stdout) if p.returncode == 0 else []
    except Exception:  # noqa: BLE001
        return []


def merge_metrics(existing: list[dict], incoming: list[dict]) -> list[dict]:
    by_ep: dict[float, dict] = {}
    for m in (existing or []) + (incoming or []):
        try:
            key = round(float(m.get("epoch", 0.0)), 4)
        except Exception:  # noqa: BLE001
            continue
        by_ep[key] = m
    return [by_ep[k] for k in sorted(by_ep)]


def launch_detached_uv_job(name: str, flavor: str, timeout: str, script: str, script_args: list[str]) -> str:
    cmd = [
        "hf", "jobs", "uv", "run", "--detach",
        "--name", name, "--flavor", flavor, "--timeout", timeout,
        "--secrets", "HF_TOKEN", script, *script_args,
    ]
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=120)
    if p.returncode != 0:
        raise RuntimeError(f"Failed launching {name}: {p.stderr[-500:]}\n{p.stdout[-500:]}")
    return parse_job_id(p.stdout + "\n" + p.stderr)


def launch_checkpoint_evals(ck_label: str, adapter_spec: str, rl_dataset: str, trace_repo: str,
                            ev3_repo: str, ev2_repo: str, model: str) -> dict[str, str]:
    held_name = f"v14_1_gemma_heldout_{ck_label}_k4.jsonl"
    j_held = launch_detached_uv_job(
        name=f"v14-1-heldout-{ck_label}",
        flavor="h200",
        timeout="1h",
        script="scripts/sample_traces.py",
        script_args=[
            "--dataset", rl_dataset, "--split", "heldout",
            "--model", model, "--adapter", adapter_spec,
            "--k", "4", "--temperature", "1.0",
            "--max-new-tokens", "4096", "--max-model-len", "12288",
            "--out-repo", trace_repo, "--out-name", held_name,
        ],
    )
    j_ev3 = launch_detached_uv_job(
        name=f"v14-1-ev3-{ck_label}",
        flavor="h200",
        timeout="1h",
        script="scripts/eval_model.py",
        script_args=[
            "--dataset", ev3_repo,
            "--model", model, "--adapter", adapter_spec,
            "--vllm", "--batch", "64", "--max-new-tokens", "8192", "--max-model-len", "20480",
            "--revise-rounds", "1",
            "--results-repo", ev3_repo, "--tag", f"ev3_v14_1_{ck_label}_review",
        ],
    )
    j_ev22 = launch_detached_uv_job(
        name=f"v14-1-ev22-{ck_label}",
        flavor="h200",
        timeout="1h",
        script="scripts/eval_model.py",
        script_args=[
            "--dataset", ev2_repo,
            "--model", model, "--adapter", adapter_spec,
            "--vllm", "--batch", "64", "--max-new-tokens", "8192", "--max-model-len", "20480",
            "--revise-rounds", "1",
            "--results-repo", ev3_repo, "--tag", f"ev22_v14_1_{ck_label}_review",
        ],
    )
    return {
        "adapter": adapter_spec,
        "heldout_job": j_held,
        "heldout_remote": held_name,
        "ev3_job": j_ev3,
        "ev22_job": j_ev22,
    }


def download_repo_file(repo_id: str, filename: str, dest: Path, repo_type: str = "dataset") -> Path:
    from huggingface_hub import hf_hub_download

    dest.parent.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(repo_id, filename, repo_type=repo_type, token=load_hf_token())
    shutil.copyfile(src, dest)
    return dest


def run_heldout_score(rl_dataset: str, base_trace: Path, ck_trace: Path) -> str:
    p = subprocess.run(
        [sys.executable, "scripts/score_heldout.py", "--dataset", rl_dataset,
         "--traces", str(base_trace), str(ck_trace)],
        cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=300,
    )
    return (p.stdout + ("\n" + p.stderr if p.returncode != 0 else "")).strip()


def run_dev_grade(dataset_jsonl: Path, baseline_json: Path, baseline_name: str,
                  ck_json: Path, ck_name: str, cache_path: Path, judge: str) -> str:
    """Strictly grades --split dev ONLY (never touches test)."""
    p = subprocess.run(
        [
            sys.executable, "scripts/grade_eval_v2.py",
            "--dataset", str(dataset_jsonl),
            "--outputs", str(baseline_json), str(ck_json),
            "--names", baseline_name, ck_name,
            "--judge", judge,
            "--split", "dev",
            "--paired-baseline", baseline_name,
            "--geometry",
            "--cache", str(cache_path),
        ],
        cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=600,
    )
    return (p.stdout + ("\n" + p.stderr if p.returncode != 0 else "")).strip()


def write_report(state: dict, report_path: Path, mirror_path: Path | None = None) -> None:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines = [
        "# v14.1 Gemma 4 Live Experiment & Dev-Split Sweep Log",
        "",
        f"_Last updated automatically at `{now}` by [`run_v14_1_eval_sweep.py`](file://{ROOT}/scripts/run_v14_1_eval_sweep.py). `test` splits remain 100% untouched._",
        "",
        "## 1. Training Job Status",
        f"- **Active GRPO Job:** `{state.get('train_job_id')}` — Stage: **`{state.get('train_stage', 'UNKNOWN')}`**",
        f"- **Checkpoints Discovered:** `{sorted(state.get('checkpoints', {}).keys())}`",
        "",
    ]
    metrics = state.get("train_metrics", [])
    if metrics:
        lines += [
            "### Logged GRPO Training Curve",
            "| Log # | Epoch | `checks_reward` | `valid_reward` | `kl` | Mean Tokens | Clipped | Zero-Std | `grad_norm` | Step Time (s) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for i, m in enumerate(metrics, 1):
            lines.append(
                f"| {i} | `{m.get('epoch', '')}` | `{m.get('rewards/checks_reward/mean', '')}` | "
                f"`{m.get('rewards/valid_reward/mean', '')}` | `{m.get('kl', '')}` | "
                f"`{m.get('completions/mean_length', '')}` | `{m.get('completions/clipped_ratio', '')}` | "
                f"`{m.get('frac_reward_zero_std', '')}` | `{m.get('grad_norm', '')}` | `{m.get('step_time', '')}` |"
            )
        lines.append("")

    if state.get("ev22_base_dev"):
        lines += [
            "## 2. Plain Gemma + Review Baselines (`dev` Splits Only)",
            "- **`heldout` (`k=4`, `n=101`):** `0.641 ± 0.068` (`360.5` median thinking words)",
            "- **`eval_v3` `dev` (`n=88`, `DeepSeek-V4.1-Flash`):** `pass=0.886`, `pass_geo=0.875`, `det_pass=0.920` (`512` median thinking words)",
            f"- **`eval_v2.2` `dev` (`n=198`, `DeepSeek-V4.1-Flash`):**\n```\n{state['ev22_base_dev']}\n```",
            "",
        ]

    lines.append("## 3. Per-Checkpoint `heldout` & `dev` Evaluations")
    for ck_label, ck in sorted(state.get("checkpoints", {}).items()):
        lines += [
            f"### `{ck_label}` (`{ck.get('adapter')}`)",
            f"- Jobs: heldout=`{ck.get('heldout_job')}` (`{ck.get('heldout_stage', 'PENDING')}`), "
            f"ev3=`{ck.get('ev3_job')}` (`{ck.get('ev3_stage', 'PENDING')}`), "
            f"ev22=`{ck.get('ev22_job')}` (`{ck.get('ev22_stage', 'PENDING')}`)",
        ]
        if ck.get("ev3_summary"):
            lines.append(f"- `eval_v3` length stats: `{json.dumps(ck['ev3_summary'])}`")
        if ck.get("heldout_score"):
            lines.append(f"- **`heldout` (`k=4`):**\n```\n{ck['heldout_score']}\n```")
        if ck.get("ev3_dev_grade"):
            lines.append(f"- **`eval_v3` `dev` (`n=88`):**\n```\n{ck['ev3_dev_grade']}\n```")
        if ck.get("ev22_dev_grade"):
            lines.append(f"- **`eval_v2.2` `dev` (`n=198`):**\n```\n{ck['ev22_dev_grade']}\n```")
        lines.append("")

    text = "\n".join(lines) + "\n"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(text)
    if mirror_path is not None:
        mirror_path.parent.mkdir(parents=True, exist_ok=True)
        mirror_path.write_text(text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-job-id", required=True)
    ap.add_argument("--ckpt-repo", default="mszarski/design-edit-grpo-gemma-v14-1-ckpt")
    ap.add_argument("--final-repo", default="mszarski/design-edit-grpo-gemma-v14-1")
    ap.add_argument("--rl-dataset", default="mszarski/design-edits-v14-rl-gemma")
    ap.add_argument("--trace-repo", default="mszarski/design-edit-traces")
    ap.add_argument("--ev3-repo", default="mszarski/design-edits-eval-v3")
    ap.add_argument("--ev2-repo", default="mszarski/design-edits-eval-v2")
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--judge", default="deepseek-ai/DeepSeek-V4.1-Flash")
    ap.add_argument("--checkpoints", default="10,20,30,40")
    ap.add_argument("--base-adapter", default="",
                    help="optional base adapter prefix '<repo>/<subpath>' stacked before continuation checkpoints")
    ap.add_argument("--ck-offset", type=int, default=0,
                    help="step offset added to checkpoint labels for continuation runs (e.g. 20 => ck10 becomes ck30)")
    ap.add_argument("--poll-seconds", type=int, default=60)
    ap.add_argument("--state-file", default="data/evals/v14_1_sweep_state.json")
    ap.add_argument("--report-file", default="data/evals/v14_1_sweep_report.md")
    ap.add_argument("--mirror-report", default=None)
    ap.add_argument("--hf-log-repo", default="mszarski/design-edit-repo",
                    help="private HF dataset repo where live_experiment_log.md is synced on milestone changes")
    ap.add_argument("--auto-recover", action="store_true",
                    help="if training job errors (e.g. OOM), relaunch remaining steps at batch-size=2 grad-accum=16")
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi(token=load_hf_token())
    state_path = ROOT / args.state_file
    report_path = ROOT / args.report_file
    mirror_path = Path(args.mirror_report) if args.mirror_report else None
    target_cks = [int(x.strip()) for x in args.checkpoints.split(",") if x.strip()]

    if state_path.exists():
        state = json.loads(state_path.read_text())
        state["train_job_id"] = args.train_job_id
    else:
        state = {"train_job_id": args.train_job_id, "checkpoints": {}, "recoveries": 0}
    last_hf_sig = ""

    def save_state() -> None:
        nonlocal last_hf_sig
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2))
        write_report(state, report_path, mirror_path)
        sig = json.dumps({
            "stage": state.get("train_stage"),
            "cks": {k: [bool(v.get("heldout_score")), bool(v.get("ev3_dev_grade")), bool(v.get("ev22_dev_grade"))]
                    for k, v in sorted(state.get("checkpoints", {}).items())},
        })
        if args.hf_log_repo and sig != last_hf_sig:
            try:
                api.upload_file(
                    path_or_fileobj=str(report_path),
                    path_in_repo="live_experiment_log.md",
                    repo_id=args.hf_log_repo,
                    repo_type="dataset",
                    commit_message=f"Update live_experiment_log.md ({state.get('train_stage')})",
                )
                last_hf_sig = sig
            except Exception:  # noqa: BLE001
                pass

    ev22_base_json = ROOT / "data" / "evals" / "ev22_gemma_review.json"
    if not ev22_base_json.exists():
        try:
            download_repo_file(args.ev3_repo, "google__gemma-4-31B-it/ev22_gemma_review/eval_test.json", ev22_base_json)
        except Exception as e:  # noqa: BLE001
            print(f"[sweep] ev22 base download pending: {e}", flush=True)
    if ev22_base_json.exists() and not state.get("ev22_base_dev"):
        p = subprocess.run(
            [
                sys.executable, "scripts/grade_eval_v2.py",
                "--dataset", str(ROOT / "data" / "evals" / "eval_v22.jsonl"),
                "--outputs", str(ev22_base_json), "--names", "ev22_gemma_review",
                "--judge", args.judge, "--split", "dev", "--geometry",
                "--cache", str(ROOT / "data" / "evals" / "eval_v22_dsflash_cache.json"),
            ],
            cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), timeout=600,
        )
        if p.returncode == 0:
            state["ev22_base_dev"] = p.stdout.strip()
            save_state()

    def _offset_metrics(rows: list[dict]) -> list[dict]:
        if not args.ck_offset:
            return rows
        ep_off = args.ck_offset * (4.0 / 436.0)
        out = []
        for r in rows:
            c = dict(r)
            if "epoch" in c:
                try:
                    c["epoch"] = round(float(c["epoch"]) + ep_off, 5)
                except Exception:  # noqa: BLE001
                    pass
            out.append(c)
        return out

    while True:
        # 1. Inspect training job
        t_info = inspect_job(state["train_job_id"])
        t_stage = job_stage(t_info)
        state["train_stage"] = t_stage
        metrics = _offset_metrics(fetch_train_metrics(state["train_job_id"]))
        state["train_metrics"] = merge_metrics(state.get("train_metrics", []), metrics)

        # 2. Check checkpoint repo (read-only while training is running)
        try:
            ckpt_files = set(api.list_repo_files(args.ckpt_repo))
        except Exception:  # noqa: BLE001
            ckpt_files = set()

        ts_cks = sorted(int(m.group(1)) for f in ckpt_files if (m := re.match(r"checkpoint-(\d+)/trainer_state\.json$", f)))
        ts_tag = f"{args.ckpt_repo}:{ts_cks[-1]}" if ts_cks else ""
        if ts_cks and state.get("last_ts_ck") != ts_tag:
            try:
                from huggingface_hub import hf_hub_download

                ts_p = hf_hub_download(args.ckpt_repo, f"checkpoint-{ts_cks[-1]}/trainer_state.json", token=load_hf_token())
                hist = _offset_metrics([
                    {k: round(v, 5) if isinstance(v, float) else v for k, v in h.items()}
                    for h in json.load(open(ts_p)).get("log_history", []) if "loss" in h
                ])
                state["train_metrics"] = merge_metrics(hist, state.get("train_metrics", []))
                state["last_ts_ck"] = ts_tag
            except Exception:  # noqa: BLE001
                pass

        if t_stage == "COMPLETED" and any(f"checkpoint-{ck}/adapter_model.safetensors" not in ckpt_files for ck in target_cks):
            subprocess.run([sys.executable, "scripts/materialize_ckpts.py", args.ckpt_repo],
                           cwd=str(ROOT), env=env_with_token(), check=False)
            try:
                ckpt_files = set(api.list_repo_files(args.ckpt_repo))
            except Exception:  # noqa: BLE001
                pass

        step_commits: dict[int, str] = {}
        try:
            for c in api.list_repo_commits(args.ckpt_repo):
                m = re.match(r"Training in progress, step (\d+)\b", c.title or "")
                if m:
                    step_num = int(m.group(1))
                    step_commits.setdefault(step_num, c.commit_id)
        except Exception:  # noqa: BLE001
            pass

        for ck in target_cks:
            ck_label = f"ck{ck + args.ck_offset}"
            if ck_label in state["checkpoints"]:
                continue
            sub = f"checkpoint-{ck}"
            ready_in_ckpt = (f"{sub}/adapter_model.safetensors" in ckpt_files and f"{sub}/adapter_config.json" in ckpt_files)
            raw_spec = f"{args.ckpt_repo}/{sub}"
            if not ready_in_ckpt and ck in step_commits:
                try:
                    import tempfile
                    from huggingface_hub import hf_hub_download

                    mirror_repo = f"{args.final_repo}-mirror"
                    mirror_sub = f"checkpoint-{ck + args.ck_offset}"
                    api.create_repo(mirror_repo, private=True, exist_ok=True)
                    with tempfile.TemporaryDirectory() as d:
                        for fn in ("adapter_config.json", "adapter_model.safetensors"):
                            hf_hub_download(args.ckpt_repo, fn, revision=step_commits[ck], local_dir=d, token=load_hf_token())
                        api.upload_folder(
                            repo_id=mirror_repo,
                            folder_path=d,
                            path_in_repo=mirror_sub,
                            allow_patterns=["adapter_*"],
                            commit_message=f"Mirror {ck_label} from {args.ckpt_repo}@{step_commits[ck][:10]}",
                        )
                    ready_in_ckpt = True
                    raw_spec = f"{mirror_repo}/{mirror_sub}"
                except Exception as e:  # noqa: BLE001
                    print(f"[sweep] Mirror pending for {ck_label}: {e}", flush=True)
            if not ready_in_ckpt and ck == max(target_cks) and t_stage == "COMPLETED":
                try:
                    final_files = set(api.list_repo_files(args.final_repo))
                    if "adapter/adapter_model.safetensors" in final_files:
                        ready_in_ckpt = True
                        raw_spec = f"{args.final_repo}/adapter"
                except Exception:  # noqa: BLE001
                    pass
            adapter_spec = f"{args.base_adapter},{raw_spec}" if args.base_adapter else raw_spec
            if ready_in_ckpt and ck_label not in state["checkpoints"]:
                print(f"[sweep] Launching eval jobs for {ck_label} ({adapter_spec})...", flush=True)
                state["checkpoints"][ck_label] = launch_checkpoint_evals(
                    ck_label, adapter_spec, args.rl_dataset, args.trace_repo, args.ev3_repo, args.ev2_repo, args.model
                )
                save_state()

        # 3. Auto-recover if training job errored mid-run
        if t_stage == "ERROR" and args.auto_recover and state.get("recoveries", 0) < 2:
            done_cks = [ck for ck in target_cks if f"checkpoint-{ck}/adapter_model.safetensors" in ckpt_files]
            last_ck = max(done_cks) if done_cks else 0
            rem_steps = max(target_cks) - last_ck
            if rem_steps > 0:
                state["recoveries"] = state.get("recoveries", 0) + 1
                rec_out = f"{args.final_repo}-r{state['recoveries']}"
                new_base = f"{args.ckpt_repo}/checkpoint-{last_ck}" if last_ck > 0 else ""
                if args.base_adapter and new_base:
                    new_base = f"{args.base_adapter},{new_base}"
                elif args.base_adapter:
                    new_base = args.base_adapter
                rec_args = [
                    "--dataset", args.rl_dataset, "--split", "train",
                    "--model", args.model, "--output", rec_out,
                    "--vllm-server", "--reward", "checks", "--geometry",
                    "--judge-subjective", "--judge-model", "openai/gpt-oss-120b",
                    "--uncovered-penalty", "0.03", "--mask-truncated", "--beta", "0.01",
                    "--lr", "1e-5", "--lr-scheduler", "cosine", "--max-grad-norm", "0.5", "--weight-decay", "0.01",
                    "--batch-size", "2", "--grad-accum", "16", "--num-generations", "8",
                    "--max-completion-length", "4096", "--max-model-len", "12288",
                    "--logging-steps", "2", "--save-steps", "10", "--max-steps", str(rem_steps),
                    "--n-eval", "0", "--adapter-only", "--report-to", "none",
                ]
                if new_base:
                    rec_args += ["--sft-adapter", new_base]
                new_id = launch_detached_uv_job(
                    name=f"v14-1-grpo-gemma-r{state['recoveries']}",
                    flavor="h200x2", timeout="8h", script="scripts/train_grpo.py", script_args=rec_args,
                )
                print(f"[sweep] Auto-recovered from step {last_ck + args.ck_offset} -> new job {new_id} ({rec_out})", flush=True)
                state["prev_train_job_id"] = state["train_job_id"]
                state["train_job_id"] = new_id
                state["train_stage"] = "RUNNING"
                args.base_adapter = new_base
                args.ck_offset += last_ck
                args.final_repo = rec_out
                args.ckpt_repo = f"{rec_out}-ckpt"
                target_cks = [s for s in (10, 20, 30, 40) if s <= rem_steps]
                save_state()
                time.sleep(args.poll_seconds)
                continue

        # 4. Poll and score per-checkpoint eval jobs
        try:
            ev3_files = set(api.list_repo_files(args.ev3_repo, repo_type="dataset"))
        except Exception:  # noqa: BLE001
            ev3_files = set()

        for ck_label, ck in state["checkpoints"].items():
            sub = ck["adapter"].split(",")[-1].strip().rsplit("/", 1)[1]
            model_slug = args.model.replace("/", "__")

            # Heldout
            if not ck.get("heldout_score"):
                st = job_stage(inspect_job(ck["heldout_job"]))
                ck["heldout_stage"] = st
                if st == "COMPLETED":
                    local_tr = ROOT / "data" / "traces" / ck["heldout_remote"]
                    download_repo_file(args.trace_repo, ck["heldout_remote"], local_tr, repo_type="dataset")
                    ck["heldout_score"] = run_heldout_score(
                        args.rl_dataset, ROOT / "data" / "traces" / "v14_1_gemma_heldout_base_k4.jsonl", local_tr
                    )
                    print(f"[sweep] Scored heldout for {ck_label}:\n{ck['heldout_score']}", flush=True)

            # Eval v3 dev
            if not ck.get("ev3_dev_grade"):
                st = job_stage(inspect_job(ck["ev3_job"]))
                ck["ev3_stage"] = st
                remote_ev3 = f"{model_slug}/{sub}/ev3_v14_1_{ck_label}_review/eval_test.json"
                if st == "COMPLETED" or remote_ev3 in ev3_files:
                    local_ev3 = ROOT / "data" / "evals" / f"ev3_v14_1_{ck_label}_review.json"
                    download_repo_file(args.ev3_repo, remote_ev3, local_ev3, repo_type="dataset")
                    ev3_obj = json.loads(local_ev3.read_text())
                    ck["ev3_summary"] = ev3_obj.get("overall", {}).get("test", {})
                    ck["ev3_dev_grade"] = run_dev_grade(
                        ROOT / "data" / "evals" / "eval_v3.jsonl",
                        ROOT / "data" / "evals" / "gemma_review.json", "gemma_review",
                        local_ev3, f"{ck_label}_review",
                        ROOT / "data" / "evals" / "eval_v3_dsflash_cache.json", args.judge,
                    )
                    print(f"[sweep] Graded eval_v3 dev for {ck_label}", flush=True)

            # Eval v2.2 dev
            if not ck.get("ev22_dev_grade") and ev22_base_json.exists():
                st = job_stage(inspect_job(ck["ev22_job"]))
                ck["ev22_stage"] = st
                remote_ev22 = f"{model_slug}/{sub}/ev22_v14_1_{ck_label}_review/eval_test.json"
                if st == "COMPLETED" or remote_ev22 in ev3_files:
                    local_ev22 = ROOT / "data" / "evals" / f"ev22_v14_1_{ck_label}_review.json"
                    download_repo_file(args.ev3_repo, remote_ev22, local_ev22, repo_type="dataset")
                    ck["ev22_dev_grade"] = run_dev_grade(
                        ROOT / "data" / "evals" / "eval_v22.jsonl",
                        ev22_base_json, "ev22_gemma_review",
                        local_ev22, f"{ck_label}_review",
                        ROOT / "data" / "evals" / "eval_v22_dsflash_cache.json", args.judge,
                    )
                    print(f"[sweep] Graded eval_v2.2 dev for {ck_label}", flush=True)

        save_state()

        # 5. Exit cleanly once training is finished AND every discovered checkpoint has all 3 dev evaluations
        train_done = t_stage in {"COMPLETED", "CANCELED", "ERROR"}
        all_cks_present = len(state["checkpoints"]) >= len(target_cks)
        all_evals_done = bool(state["checkpoints"]) and all(
            c.get("heldout_score") and c.get("ev3_dev_grade") and c.get("ev22_dev_grade")
            for c in state["checkpoints"].values()
        )
        if train_done and all_evals_done and (all_cks_present or t_stage != "COMPLETED"):
            print("[sweep] All training and dev-split evaluations complete!", flush=True)
            break

        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
