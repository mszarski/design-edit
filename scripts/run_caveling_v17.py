#!/usr/bin/env python3
"""End-to-end v17 Caveling-2-Mini orchestrator closing the eval_v3 system_audit & pattern_copy gap.

Executes all 4 levers while keeping eval_v3 & eval_v2.2 test splits 100% uninspected during selection:
  1. Zero-retraining targeted unclosed-thought/syntax retry (--retry-invalid 2) evaluated on eval_v3 & eval_v2.2 dev.
  2. Concise (<350-word) STaR --concise-hint rationalization + on-policy 2-turn rollouts on mszarski/design-edits-v17-pool
     (320 v3_system_audit + 145 v3_pattern_copy + 140 v2_consistency + 810 anchors, 0 judge tags, heldout-disjoint).
  3. 1-epoch concise BF16-attention LoRA SFT + rebalanced (~40% audit+copy) multimodal GRPO with smooth overlong
     length shaping (--soft-max-tokens 2560 --overlong-penalty 0.15) and Turn-2 keep_out tightening
     (--turn2-keep-out-penalty 0.35), running both Direct-from-v16 GRPO and SFT->GRPO tracks concurrently.
  4. Checkpoint gating strictly on k=4 heldout + eval_v3 dev + eval_v2.2 dev (ready for standalone 19.53 GB
     native NVFP4+MXFP8 export via scripts/export_caveling_native.py).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_caveling_gate2_gate3 import (  # noqa: E402
    download_eval_suite,
    env_with_token,
    grade_dev,
    inspect_stage,
    launch_docker_job,
    load_hf_token,
    sync_code_to_dataset,
    wait_jobs,
)


def launch_eval_suite_v17(
    prefix: str,
    model: str,
    adapter: str | None,
    rl_ds: str,
    ev3_repo: str,
    ev2_repo: str,
    retry_invalid: int = 2,
) -> dict[str, str]:
    ad_flag = f"--adapter {adapter}" if adapter else ""
    retry_flags = f"--retry-invalid {retry_invalid} --retry-temperature 0.5 --retry-presence-penalty 0.1" if retry_invalid > 0 else ""
    held_name = f"{prefix}_heldout_k4.jsonl"
    ev3_tag = f"ev3_{prefix}"
    ev22_tag = f"ev22_{prefix}"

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
    j_ev3 = launch_docker_job(
        name=f"{prefix.replace('_', '-')}-ev3",
        flavor="rtx-pro-6000",
        timeout="3h",
        inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {ev3_repo} --model {model} {ad_flag} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry {retry_flags} \\
  --results-repo {ev3_repo} --tag {ev3_tag}
""",
    )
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
  --revise-rounds 1 --review-image --review-geometry {retry_flags} \\
  --results-repo {ev3_repo} --tag {ev22_tag}
""",
    )
    return {
        "heldout_job": j_held, "heldout_name": held_name,
        "ev3_job": j_ev3, "ev3_tag": ev3_tag,
        "ev22_job": j_ev22, "ev22_tag": ev22_tag,
        "adapter": adapter or "",
    }


def _mm_to_text_prompt(mm_prompt: list[dict]) -> list[dict]:
    out = []
    for m in mm_prompt:
        c = m["content"]
        if isinstance(c, list):
            txt = "\n".join(b.get("text") or "" for b in c if isinstance(b, dict) and b.get("type") == "text")
        else:
            txt = str(c)
        out.append({"role": m["role"], "content": txt})
    return out


def build_v17_datasets(
    pool_jsonl: Path,
    hint_traces_path: Path,
    review_traces_path: Path,
    heldout_jsonl: Path,
    sft_repo: str,
    rl_text_repo: str,
    rl_vis_repo: str,
    seed: int = 17,
    skip_sft: bool = False,
) -> dict[str, int]:
    from datasets import Dataset, DatasetDict, Image, Sequence
    from huggingface_hub import create_repo
    from design_edit.checks import grade_checks, strip_redundant_judge_checks
    from design_edit.geometry import Renderer
    from design_edit.revise import review_message
    from design_edit.schema import parse, split_reasoning, strip_fences
    from scripts.build_v14_rl import RL_COLS, _attach_vision_diff, build_rl_splits, normalize_mm_prompt, synthesize_over_edit

    tok = load_hf_token()
    rng = random.Random(seed)
    pool_rows = [json.loads(l) for l in open(pool_jsonl) if l.strip()]

    n_sft = 0
    if not skip_sft:
        sft_hint_path = ROOT / "data/v17_sft_hint.jsonl"
        sft_rev_path = ROOT / "data/v17_sft_review.jsonl"
        subprocess.run(
            [
                sys.executable, "scripts/filter_traces.py",
                "--dataset", str(pool_jsonl), "--traces", str(hint_traces_path),
                "--reject-hint-leak", "--max-tokens", "2048", "--select", "shortest",
                "--out", str(sft_hint_path),
            ],
            cwd=str(ROOT), env=env_with_token(), check=True,
        )
        subprocess.run(
            [
                sys.executable, "scripts/filter_traces.py",
                "--dataset", str(pool_jsonl), "--traces", str(review_traces_path),
                "--review", "--review-geometry", "--max-tokens", "2560", "--select", "shortest",
                "--max-confirm-ratio", "0.25", "--out", str(sft_rev_path),
            ],
            cwd=str(ROOT), env=env_with_token(), check=True,
        )
        hint_sft = [json.loads(l) for l in open(sft_hint_path) if l.strip()]
        rev_sft = [json.loads(l) for l in open(sft_rev_path) if l.strip()]
        target_kinds = {"v3_system_audit", "v3_pattern_copy", "v2_consistency"}

        seen_sft: set[tuple[str, str, str]] = set()
        focus_sft, anchor_sft = [], []
        for r in hint_sft + rev_sft:
            turn_tag = r.get("turn", "first")
            key = (turn_tag, r["before"][:140], r["instruction"])
            if key in seen_sft:
                continue
            seen_sft.add(key)
            row_norm = {
                "prompt": r["prompt"],
                "completion": r["completion"],
                "before": r.get("before", ""),
                "after": r.get("after", ""),
                "kind": r.get("kind", ""),
                "instruction": r.get("instruction", ""),
                "orig_instruction": r.get("orig_instruction", ""),
                "relax": r.get("relax", "[]"),
                "alts": r.get("alts", "[]"),
                "refs": r.get("refs", "[]"),
                "design_system": r.get("design_system", ""),
                "turn": turn_tag,
                "episode": r.get("episode", "hint_or_first"),
            }
            if r.get("kind") in target_kinds:
                focus_sft.append(row_norm)
            else:
                anchor_sft.append(row_norm)

        rng.shuffle(anchor_sft)
        sft_all = focus_sft + anchor_sft[: max(500, int(len(focus_sft) * 1.15))]
        rng.shuffle(sft_all)
        n_sft = len(sft_all)
        create_repo(sft_repo, repo_type="dataset", private=True, exist_ok=True, token=tok)
        Dataset.from_list(sft_all).push_to_hub(sft_repo, split="train", private=True, token=tok)
        sync_code_to_dataset(sft_repo)
        print(f"Pushed v17 SFT: {len(sft_all)} rows (focus={len(focus_sft)}) -> {sft_repo}", flush=True)
        print("  SFT kinds:", Counter(r["kind"] for r in sft_all), flush=True)

    # 2. Build & rebalance text RL rows first (~2s), then render Chromium diff PNGs ONLY for kept Turn-2 rows (~50s)
    unhint_traces = [json.loads(l) for l in open(review_traces_path) if l.strip()]
    hint_by_idx = {json.loads(l)["index"]: json.loads(l) for l in open(hint_traces_path) if l.strip()}

    train_txt_raw, _ = build_rl_splits(
        pool_rows, unhint_traces,
        n_heldout=0, check_geometry=False, review_vision=False,
        confirm_share=0.30, revert_share=0.25, seed=seed,
    )

    already_instr = {r["instruction"] for r in train_txt_raw}
    rescued_txt = []
    for tr in unhint_traces:
        idx = tr["index"]
        ex = dict(pool_rows[idx])
        if ex["kind"] not in ("v3_system_audit", "v3_pattern_copy") or ex["instruction"] in already_instr:
            continue
        if idx not in hint_by_idx:
            continue
        ch_clean = strip_redundant_judge_checks(ex["checks"], ex.get("item_id", ""))
        good_p = None
        for hs in hint_by_idx[idx]["samples"]:
            _, p_cand = split_reasoning(hs["text"], require_closed_think=True)
            p_cand = p_cand.strip()
            if p_cand and grade_checks(ex["before"], p_cand, ch_clean, ex["allowed"], ex.get("design_system"))["pass"]:
                good_p = p_cand
                break
        if not good_p:
            continue
        base_row = {c: ex.get(c, "") for c in RL_COLS}
        base_row["checks"] = ch_clean
        base_row["turn"] = "first"
        base_row["base_solve_rate"] = 0.0
        rescued_txt.append({**base_row, "prompt": ex["prompt"]})

        b_doc = parse(ex["before"])
        over_p = synthesize_over_edit(b_doc, good_p, ex["allowed"], rng)
        if over_p:
            conv = ex["prompt"] + [
                {"role": "assistant", "content": strip_fences(over_p).strip()},
                {"role": "user", "content": review_message(ex["prompt"], over_p, renderer=None)},
            ]
            rescued_txt.append({**base_row, "prompt": conv, "turn": "review_revert"})
        if len(rescued_txt) >= 160:
            break

    foc = [r for r in (train_txt_raw + rescued_txt) if r["kind"] in ("v3_system_audit", "v3_pattern_copy")]
    oth = [r for r in train_txt_raw if r["kind"] not in ("v3_system_audit", "v3_pattern_copy")]
    rng.shuffle(oth)
    cand_txt = foc + oth[: max(420, int(len(foc) * 1.45))]
    rng.shuffle(cand_txt)

    final_txt, final_vis = [], []
    with Renderer() as rend:
        for r in cand_txt:
            b_doc = parse(r["before"])
            if r.get("after"):
                try:
                    if rend.new_issues(b_doc, parse(r["after"])):
                        continue
                except Exception:  # noqa: BLE001
                    continue
            if r["turn"] == "first":
                final_txt.append(r)
                final_vis.append({**r, "prompt": normalize_mm_prompt(r["prompt"]), "images": []})
            else:
                draft_patch = r["prompt"][-2]["content"]
                p0 = r["prompt"][:-2]
                conv_geo = p0 + [
                    {"role": "assistant", "content": draft_patch},
                    {"role": "user", "content": review_message(p0, draft_patch, renderer=rend)},
                ]
                r_geo = {**r, "prompt": conv_geo}
                final_txt.append(r_geo)
                conv_mm, imgs = _attach_vision_diff(conv_geo, r["before"], draft_patch, rend)
                final_vis.append({**r_geo, "prompt": conv_mm, "images": imgs})

    held_raw = [json.loads(l) for l in open(heldout_jsonl) if l.strip()]
    held_txt = [{c: r.get(c, "") for c in RL_COLS} for r in held_raw]
    held_vis = [{**r, "prompt": normalize_mm_prompt(r["prompt"]), "images": []} for r in held_txt]

    create_repo(rl_text_repo, repo_type="dataset", private=True, exist_ok=True, token=tok)
    DatasetDict({"train": Dataset.from_list(final_txt), "heldout": Dataset.from_list(held_txt)}).push_to_hub(
        rl_text_repo, private=True, token=tok
    )
    sync_code_to_dataset(rl_text_repo)

    def _to_mm_ds(split_rows: list[dict]) -> Dataset:
        conv_rows = [{**r, "images": [{"bytes": b, "path": None} for b in r.get("images", [])]} for r in split_rows]
        return Dataset.from_list(conv_rows).cast_column("images", Sequence(Image()))

    create_repo(rl_vis_repo, repo_type="dataset", private=True, exist_ok=True, token=tok)
    DatasetDict({"train": _to_mm_ds(final_vis), "heldout": _to_mm_ds(held_vis)}).push_to_hub(
        rl_vis_repo, private=True, token=tok
    )
    sync_code_to_dataset(rl_vis_repo)
    print(f"Pushed v17 RL Vision: {len(final_vis)} train ({Counter(r['kind'] for r in final_vis)}) / {len(held_vis)} heldout -> {rl_vis_repo}", flush=True)
    return {"n_sft": n_sft, "n_rl_train": len(final_vis), "n_rescued": len(rescued_txt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mszarski/design-edit-caveling-v16")
    ap.add_argument("--pool-repo", default="mszarski/design-edits-v17-pool")
    ap.add_argument("--pool-jsonl", default="data/v17_target_pool.jsonl")
    ap.add_argument("--heldout-jsonl", default="data/v16_caveling_rl/heldout.jsonl")
    ap.add_argument("--sft-ds-repo", default="mszarski/design-edits-v17-sft-caveling")
    ap.add_argument("--rl-ds-repo", default="mszarski/design-edits-v17-rl-caveling")
    ap.add_argument("--rl-vis-ds-repo", default="mszarski/design-edits-v17-rl-caveling-vision")
    ap.add_argument("--sft-out-repo", default="mszarski/design-edit-sft-caveling-v17")
    ap.add_argument("--grpo-direct-repo", default="mszarski/design-edit-grpo-caveling-v17-direct")
    ap.add_argument("--grpo-sft-repo", default="mszarski/design-edit-grpo-caveling-v17-sft")
    ap.add_argument("--ev3-repo", default="mszarski/design-edits-eval-v3")
    ap.add_argument("--ev2-repo", default="mszarski/design-edits-eval-v2")
    ap.add_argument("--state-file", default="data/evals/caveling_v17_state.json")
    args = ap.parse_args()

    from huggingface_hub import HfApi, hf_hub_download, upload_file

    tok = load_hf_token()
    api = HfApi(token=tok)
    state_path = ROOT / args.state_file
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    def save() -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2))

    # Stage 1: Upload shard index lists, sync code, and launch Step 1 retry evals + Hint & Unhinted rollouts
    if not state.get("stage1_launched"):
        pool_rows = [json.loads(l) for l in open(ROOT / args.pool_jsonl) if l.strip()]
        idx_focus = [i for i, r in enumerate(pool_rows) if r["kind"] in ("v3_system_audit", "v3_pattern_copy", "v2_consistency")]
        n_tot = len(pool_rows)
        shards = [
            list(range(0, n_tot // 3)),
            list(range(n_tot // 3, (2 * n_tot) // 3)),
            list(range((2 * n_tot) // 3, n_tot)),
        ]
        upload_file(path_or_fileobj=json.dumps(idx_focus).encode(), path_in_repo="indices_audit_copy.json",
                    repo_id=args.pool_repo, repo_type="dataset", token=tok)
        for si, s_idx in enumerate(shards):
            upload_file(path_or_fileobj=json.dumps(s_idx).encode(), path_in_repo=f"indices_part{si}.json",
                        repo_id=args.pool_repo, repo_type="dataset", token=tok)
        sync_code_to_dataset(args.pool_repo)
        sync_code_to_dataset(args.ev3_repo)

        # Step 1 zero-retraining targeted retry (--retry-invalid 2) on eval_v3 & eval_v2.2
        state["step1_ev3_job"] = launch_docker_job(
            name="v17-step1-v16-retry2-ev3", flavor="rtx-pro-6000", timeout="3h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {args.ev3_repo} --model {args.model} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry \\
  --retry-invalid 2 --retry-temperature 0.5 --retry-presence-penalty 0.1 \\
  --results-repo {args.ev3_repo} --tag ev3_v16_retry2
""",
        )
        state["step1_ev22_job"] = launch_docker_job(
            name="v17-step1-v16-retry2-ev22", flavor="rtx-pro-6000", timeout="3h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.ev3_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/eval_model.py \\
  --dataset {args.ev2_repo} --model {args.model} \\
  --vllm --batch 64 --max-new-tokens 12288 --max-model-len 24576 \\
  --revise-rounds 1 --review-image --review-geometry \\
  --retry-invalid 2 --retry-temperature 0.5 --retry-presence-penalty 0.1 \\
  --results-repo {args.ev3_repo} --tag ev22_v16_retry2
""",
        )
        state["hint_job"] = launch_docker_job(
            name="v17-hint-concise-audit-copy", flavor="rtx-pro-6000", timeout="2h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.pool_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {args.pool_repo} --indices {args.pool_repo}:indices_audit_copy.json \\
  --model {args.model} --hint --concise-hint --k 4 --temperature 0.8 \\
  --max-new-tokens 2560 --max-model-len 18432 \\
  --out-repo mszarski/design-edit-traces --out-name v17_caveling_hint_audit_copy.jsonl
""",
        )
        state["unhint_jobs"] = {}
        for si in range(3):
            state["unhint_jobs"][f"part{si}"] = launch_docker_job(
                name=f"v17-unhint-part{si}", flavor="rtx-pro-6000", timeout="3h",
                inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.pool_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {args.pool_repo} --indices {args.pool_repo}:indices_part{si}.json \\
  --model {args.model} --review --review-geometry --k 4 --temperature 1.0 \\
  --max-new-tokens 5120 --max-model-len 20480 \\
  --out-repo mszarski/design-edit-traces --out-name v17_caveling_review_part{si}.jsonl
""",
            )
        state["stage1_launched"] = True
        save()
        print("Launched Stage 1 jobs (Step 1 retry evals + Hint STaR + 3 Unhinted rollout shards)!", flush=True)

    # Wait for rollouts while grading Step 1 retry2 dev results as soon as they finish!
    def _grade_step1_if_ready() -> None:
        if not state.get("step1_ev3_graded") and inspect_stage(state["step1_ev3_job"]) == "COMPLETED":
            dst = ROOT / "data/evals/ev3_v16_retry2.json"
            shutil.copyfile(
                hf_hub_download(args.ev3_repo, f"{args.model.replace('/', '__')}/ev3_v16_retry2/eval_test.json", repo_type="dataset", token=tok),
                dst,
            )
            g = grade_dev(args.ev3_repo, dst, "v16_retry2", ROOT / "data/evals/ev3_ck10_r2.json", "v16_ck10_greedy")
            state["step1_ev3_dev"] = g
            state["step1_ev3_graded"] = True
            save()
            print("=== Step 1 Zero-Retraining Retry2 on eval_v3 DEV ===\n" + g["text"], flush=True)
        if not state.get("step1_ev22_graded") and inspect_stage(state["step1_ev22_job"]) == "COMPLETED":
            dst = ROOT / "data/evals/ev22_v16_retry2.json"
            shutil.copyfile(
                hf_hub_download(args.ev3_repo, f"{args.model.replace('/', '__')}/ev22_v16_retry2/eval_test.json", repo_type="dataset", token=tok),
                dst,
            )
            g = grade_dev(str(ROOT / "data/evals/eval_v22.jsonl"), dst, "v16_retry2",
                          ROOT / "data/evals/ev22_v16_standalone_r2.json", "v16_ck10_greedy")
            state["step1_ev22_dev"] = g
            state["step1_ev22_graded"] = True
            save()
            print("=== Step 1 Zero-Retraining Retry2 on eval_v2.2 DEV ===\n" + g["text"], flush=True)

    hint_local = ROOT / "data/traces/v17_caveling_hint_audit_copy.jsonl"
    rev_local = ROOT / "data/traces/v17_caveling_review_all.jsonl"
    if not state.get("traces_downloaded"):
        rollout_map = {"hint": state["hint_job"], **state["unhint_jobs"]}
        while True:
            _grade_step1_if_ready()
            sts = {k: inspect_stage(jid) for k, jid in rollout_map.items()}
            print("Rollout stages:", sts, flush=True)
            if all(v in ("COMPLETED", "ERROR", "CANCELED") for v in sts.values()):
                if any(v != "COMPLETED" for v in sts.values()):
                    raise RuntimeError(f"Rollout job failed: {sts}")
                break
            time.sleep(25)
        shutil.copyfile(hf_hub_download("mszarski/design-edit-traces", "v17_caveling_hint_audit_copy.jsonl", repo_type="dataset", token=tok), hint_local)
        merged_rows = []
        for si in range(3):
            src = hf_hub_download("mszarski/design-edit-traces", f"v17_caveling_review_part{si}.jsonl", repo_type="dataset", token=tok)
            merged_rows.extend(json.loads(l) for l in open(src) if l.strip())
        merged_rows.sort(key=lambda r: r["index"])
        rev_local.write_text("".join(json.dumps(r) + "\n" for r in merged_rows))
        state["traces_downloaded"] = True
        save()
        print(f"Downloaded hint traces + {len(merged_rows)} review rollout prompts!", flush=True)

    def _ensure_sft_launched() -> None:
        if not state.get("sft_job") or inspect_stage(state["sft_job"]) in ("ERROR", "CANCELED"):
            state["sft_job"] = launch_docker_job(
                name="caveling-v17-sft", flavor="rtx-pro-6000", timeout="3h",
                inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20"
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.sft_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_sft.py \\
  --dataset {args.sft_ds_repo} --model {args.model} --output {args.sft_out_repo} \\
  --epochs 1.0 --lr 5e-5 --lora-r 32 --batch-size 1 --grad-accum 16 \\
  --max-length 8192 --val-frac 0.05 --adapter-only --report-to none
""",
            )
            save()
            print("Launched v17 SFT:", state["sft_job"], flush=True)

    if state.get("sft_ds_pushed"):
        _ensure_sft_launched()

    # Stage 2: Build v17 SFT + Multimodal RL datasets
    if not state.get("datasets_built"):
        counts = build_v17_datasets(
            pool_jsonl=ROOT / args.pool_jsonl,
            hint_traces_path=hint_local,
            review_traces_path=rev_local,
            heldout_jsonl=ROOT / args.heldout_jsonl,
            sft_repo=args.sft_ds_repo,
            rl_text_repo=args.rl_ds_repo,
            rl_vis_repo=args.rl_vis_ds_repo,
            skip_sft=bool(state.get("sft_ds_pushed")),
        )
        state["sft_ds_pushed"] = True
        state["dataset_counts"] = counts
        state["datasets_built"] = True
        save()

    # Stage 3: Launch Concurrent Direct-from-v16 GRPO + (v17 SFT -> v17 SFT+GRPO)
    _ensure_sft_launched()

    if not state.get("grpo_direct_job") or inspect_stage(state["grpo_direct_job"]) in ("ERROR", "CANCELED"):
        state["grpo_direct_job"] = launch_docker_job(
            name="caveling-v17-grpo-direct", flavor="rtx-pro-6000x2", timeout="8h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.rl_vis_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_grpo.py \\
  --dataset {args.rl_vis_ds_repo} --model {args.model} --output {args.grpo_direct_repo} \\
  --vllm-server --vision --max-image-width 1440 --reward checks --geometry \\
  --uncovered-penalty 0.10 --keep-out-penalty 0.25 --turn2-keep-out-penalty 0.35 \\
  --soft-max-tokens 2560 --overlong-penalty 0.15 \\
  --lr 1.2e-5 --beta 0.0 --lora-r 32 \\
  --num-generations 8 --batch-size 1 --grad-accum 32 \\
  --max-completion-length 4096 --max-model-len 14336 \\
  --max-steps 15 --save-steps 5 --logging-steps 1 \\
  --adapter-only --report-to none
""",
        )
        save()
        print("Launched v17 Direct Multimodal GRPO:", state["grpo_direct_job"], flush=True)

    state.setdefault("eval_suites", {})
    state.setdefault("grades", {})

    def _grade_suite(ck_key: str, suite: dict) -> bool:
        if ck_key in state["grades"]:
            return True
        st_map = {k: inspect_stage(suite[f"{k}_job"]) for k in ("heldout", "ev3", "ev22")}
        if any(v not in ("COMPLETED", "ERROR", "CANCELED") for v in st_map.values()):
            return False
        if any(v != "COMPLETED" for v in st_map.values()):
            state["grades"][ck_key] = {"error": st_map}
            save()
            print(f"Eval failed for {ck_key}: {st_map}", flush=True)
            return True
        p_h, p_3, p_2 = download_eval_suite(suite, args.model, args.ev3_repo)
        h_txt = subprocess.run(
            [
                sys.executable, "scripts/score_heldout.py", "--dataset", args.rl_ds_repo,
                "--traces",
                str(ROOT / "data/traces/v16_caveling_base_heldout_k4.jsonl"),
                str(ROOT / "data/traces/v16_caveling_fast_ck10_heldout_k4.jsonl"),
                str(p_h),
            ],
            cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), check=True,
        ).stdout.strip()
        ev3_ref = ROOT / ("data/evals/ev3_v16_retry2.json" if (ROOT / "data/evals/ev3_v16_retry2.json").exists() else "data/evals/ev3_ck10_r2.json")
        ev22_ref = ROOT / ("data/evals/ev22_v16_retry2.json" if (ROOT / "data/evals/ev22_v16_retry2.json").exists() else "data/evals/ev22_v16_standalone_r2.json")
        g3 = grade_dev(args.ev3_repo, p_3, ck_key, ev3_ref, "v16_baseline")
        g2 = grade_dev(str(ROOT / "data/evals/eval_v22.jsonl"), p_2, ck_key, ev22_ref, "v16_baseline")
        state["grades"][ck_key] = {"heldout": h_txt, "ev3_dev": g3, "ev22_dev": g2}
        save()
        print(f"=== {ck_key} ===\n{h_txt}\n{g3['text']}\n{g2['text']}", flush=True)
        return True

    while True:
        _grade_step1_if_ready()
        st_sft = inspect_stage(state["sft_job"])
        st_dir = inspect_stage(state["grpo_direct_job"])
        st_sgrpo = inspect_stage(state["grpo_sft_job"]) if state.get("grpo_sft_job") else "NONE"
        print(f"Poll v17: sft={st_sft} grpo_direct={st_dir} grpo_sft={st_sgrpo}", flush=True)

        if st_sft == "COMPLETED":
            if "v17_sft" not in state["eval_suites"]:
                state["eval_suites"]["v17_sft"] = launch_eval_suite_v17(
                    prefix="v17_caveling_sft", model=args.model, adapter=f"{args.sft_out_repo}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                save()
                print("Launched v17_sft eval suite!", flush=True)
            if not state.get("grpo_sft_job"):
                state["grpo_sft_job"] = launch_docker_job(
                    name="caveling-v17-grpo-sft", flavor="rtx-pro-6000x2", timeout="8h",
                    inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.rl_vis_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_grpo.py \\
  --dataset {args.rl_vis_ds_repo} --model {args.model} --sft-adapter {args.sft_out_repo}/adapter \\
  --output {args.grpo_sft_repo} \\
  --vllm-server --vision --max-image-width 1440 --reward checks --geometry \\
  --uncovered-penalty 0.10 --keep-out-penalty 0.25 --turn2-keep-out-penalty 0.35 \\
  --soft-max-tokens 2560 --overlong-penalty 0.15 \\
  --lr 1.2e-5 --beta 0.0 --lora-r 32 \\
  --num-generations 8 --batch-size 1 --grad-accum 32 \\
  --max-completion-length 4096 --max-model-len 14336 \\
  --max-steps 15 --save-steps 5 --logging-steps 1 \\
  --adapter-only --report-to none
""",
                )
                save()
                print("Launched v17 SFT->GRPO Multimodal:", state["grpo_sft_job"], flush=True)

        def _snapshot_missing_ckpts(ckpt_repo: str, files_set: set[str]) -> set[str]:
            from huggingface_hub import CommitOperationCopy

            need = [n for n in (5, 10) if f"checkpoint-{n}/adapter_model.safetensors" not in files_set]
            if not need:
                return files_set
            try:
                commits = list(api.list_repo_commits(ckpt_repo))
            except Exception:  # noqa: BLE001
                return files_set
            for n in need:
                hit = next((c for c in commits if c.title.strip() == f"Training in progress, step {n}"), None)
                if hit is not None:
                    ops = [
                        CommitOperationCopy(
                            src_path_in_repo="adapter_config.json",
                            path_in_repo=f"checkpoint-{n}/adapter_config.json",
                            src_revision=hit.commit_id,
                        ),
                        CommitOperationCopy(
                            src_path_in_repo="adapter_model.safetensors",
                            path_in_repo=f"checkpoint-{n}/adapter_model.safetensors",
                            src_revision=hit.commit_id,
                        ),
                    ]
                    api.create_commit(repo_id=ckpt_repo, operations=ops, commit_message=f"Snapshot step {n} adapter into checkpoint-{n}/")
                    files_set.add(f"checkpoint-{n}/adapter_model.safetensors")
                    print(f"Snapshotted step {n} commit {hit.commit_id[:8]} -> {ckpt_repo}/checkpoint-{n}/", flush=True)
            return files_set

        # Poll Direct GRPO checkpoints (5, 10, 15)
        try:
            dfiles = _snapshot_missing_ckpts(f"{args.grpo_direct_repo}-ckpt", set(api.list_repo_files(f"{args.grpo_direct_repo}-ckpt")))
        except Exception:  # noqa: BLE001
            dfiles = set()
        for step_n in (5, 10):
            ck = f"v17_direct_ck{step_n}"
            if f"checkpoint-{step_n}/adapter_model.safetensors" in dfiles and ck not in state["eval_suites"]:
                state["eval_suites"][ck] = launch_eval_suite_v17(
                    prefix=ck, model=args.model, adapter=f"{args.grpo_direct_repo}-ckpt/checkpoint-{step_n}",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                save()
                print(f"Launched {ck} evals!", flush=True)
        if st_dir == "COMPLETED" and "v17_direct_ck15" not in state["eval_suites"]:
            state["eval_suites"]["v17_direct_ck15"] = launch_eval_suite_v17(
                prefix="v17_direct_ck15", model=args.model, adapter=f"{args.grpo_direct_repo}/adapter",
                rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
            )
            save()
            print("Launched v17_direct_ck15 evals!", flush=True)

        # Poll SFT->GRPO checkpoints (5, 10, 15)
        if state.get("grpo_sft_job"):
            try:
                sfiles = _snapshot_missing_ckpts(f"{args.grpo_sft_repo}-ckpt", set(api.list_repo_files(f"{args.grpo_sft_repo}-ckpt")))
            except Exception:  # noqa: BLE001
                sfiles = set()
            for step_n in (5, 10):
                ck = f"v17_sft_ck{step_n}"
                if f"checkpoint-{step_n}/adapter_model.safetensors" in sfiles and ck not in state["eval_suites"]:
                    state["eval_suites"][ck] = launch_eval_suite_v17(
                        prefix=ck, model=args.model,
                        adapter=f"{args.sft_out_repo}/adapter,{args.grpo_sft_repo}-ckpt/checkpoint-{step_n}",
                        rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                    )
                    save()
                    print(f"Launched {ck} evals!", flush=True)
            if st_sgrpo == "COMPLETED" and "v17_sft_ck15" not in state["eval_suites"]:
                state["eval_suites"]["v17_sft_ck15"] = launch_eval_suite_v17(
                    prefix="v17_sft_ck15", model=args.model,
                    adapter=f"{args.sft_out_repo}/adapter,{args.grpo_sft_repo}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                save()
                print("Launched v17_sft_ck15 evals!", flush=True)

        all_evals_done = bool(state["eval_suites"]) and all(_grade_suite(k, v) for k, v in state["eval_suites"].items())
        sft_done = st_sft in ("COMPLETED", "ERROR", "CANCELED")
        dir_done = st_dir in ("COMPLETED", "ERROR", "CANCELED")
        sgrpo_done = bool(state.get("grpo_sft_job")) and st_sgrpo in ("COMPLETED", "ERROR", "CANCELED")
        step1_done = bool(state.get("step1_ev3_graded") and state.get("step1_ev22_graded"))
        if step1_done and sft_done and dir_done and sgrpo_done and all_evals_done:
            print("All v17 training & dev evaluations completed!", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
