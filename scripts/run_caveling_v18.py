#!/usr/bin/env python3
"""Reproducible v18 Caveling-2-Mini orchestrator: deep pattern_copy curriculum + single-track SFT->GRPO + WARP.

Starts from mszarski/design-edit-caveling-v17 (19.53 GB native NVFP4+MXFP8) and executes:
  1. Build mszarski/design-edits-v18-pool (scripts/build_v18_pattern_copy.py --seed 18) with Rule-3 text_or_name
     repair and 240 validator-gated deep/positional/off-system-sibling/equal-width-row v3_pattern_copy items.
  2. Sample concise (<350-word) STaR --concise-hint rationalizations + 3-shard k=4 2-turn rollouts from v17.
  3. Build mszarski/design-edits-v18-sft-caveling + mszarski/design-edits-v18-rl-caveling(-vision).
  4. Run 1-epoch concise BF16-attention LoRA SFT -> 10-step --beta 0.0 multimodal GRPO (save_steps=5) + WARP 0.5
     weight-space midpoint, gating strictly on k=4 heldout + eval_v3 dev + eval_v2.2 dev (test 100% untouched).
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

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
)
from scripts.run_caveling_v17 import launch_eval_suite_v17  # noqa: E402


def build_v18_datasets(
    pool_jsonl: Path,
    hint_traces_path: Path,
    review_traces_path: Path,
    heldout_jsonl: Path,
    sft_repo: str,
    rl_text_repo: str,
    rl_vis_repo: str,
    seed: int = 18,
) -> dict[str, int]:
    from datasets import Dataset, DatasetDict, Image, Sequence
    from huggingface_hub import create_repo
    from design_edit.checks import grade_checks, strip_redundant_judge_checks
    from design_edit.geometry import Renderer
    from design_edit.revise import normalize_patch_syntax, review_message
    from design_edit.schema import parse, split_reasoning, strip_fences
    from eval_v3.tool import text_or_name
    from scripts.build_v14_rl import RL_COLS, _attach_vision_diff, build_rl_splits, normalize_mm_prompt, synthesize_over_edit

    tok = load_hf_token()
    rng = random.Random(seed)
    pool_rows = [json.loads(l) for l in open(pool_jsonl) if l.strip()]

    sft_hint_path = ROOT / "data/v18_sft_hint.jsonl"
    sft_rev_path = ROOT / "data/v18_sft_review.jsonl"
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
    focus_kinds = {"v3_pattern_copy", "v3_system_audit", "v3_structure"}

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
        if r.get("kind") in focus_kinds:
            focus_sft.append(row_norm)
        else:
            anchor_sft.append(row_norm)

    rng.shuffle(anchor_sft)
    sft_all = focus_sft + anchor_sft[: max(450, int(len(focus_sft) * 1.1))]
    rng.shuffle(sft_all)
    create_repo(sft_repo, repo_type="dataset", private=True, exist_ok=True, token=tok)
    Dataset.from_list(sft_all).push_to_hub(sft_repo, split="train", private=True, token=tok)
    sync_code_to_dataset(sft_repo)
    print(f"Pushed v18 SFT: {len(sft_all)} rows ({Counter(r['kind'] for r in sft_all)}) -> {sft_repo}", flush=True)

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
        if ex["kind"] not in ("v3_pattern_copy", "v3_system_audit") or ex["instruction"] in already_instr:
            continue
        if idx not in hint_by_idx:
            continue
        ch_clean = strip_redundant_judge_checks(ex["checks"], ex.get("item_id", ""))
        if ex["kind"] == "v3_pattern_copy":
            ch_clean = json.dumps(text_or_name(json.loads(ch_clean)))
        good_p = None
        for hs in hint_by_idx[idx]["samples"]:
            _, p_cand = split_reasoning(hs["text"], require_closed_think=True)
            p_cand = normalize_patch_syntax(p_cand.strip())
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
        if len(rescued_txt) >= 180:
            break

    foc = [r for r in (train_txt_raw + rescued_txt) if r["kind"] in ("v3_pattern_copy", "v3_system_audit")]
    oth = [r for r in train_txt_raw if r["kind"] not in ("v3_pattern_copy", "v3_system_audit")]
    rng.shuffle(oth)
    cand_txt = foc + oth[: max(420, int(len(foc) * 1.35))]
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
    print(f"Pushed v18 RL Vision: {len(final_vis)} train ({Counter(r['kind'] for r in final_vis)}) -> {rl_vis_repo}", flush=True)
    return {"n_sft": len(sft_all), "n_rl_train": len(final_vis), "n_rescued": len(rescued_txt)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mszarski/design-edit-caveling-v17")
    ap.add_argument("--pool-repo", default="mszarski/design-edits-v18-pool")
    ap.add_argument("--pool-jsonl", default="data/v18_target_pool.jsonl")
    ap.add_argument("--heldout-jsonl", default="data/v16_caveling_rl/heldout.jsonl")
    ap.add_argument("--sft-ds-repo", default="mszarski/design-edits-v18-sft-caveling")
    ap.add_argument("--rl-ds-repo", default="mszarski/design-edits-v18-rl-caveling")
    ap.add_argument("--rl-vis-ds-repo", default="mszarski/design-edits-v18-rl-caveling-vision")
    ap.add_argument("--sft-out-repo", default="mszarski/design-edit-sft-caveling-v18")
    ap.add_argument("--grpo-repo", default="mszarski/design-edit-grpo-caveling-v18")
    ap.add_argument("--warp-repo", default="mszarski/design-edit-grpo-caveling-v18-warp")
    ap.add_argument("--ev3-repo", default="mszarski/design-edits-eval-v3")
    ap.add_argument("--ev2-repo", default="mszarski/design-edits-eval-v2")
    ap.add_argument("--state-file", default="data/evals/caveling_v18_state.json")
    args = ap.parse_args()

    from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi, create_repo, hf_hub_download, upload_file

    tok = load_hf_token()
    api = HfApi(token=tok)
    state_path = ROOT / args.state_file
    state = json.loads(state_path.read_text()) if state_path.exists() else {}

    def save() -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps(state, indent=2))

    if not state.get("pool_built"):
        subprocess.run([sys.executable, "scripts/build_v18_pattern_copy.py"], cwd=str(ROOT), env=env_with_token(), check=True)
        state["pool_built"] = True
        save()

    if not state.get("stage1_launched"):
        pool_rows = [json.loads(l) for l in open(ROOT / args.pool_jsonl) if l.strip()]
        idx_focus = [i for i, r in enumerate(pool_rows) if r["kind"] in ("v3_pattern_copy", "v3_system_audit", "v3_structure")]
        n_tot = len(pool_rows)
        shards = [
            list(range(0, n_tot // 3)),
            list(range(n_tot // 3, (2 * n_tot) // 3)),
            list(range((2 * n_tot) // 3, n_tot)),
        ]
        upload_file(path_or_fileobj=json.dumps(idx_focus).encode(), path_in_repo="indices_focus.json",
                    repo_id=args.pool_repo, repo_type="dataset", token=tok)
        for si, s_idx in enumerate(shards):
            upload_file(path_or_fileobj=json.dumps(s_idx).encode(), path_in_repo=f"indices_part{si}.json",
                        repo_id=args.pool_repo, repo_type="dataset", token=tok)
        sync_code_to_dataset(args.pool_repo)
        sync_code_to_dataset(args.ev3_repo)

        # Also evaluate v17 + normalize_patch_syntax on eval_v3 & eval_v2.2 (dev-only check!)
        state["v17_norm_suite"] = launch_eval_suite_v17(
            prefix="v17_norm", model=args.model, adapter=None,
            rl_ds="mszarski/design-edits-v17-rl-caveling", ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
        )
        state["hint_job"] = launch_docker_job(
            name="v18-hint-concise-copy-audit", flavor="rtx-pro-6000", timeout="2h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.pool_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {args.pool_repo} --indices {args.pool_repo}:indices_focus.json \\
  --model {args.model} --hint --concise-hint --k 4 --temperature 0.8 \\
  --max-new-tokens 2560 --max-model-len 18432 \\
  --out-repo mszarski/design-edit-traces --out-name v18_caveling_hint_focus.jsonl
""",
        )
        state["unhint_jobs"] = {}
        for si in range(3):
            state["unhint_jobs"][f"part{si}"] = launch_docker_job(
                name=f"v18-unhint-part{si}", flavor="rtx-pro-6000", timeout="3h",
                inner_bash=f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" "peft>=0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.pool_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/sample_traces.py \\
  --dataset {args.pool_repo} --indices {args.pool_repo}:indices_part{si}.json \\
  --model {args.model} --review --review-geometry --k 4 --temperature 1.0 \\
  --max-new-tokens 5120 --max-model-len 20480 \\
  --out-repo mszarski/design-edit-traces --out-name v18_caveling_review_part{si}.jsonl
""",
            )
        state["stage1_launched"] = True
        save()
        print("Launched v18 Stage 1 (v17_norm baseline + STaR hint + 3 rollout shards)!", flush=True)

    hint_local = ROOT / "data/traces/v18_caveling_hint_focus.jsonl"
    rev_local = ROOT / "data/traces/v18_caveling_review_all.jsonl"
    if not state.get("traces_downloaded"):
        rollout_map = {"hint": state["hint_job"], **state["unhint_jobs"]}
        while True:
            sts = {k: inspect_stage(jid) for k, jid in rollout_map.items()}
            print("v18 rollout stages:", sts, flush=True)
            if all(v in ("COMPLETED", "ERROR", "CANCELED") for v in sts.values()):
                if any(v != "COMPLETED" for v in sts.values()):
                    raise RuntimeError(f"v18 rollout failed: {sts}")
                break
            time.sleep(25)
        shutil.copyfile(hf_hub_download("mszarski/design-edit-traces", "v18_caveling_hint_focus.jsonl", repo_type="dataset", token=tok), hint_local)
        merged_rows = []
        for si in range(3):
            src = hf_hub_download("mszarski/design-edit-traces", f"v18_caveling_review_part{si}.jsonl", repo_type="dataset", token=tok)
            merged_rows.extend(json.loads(l) for l in open(src) if l.strip())
        merged_rows.sort(key=lambda r: r["index"])
        rev_local.write_text("".join(json.dumps(r) + "\n" for r in merged_rows))
        state["traces_downloaded"] = True
        save()
        print(f"Downloaded v18 traces ({len(merged_rows)} rollout prompts)!", flush=True)

    if not state.get("datasets_built"):
        counts = build_v18_datasets(
            pool_jsonl=ROOT / args.pool_jsonl,
            hint_traces_path=hint_local,
            review_traces_path=rev_local,
            heldout_jsonl=ROOT / args.heldout_jsonl,
            sft_repo=args.sft_ds_repo,
            rl_text_repo=args.rl_ds_repo,
            rl_vis_repo=args.rl_vis_ds_repo,
        )
        state["dataset_counts"] = counts
        state["datasets_built"] = True
        save()

    if not state.get("sft_job") or inspect_stage(state["sft_job"]) in ("ERROR", "CANCELED"):
        state["sft_job"] = launch_docker_job(
            name="caveling-v18-sft", flavor="rtx-pro-6000", timeout="3h",
            inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20"
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.sft_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_sft.py \\
  --dataset {args.sft_ds_repo} --model {args.model} --output {args.sft_out_repo} \\
  --epochs 1.0 --lr 4e-5 --lora-r 32 --batch-size 1 --grad-accum 16 \\
  --max-length 8192 --val-frac 0.05 --adapter-only --report-to none
""",
        )
        save()
        print("Launched v18 SFT:", state["sft_job"], flush=True)

    state.setdefault("eval_suites", {})
    if "v17_norm" not in state["eval_suites"] and state.get("v17_norm_suite"):
        state["eval_suites"]["v17_norm"] = state["v17_norm_suite"]
        save()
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
                str(ROOT / "data/traces/v17_sft_ck10_warp05_heldout_k4.jsonl"),
                str(p_h),
            ],
            cwd=str(ROOT), capture_output=True, text=True, env=env_with_token(), check=True,
        ).stdout.strip()
        g3 = grade_dev(args.ev3_repo, p_3, ck_key, ROOT / "data/evals/ev3_v17_sft_ck10_warp05.json", "v17_caveling")
        g2 = grade_dev(str(ROOT / "data/evals/eval_v22.jsonl"), p_2, ck_key,
                       ROOT / "data/evals/ev22_v17_sft_ck10_warp05.json", "v17_caveling")
        state["grades"][ck_key] = {"heldout": h_txt, "ev3_dev": g3, "ev22_dev": g2}
        save()
        print(f"=== {ck_key} ===\n{h_txt}\n{g3['text']}\n{g2['text']}", flush=True)
        return True

    while True:
        st_sft = inspect_stage(state["sft_job"])
        st_grpo = inspect_stage(state["grpo_job"]) if state.get("grpo_job") else "NONE"
        print(f"Poll v18: sft={st_sft} grpo={st_grpo}", flush=True)

        if st_sft == "COMPLETED":
            if "v18_sft" not in state["eval_suites"]:
                state["eval_suites"]["v18_sft"] = launch_eval_suite_v17(
                    prefix="v18_caveling_sft", model=args.model, adapter=f"{args.sft_out_repo}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                save()
                print("Launched v18_sft eval suite!", flush=True)
            if not state.get("grpo_job"):
                state["grpo_job"] = launch_docker_job(
                    name="caveling-v18-grpo", flavor="rtx-pro-6000x2", timeout="6h",
                    inner_bash=f"""set -euo pipefail
uv pip install --system -q -U "trl>=1.17.1" "peft>=0.20" "datasets>=3.0" "accelerate>=1.0" trackio bitsandbytes "kernels>=0.19.1,<0.20" playwright
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.rl_vis_ds_repo}", repo_type="dataset", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 /tmp/repo/code/scripts/train_grpo.py \\
  --dataset {args.rl_vis_ds_repo} --model {args.model} --sft-adapter {args.sft_out_repo}/adapter \\
  --output {args.grpo_repo} \\
  --vllm-server --vision --max-image-width 1440 --reward checks --geometry \\
  --uncovered-penalty 0.10 --keep-out-penalty 0.25 --turn2-keep-out-penalty 0.30 \\
  --soft-max-tokens 2560 --overlong-penalty 0.15 \\
  --lr 1.0e-5 --beta 0.0 --lora-r 32 \\
  --num-generations 8 --batch-size 1 --grad-accum 32 \\
  --max-completion-length 4096 --max-model-len 14336 \\
  --max-steps 10 --save-steps 5 --logging-steps 1 \\
  --adapter-only --report-to none
""",
                )
                save()
                print("Launched v18 SFT->GRPO (10 steps):", state["grpo_job"], flush=True)

        if state.get("grpo_job"):
            ckpt_repo = f"{args.grpo_repo}-ckpt"
            try:
                sfiles = set(api.list_repo_files(ckpt_repo))
            except Exception:  # noqa: BLE001
                sfiles = set()
            if "checkpoint-5/adapter_model.safetensors" not in sfiles:
                try:
                    commits = list(api.list_repo_commits(ckpt_repo))
                    hit5 = next((c for c in commits if c.title.strip() == "Training in progress, step 5"), None)
                    if hit5 is not None:
                        api.create_commit(
                            repo_id=ckpt_repo,
                            operations=[
                                CommitOperationCopy("adapter_config.json", "checkpoint-5/adapter_config.json", src_revision=hit5.commit_id),
                                CommitOperationCopy("adapter_model.safetensors", "checkpoint-5/adapter_model.safetensors", src_revision=hit5.commit_id),
                            ],
                            commit_message="Snapshot step 5 adapter into checkpoint-5/",
                        )
                        sfiles.add("checkpoint-5/adapter_model.safetensors")
                except Exception:  # noqa: BLE001
                    pass
            if "checkpoint-5/adapter_model.safetensors" in sfiles and "v18_ck5" not in state["eval_suites"]:
                state["eval_suites"]["v18_ck5"] = launch_eval_suite_v17(
                    prefix="v18_ck5", model=args.model,
                    adapter=f"{args.sft_out_repo}/adapter,{ckpt_repo}/checkpoint-5",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                save()
                print("Launched v18_ck5 evals!", flush=True)

            if st_grpo == "COMPLETED" and "v18_ck10" not in state["eval_suites"]:
                state["eval_suites"]["v18_ck10"] = launch_eval_suite_v17(
                    prefix="v18_ck10", model=args.model,
                    adapter=f"{args.sft_out_repo}/adapter,{args.grpo_repo}/adapter",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                # Build WARP lambda=0.5 midpoint (W_v17 + 0.5 * (Delta_W_sft + Delta_W_grpo_ck10))
                create_repo(args.warp_repo, repo_type="model", private=True, exist_ok=True, token=tok)
                ops = []
                for tag_name, src_r, src_s in [
                    ("sft_w05", args.sft_out_repo, "adapter"),
                    ("ck10_w05", args.grpo_repo, "adapter"),
                ]:
                    cp = hf_hub_download(src_r, f"{src_s}/adapter_config.json", token=tok)
                    sp = hf_hub_download(src_r, f"{src_s}/adapter_model.safetensors", token=tok)
                    cobj = json.loads(Path(cp).read_text())
                    cobj["lora_alpha"] = round(float(cobj.get("lora_alpha", cobj["r"])) * 0.5, 6)
                    ops.append(CommitOperationAdd(f"{tag_name}/adapter_config.json", json.dumps(cobj, indent=2).encode()))
                    ops.append(CommitOperationAdd(f"{tag_name}/adapter_model.safetensors", sp))
                api.create_commit(repo_id=args.warp_repo, operations=ops, commit_message="Add v18 WARP lambda=0.5 midpoint")
                state["eval_suites"]["v18_ck10_warp05"] = launch_eval_suite_v17(
                    prefix="v18_ck10_warp05", model=args.model,
                    adapter=f"{args.warp_repo}/sft_w05,{args.warp_repo}/ck10_w05",
                    rl_ds=args.rl_ds_repo, ev3_repo=args.ev3_repo, ev2_repo=args.ev2_repo,
                )
                save()
                print("Launched v18_ck10 and v18_ck10_warp05 evals!", flush=True)

        all_evals_done = bool(state["eval_suites"]) and all(_grade_suite(k, v) for k, v in state["eval_suites"].items())
        sft_done = st_sft in ("COMPLETED", "ERROR", "CANCELED")
        grpo_done = bool(state.get("grpo_job")) and st_grpo in ("COMPLETED", "ERROR", "CANCELED")
        if sft_done and grpo_done and all_evals_done:
            print("All v18 training & dev evaluations completed!", flush=True)
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
