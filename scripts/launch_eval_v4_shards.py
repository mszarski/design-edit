#!/usr/bin/env python3
"""Launch the 4 disjoint-seed eval_v4 authoring shards on HF Jobs (reproducible; see PIPELINE.md eval_v4 row).

Uploads the current design_edit/, scripts/, eval_v3/ to ``--code-repo`` (code/**) so every shard runs exactly this
commit, then launches one rtx-pro-6000 job per shard. Writer: open-weight Qwen via seed-pinned vLLM. Reviewer:
openai/gpt-oss-120b + "evidence" prompt (chosen by scripts/calibrate_v4_reviewer.py on eval_v3 dev:
TPR 0.775 / TNR 1.000 vs DeepSeek-V3.2 strict TPR 0.025).

  HF_TOKEN=... python3 scripts/launch_eval_v4_shards.py
Then merge:  python3 scripts/build_eval_v4.py --merge-repos <shard repos> --push mszarski/design-edits-eval-v4
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SHARDS = [
    # name, writer, seed_base, prefix, mode ("vllm" = seed-pinned local GPU writer, "router" = HF router writer on CPU
    # with per-prompt seeds and every raw reply logged to raw_work/writer_log.jsonl)
    ("A", "Qwen/Qwen3-32B", 80_000, "v4a", "vllm"),
    ("B", "Qwen/Qwen3-32B", 80_500, "v4b", "vllm"),
    ("C", "Qwen/Qwen3-30B-A3B-Instruct-2507", 81_000, "v4c", "vllm"),
    ("D", "Qwen/Qwen3-30B-A3B-Instruct-2507", 81_500, "v4d", "vllm"),
    # A-D yielded ~108 approved (MoE ~1/wave). E-F: stronger open-weight writer via the router (no Meta/Gemma family).
    ("E", "deepseek-ai/DeepSeek-V3.2", 82_000, "v4e", "router"),
    ("F", "deepseek-ai/DeepSeek-V3.2", 82_500, "v4f", "router"),
    # E crashed at wave 48 (45 approved kept; scalar `order` in a check, fixed in eval_v3/tool.py); F gave 97.
    ("G", "deepseek-ai/DeepSeek-V3.2", 83_000, "v4g", "router"),
    ("H", "deepseek-ai/DeepSeek-V3.2", 83_500, "v4h", "router"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-repo", default="mszarski/design-edits-eval-v4-code")
    ap.add_argument("--reviewer", default="openai/gpt-oss-120b")
    ap.add_argument("--review-prompt", default="evidence")
    ap.add_argument("--n-screens", type=int, default=168)
    ap.add_argument("--target-approved", type=int, default=150)
    ap.add_argument("--timeout", default="6h")
    ap.add_argument("--shards", default="A,B,C,D")
    ap.add_argument("--state", default="data/evals/eval_v4_shards.json")
    args = ap.parse_args()
    tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()

    from huggingface_hub import HfApi, create_repo, run_job

    api = HfApi(token=tok)
    create_repo(args.code_repo, repo_type="dataset", private=True, exist_ok=True, token=tok)
    for d in ("design_edit", "scripts", "eval_v3"):
        api.upload_folder(repo_id=args.code_repo, repo_type="dataset", folder_path=str(ROOT / d),
                          path_in_repo=f"code/{d}", ignore_patterns=["__pycache__/*", "*.pyc"])
    sha = api.dataset_info(args.code_repo).sha

    st_path = ROOT / args.state
    state: dict[str, str] = json.loads(st_path.read_text()) if st_path.exists() else {}
    want = set(args.shards.split(","))
    for name, writer, seed_base, prefix, mode in SHARDS:
        if name not in want:
            continue
        cmd = f"""set -euo pipefail
uv pip install --system -q "datasets>=3.0" "huggingface_hub>=0.34" playwright
python3 -m playwright install --with-deps chromium
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.code_repo}", repo_type="dataset", revision="{sha}", allow_patterns=["code/**"], local_dir="/tmp/repo")'
python3 -u /tmp/repo/code/scripts/build_eval_v4.py \\
  {"--vllm --no-writer-think" if mode == "vllm" else ""} --writer {writer} --push-each-wave \\
  --reviewer {args.reviewer} --review-prompt {args.review_prompt} \\
  --n-screens {args.n_screens} --items-per-screen 6 --target-approved {args.target_approved} \\
  --seed-base {seed_base} --screen-prefix {prefix} \\
  --work /tmp/eval_v4_work --out /tmp/eval_v4.jsonl --push mszarski/design-edits-eval-v4-shard{name}
"""
        job = run_job(image="vllm/vllm-openai:nightly", command=["bash", "-lc", cmd], flavor="rtx-pro-6000" if mode == "vllm" else "cpu-upgrade",
                      secrets={"HF_TOKEN": tok}, timeout=args.timeout, labels={"name": f"eval-v4-shard{name}-v2", "writer": re.sub(r"[^A-Za-z0-9_-]", "-", writer.split("/")[-1])[:60]},
                      token=tok)
        state[f"shard{name}"] = job.id
        print(f"shard{name}: {job.id} writer={writer} seed_base={seed_base} code@{sha[:8]}", flush=True)
    state[f"code_sha_{''.join(sorted(want))}"] = sha
    (ROOT / args.state).write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
