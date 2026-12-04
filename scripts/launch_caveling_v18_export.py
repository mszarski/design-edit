#!/usr/bin/env python3
"""One-job reproducible export + verification of the locked v18 checkpoint (#3B + #4A).

Inside a single rtx-pro-6000 HF Job (code pinned to an uploaded revision):
  1. merge the locked v18 LoRA stack into mszarski/design-edit-caveling-v17's native NVFP4+MXFP8 safetensors and
     upload -> mszarski/design-edit-caveling-v18 (scripts/export_caveling_native.py);
  2. `vllm serve` the merged folder with NO --adapter and smoke it on eval_v3 dev items (scripts/smoke_patch_endpoint.py);
  3. splice the 168 BF16 attention tensors into caveman-so/caveling-2-mini-GGUF NVFP4 + Q4_K_M and upload
     -> mszarski/design-edit-caveling-v18-GGUF (scripts/export_caveling_gguf.py);
  4. run llama.cpp release b12950 `llama-server --jinja` on BOTH GGUFs and smoke each.
Smoke JSONs are uploaded to the GGUF repo under verification/.

  HF_TOKEN=... python3 scripts/launch_caveling_v18_export.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LLAMA_TAG = "b12950"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="mszarski/design-edit-caveling-v17")
    ap.add_argument("--adapter", default="mszarski/design-edit-sft-caveling-v18/adapter,mszarski/design-edit-grpo-caveling-v18/adapter")
    ap.add_argument("--output-repo", default="mszarski/design-edit-caveling-v18")
    ap.add_argument("--gguf-repo", default="mszarski/design-edit-caveling-v18-GGUF")
    ap.add_argument("--code-repo", default="mszarski/design-edits-eval-v4-code")
    ap.add_argument("--public", action="store_true")
    ap.add_argument("--skip-native", action="store_true", help="Reuse the already-uploaded --output-repo (skip merge + vLLM)")
    ap.add_argument("--timeout", default="4h")
    ap.add_argument("--state", default="data/evals/caveling_v18_export.json")
    args = ap.parse_args()
    tok = os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()

    from huggingface_hub import HfApi, create_repo, run_job

    api = HfApi(token=tok)
    create_repo(args.code_repo, repo_type="dataset", private=True, exist_ok=True, token=tok)
    for d in ("design_edit", "scripts", "eval_v3"):
        api.upload_folder(repo_id=args.code_repo, repo_type="dataset", folder_path=str(ROOT / d),
                          path_in_repo=f"code/{d}", ignore_patterns=["__pycache__/*", "*.pyc"])
    sha = api.dataset_info(args.code_repo).sha
    pub = "--public" if args.public else ""
    rel = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    vllm_block = """echo "=== 2. standalone vLLM (no --adapter) ==="
(vllm serve /tmp/v18 --served-model-name local --trust-remote-code --max-model-len 24576 --port 8000 > /tmp/verify/vllm.log 2>&1 &)
python3 -u scripts/smoke_patch_endpoint.py --base-url http://127.0.0.1:8000/v1 --label vllm-standalone --n 4 --min-pass 2 --out /tmp/verify/smoke_vllm.json || (tail -n 80 /tmp/verify/vllm.log; exit 1)
pkill -f "vllm serve" || true; sleep 20
"""
    if args.skip_native:
        native_block = (f"python3 -c 'from huggingface_hub import snapshot_download; snapshot_download(\"{args.output_repo}\", "
                        f"local_dir=\"/tmp/v18\")'\n") + vllm_block
    else:
        native_block = f"""echo "=== 1. native merge + upload ==="
python3 -u scripts/export_caveling_native.py --base {args.base} --adapter {args.adapter} \\
  --output-repo {args.output_repo} --out-dir /tmp/v18 {pub}
""" + vllm_block
    cmd = f"""set -euo pipefail
pip install -q "datasets>=3.0" "huggingface_hub>=0.34" playwright >/dev/null
python3 -c 'from huggingface_hub import snapshot_download; snapshot_download("{args.code_repo}", repo_type="dataset", revision="{sha}", allow_patterns=["code/**"], local_dir="/tmp/repo")'
cd /tmp/repo/code
mkdir -p /tmp/verify
{native_block}echo "=== 3. GGUF splice + upload ==="
python3 -u scripts/export_caveling_gguf.py --safetensors-repo /tmp/v18 --prefix design-edit-caveling-v18 --card-repo {args.output_repo} \\
  --out-dir /tmp/gguf --output-repo {args.gguf_repo} {pub}
echo "=== 4. llama.cpp {LLAMA_TAG} smoke ==="
mkdir -p /tmp/llama && cd /tmp/llama
curl -sSL -o l.tgz {rel}/llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz
curl -sSL -o c.tgz {rel}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz || true
tar xzf l.tgz; [ -s c.tgz ] && tar xzf c.tgz || true
SRV=$(find /tmp/llama -name llama-server -type f | head -1); BIN=$(dirname "$SRV")
export LD_LIBRARY_PATH="$BIN:$(dirname $(find /tmp/llama -name 'libcudart*' | head -1) 2>/dev/null || echo $BIN):${{LD_LIBRARY_PATH:-}}"
"$SRV" --version || true
cd /tmp/repo/code
for Q in NVFP4 Q4_K_M; do
  ("$SRV" -m /tmp/gguf/design-edit-caveling-v18-$Q.gguf --jinja -ngl 99 -c 24576 --port 8080 --alias local > /tmp/verify/llama_$Q.log 2>&1 &)
  python3 -u scripts/smoke_patch_endpoint.py --base-url http://127.0.0.1:8080/v1 --label gguf-$Q --n 4 --min-pass 2 --ready-timeout 900 --out /tmp/verify/smoke_gguf_$Q.json || (tail -n 60 /tmp/verify/llama_$Q.log; echo "GGUF $Q smoke FAILED")
  pkill -f llama-server || true; sleep 10
done
python3 -c 'from huggingface_hub import HfApi; HfApi().upload_folder(folder_path="/tmp/verify", repo_id="{args.gguf_repo}", repo_type="model", path_in_repo="verification", allow_patterns=["smoke_*.json"])'
echo "=== EXPORT+VERIFY DONE ==="
"""
    job = run_job(image="vllm/vllm-openai:nightly", command=["bash", "-lc", cmd], flavor="rtx-pro-6000",
                  secrets={"HF_TOKEN": tok}, timeout=args.timeout, labels={"name": "caveling-v18-export-verify"}, token=tok)
    print(f"export job: {job.id} code@{sha[:8]}", flush=True)
    (ROOT / args.state).write_text(json.dumps({"job": job.id, "code_sha": sha, "adapter": args.adapter}, indent=1))


if __name__ == "__main__":
    main()
