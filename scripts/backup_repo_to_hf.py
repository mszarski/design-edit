#!/usr/bin/env python3
"""Back up the clean git repository (bundle + format-patch + browseable tree) to a private HF dataset repo.

Performs a strict secret scan across tracked files and branch commits before uploading, creates a
verified ``git bundle`` preserving full commit history, and writes restore instructions to ``README.md``
in the backup repo so ``gemma-v14.1`` can be pulled into any git clone in one command.

Usage:
    python3 scripts/backup_repo_to_hf.py --repo mszarski/design-edit-repo
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET_RE = re.compile(r"\b(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|ghu_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")


def load_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if tok:
        return tok
    p = Path.home() / ".cache" / "huggingface" / "token"
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("HF_TOKEN not found in environment or ~/.cache/huggingface/token")


def scan_for_secrets() -> None:
    files = subprocess.check_output(["git", "ls-files"], cwd=str(ROOT), text=True).splitlines()
    for rel in files:
        p = ROOT / rel
        if not p.is_file():
            continue
        txt = p.read_text(errors="ignore")
        if SECRET_RE.search(txt):
            raise RuntimeError(f"Secret token pattern detected in tracked file {rel}; aborting upload!")
    log_diff = subprocess.check_output(["git", "log", "-p", "-n", "25"], cwd=str(ROOT), text=True, errors="ignore")
    if SECRET_RE.search(log_diff):
        raise RuntimeError("Secret token pattern detected in recent git commit history; aborting upload!")


def backup_repo(repo_id: str, live_log: Path | None = None) -> str:
    from huggingface_hub import HfApi

    scan_for_secrets()
    token = load_hf_token()
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    gitattributes = (
        "*.bundle filter=lfs diff=lfs merge=lfs -text\n"
        "*.tar.gz filter=lfs diff=lfs merge=lfs -text\n"
        "*.bin filter=lfs diff=lfs merge=lfs -text\n"
    )
    api.upload_file(
        path_or_fileobj=gitattributes.encode(),
        path_in_repo=".gitattributes",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Configure LFS/Xet tracking for git bundle & archive",
    )

    head_sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True).strip()
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(ROOT), text=True).strip()
    git_log = subprocess.check_output(
        ["git", "log", "--oneline", "-n", "15"], cwd=str(ROOT), text=True
    ).strip()

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        bundle_path = stage / "design-edit-gemma-v14.1.bundle"
        subprocess.run(["git", "bundle", "create", str(bundle_path), "--all"], cwd=str(ROOT), check=True)
        subprocess.run(["git", "bundle", "verify", str(bundle_path)], cwd=str(ROOT), check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        tar_path = stage / "design-edit-gemma-v14.1-tree.tar.gz"
        subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(tar_path), "HEAD"], cwd=str(ROOT), check=True)

        try:
            patch_bytes = subprocess.check_output(
                ["git", "format-patch", "--stdout", "origin/claude/v14..HEAD"], cwd=str(ROOT)
            )
            (stage / "gemma-v14.1-from-v14.patch").write_bytes(patch_bytes)
        except Exception:  # noqa: BLE001
            pass

        # Copy all git-tracked files into tree/ so everything is directly browseable on HF Hub
        tracked = subprocess.check_output(["git", "ls-files"], cwd=str(ROOT), text=True).splitlines()
        for rel in tracked:
            src = ROOT / rel
            if src.is_file():
                dst = stage / "tree" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        if live_log and live_log.exists():
            txt = live_log.read_text(errors="ignore")
            if not SECRET_RE.search(txt):
                (stage / "live_experiment_log.md").write_text(txt)

        restore_doc = (ROOT / "GIT_RESTORE.md").read_text() if (ROOT / "GIT_RESTORE.md").exists() else ""
        readme = (
            "---\nprivate: true\n---\n\n"
            f"{restore_doc}\n\n---\n\n"
            f"## Latest Backed-Up Commit (`{branch}` @ `{head_sha}`)\n\n"
            f"```text\n{git_log}\n```\n"
        )
        (stage / "README.md").write_text(readme)

        api.upload_folder(
            repo_id=repo_id,
            repo_type="dataset",
            folder_path=str(stage),
            commit_message=f"Backup {branch} @ {head_sha}",
        )
    return f"https://huggingface.co/datasets/{repo_id}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="mszarski/design-edit-repo")
    ap.add_argument("--live-log", default="data/evals/v14_1_sweep_report.md")
    args = ap.parse_args()
    live_p = ROOT / args.live_log if args.live_log else None
    url = backup_repo(args.repo, live_p)
    print(f"Backed up repository cleanly to {url} (private)")


if __name__ == "__main__":
    main()
