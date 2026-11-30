# Restoring & Pulling `gemma-v14.1` from Hugging Face into GitHub

All commits, branches, code fixes, tests, and documentation from the `gemma-v14.1` workspace are backed up to the private Hugging Face dataset repository:

- **HF Backup Repo (private):** `https://huggingface.co/datasets/mszarski/design-edit-repo`
  - `design-edit-gemma-v14.1.bundle` — full Git bundle (`git bundle create --all`) preserving every commit SHA, author, timestamp, and branch (`gemma-v14.1`, `claude/v14`, `main`).
  - `gemma-v14.1-from-v14.patch` — `git format-patch` series from `origin/claude/v14..gemma-v14.1`.
  - `design-edit-gemma-v14.1-tree.tar.gz` — clean `git archive` snapshot of `gemma-v14.1`.
  - `tree/` — browseable mirror of all tracked repository files (`git ls-files`).
  - `live_experiment_log.md` — latest live GRPO + `heldout` / `dev` evaluation sweep report.

---

## Option A: Pull `gemma-v14.1` into an Existing Local Clone of `mszarski/design-edit` (Recommended)

Run these commands on your machine inside your `design-edit` git clone (requires `hf` CLI logged in as `mszarski`, or download `design-edit-gemma-v14.1.bundle` from the HF web UI):

```bash
cd /path/to/design-edit

# 1. Download the git bundle from your private Hugging Face backup repo
hf download mszarski/design-edit-repo design-edit-gemma-v14.1.bundle \
    --repo-type dataset --local-dir /tmp/design-edit-hf

# 2. Verify bundle integrity and fetch the gemma-v14.1 branch into your local git repo
git bundle verify /tmp/design-edit-hf/design-edit-gemma-v14.1.bundle
git fetch /tmp/design-edit-hf/design-edit-gemma-v14.1.bundle gemma-v14.1:gemma-v14.1

# 3. Switch to gemma-v14.1 and push the branch to GitHub
git checkout gemma-v14.1
git push -u origin gemma-v14.1
```

### Merging `gemma-v14.1` into `main` Once Ready
```bash
git checkout main
git pull origin main
git merge --no-ff gemma-v14.1 -m "Merge gemma-v14.1: Gemma 4 31B two-turn review GRPO + Unsloth QLoRA + pipeline docs"
git push origin main
```

---

## Option B: Clone Fresh Directly from the Bundle (No Prior Checkout Needed)

```bash
hf download mszarski/design-edit-repo design-edit-gemma-v14.1.bundle \
    --repo-type dataset --local-dir /tmp/design-edit-hf

git clone -b gemma-v14.1 /tmp/design-edit-hf/design-edit-gemma-v14.1.bundle design-edit
cd design-edit
git remote set-url origin https://github.com/mszarski/design-edit.git
git push -u origin gemma-v14.1
```

---

## Option C: Refreshing the Backup from Any Environment

Whenever new commits or final evaluation tables are added on `gemma-v14.1`, re-run:

```bash
python3 scripts/backup_repo_to_hf.py --repo mszarski/design-edit-repo
```
