# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trl[vllm]==1.17.1",
#     "torchvision",
#     "playwright",
#     "kernels",
#     "flash-linear-attention",
#     "peft>=0.17",
#     "accelerate>=1.0",
#     "bitsandbytes>=0.45.5",
#     "datasets>=3.0",
#     "huggingface_hub>=0.34",
#     "trackio",
# ]
# ///
"""Stage 2: GRPO on Gemma 4 (or compatible models), rewarded by applying each sampled patch.

Follows Google's gemma-trainer verifiable-rewards recipe:
  * Keeps ``design_system`` in the dataset columns so ``lint()`` respects each item's own type/spacing/radius scales.
  * Splits completions into ``(thinking, patch)`` using ``completion_ids`` (Gemma 4 ``<channel|>`` token ID 101, or
    ``</think>``), preserving blank lines inside multi-part patches and rejecting unclosed thoughts cleanly.
  * Scopes PEFT ``LoraConfig`` to decoder projections while excluding frozen vision/audio encoders (and MoE routers on
    ``26B-A4B``, while targeting fused 3D routed expert parameters).
  * Supports single-GPU 4-bit QLoRA via ``--unsloth`` (``FastVisionModel``) or ``--qlora`` (``BitsAndBytesConfig``).
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

# vLLM's flashinfer sampler JIT-compiles with nvcc, which the default Jobs image lacks.
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def bootstrap(dataset_repo: str) -> None:
    """Make ``design_edit`` and sibling ``scripts`` importable locally or from the dataset repo's ``code/`` dir."""
    local = Path(__file__).resolve().parents[1]
    if (local / "design_edit").is_dir():
        for p in (local, local / "scripts"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        return
    try:
        import design_edit as _de  # noqa: F401
        root = Path(_de.__file__).resolve().parents[1]
        if str(root / "scripts") not in sys.path and (root / "scripts").is_dir():
            sys.path.insert(0, str(root / "scripts"))
        return
    except ImportError:
        pass
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(dataset_repo, repo_type="dataset", allow_patterns=["code/**"])) / "code"
    for p in (path, path / "scripts"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def ensure_unsloth() -> None:
    """Import ``unsloth`` before ``trl``/``transformers``/``peft`` into the active ``uv``/venv interpreter."""
    if importlib.util.find_spec("unsloth") is None:
        uv = os.popen("command -v uv").read().strip()
        cmd = ([uv, "pip", "install", "--python", sys.executable, "unsloth"]
               if uv else [sys.executable, "-m", "pip", "install", "unsloth"])
        subprocess.run(cmd, check=True)
    import unsloth  # noqa: F401


def copy_processor_files(base: str, output: str) -> None:
    """Multimodal bases need their processor configs next to the weights for vLLM to load them."""
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    api = HfApi()
    for f in ("preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json", "vocab.json",
              "merges.txt"):
        try:
            api.upload_file(path_or_fileobj=hf_hub_download(base, f), path_in_repo=f, repo_id=output)
        except EntryNotFoundError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="google/gemma-4-31B-it", help="Base or SFT checkpoint (default: Gemma 4 31B IT)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--split", default="train", help="training split (e.g. train: prompts with reward variance)")
    ap.add_argument("--n-prompts", type=int, default=100_000)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--vllm-mem", type=float, default=0.35, help="GPU fraction for colocated vLLM")
    ap.add_argument("--no-push", action="store_true", help="smoke test: no checkpoints or Hub uploads")
    ap.add_argument("--report-to", default="trackio")
    ap.add_argument("--max-completion-length", type=int, default=4096, help="completion token cap (4096 for thinking)")
    ap.add_argument("--max-model-len", type=int, default=12288, help="vLLM context (prompt + review + completion)")
    ap.add_argument("--reward", choices=["reference", "rubric", "visual", "checks"], default="checks",
                    help="checks: deterministic keep-in/keep-out + ds-aware lint; reference: match labeled edit")
    ap.add_argument("--judge-model", default="google/gemma-4-31B-it",
                    help="fallback LLM judge if --reward rubric or --judge-subjective is explicitly requested")
    ap.add_argument("--judge-subjective", action="store_true",
                    help="legacy flag: call --judge-model on {'judge': ...} tags (not needed: checks are deterministic)")
    ap.add_argument("--beta", type=float, default=0.01,
                    help="KL coefficient. 0.01-0.02 keeps the policy (incl. its thinking length) near the start model")
    ap.add_argument("--geometry", action="store_true",
                    help="checks reward: render before/after in Chromium (design_edit.geometry) and treat new clipping, "
                         "overlap, text overflow or off-page content as failing; -0.05 per new issue (max 4)")
    ap.add_argument("--uncovered-penalty", type=float, default=0.10,
                    help="checks reward: cost per property change on an existing node that no check mentions "
                         "(checks.uncovered_changes), capped at 4 changes; default 0.10")
    ap.add_argument("--keep-out-penalty", type=float, default=0.25,
                    help="checks reward: penalty subtracted whenever keep_out < 1.0 (disallowed node touched)")
    ap.add_argument("--turn2-keep-out-penalty", type=float, default=0.0,
                    help="checks reward: override --keep-out-penalty on Turn-2 review rows (0.0 = use --keep-out-penalty)")
    ap.add_argument("--soft-max-tokens", type=int, default=0,
                    help="linearly penalize completions longer than N tokens up to --max-completion-length (0 = off)")
    ap.add_argument("--overlong-penalty", type=float, default=0.15,
                    help="max reward penalty applied at --max-completion-length when --soft-max-tokens > 0")
    ap.add_argument("--vision", action="store_true",
                    help="enable Gemma 4 Vision multimodal GRPO via AutoProcessor (frozen vision_tower + max_soft_tokens)")
    ap.add_argument("--max-soft-tokens", type=int, default=560, choices=[70, 140, 280, 560, 1120],
                    help="Gemma 4 Vision image token budget per image (default 560)")
    ap.add_argument("--mask-truncated", action="store_true",
                    help="drop completions cut off at --max-completion-length from the loss, so long careful "
                         "reasoning isn't punished as a wrong answer")
    ap.add_argument("--visual-judge", default="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8")
    ap.add_argument("--reward-version", type=int, default=2,
                    help="goal reward: 1 = judge + penalties; 2 = + full change list for the judge and teacher refs")
    ap.add_argument("--free-changes", type=int, default=3, help="property changes allowed before the edit-size penalty")
    ap.add_argument("--save-steps", type=int, default=0, help="push LoRA checkpoints every N steps (0 = off)")
    ap.add_argument("--vllm-server", action="store_true",
                    help="2-GPU mode: vLLM server on GPU 1, training on GPU 0 (for full bf16 models too big to colocate)")
    ap.add_argument("--unsloth", action="store_true",
                    help="single-GPU Unsloth FastVisionModel loader (4-bit QLoRA by default unless --no-qlora)")
    ap.add_argument("--qlora", action="store_true",
                    help="4-bit NF4 QLoRA (via Unsloth when --unsloth is set, else Hugging Face BitsAndBytesConfig)")
    ap.add_argument("--no-qlora", action="store_true", help="with --unsloth: load in 16-bit LoRA instead of 4-bit QLoRA")
    ap.add_argument("--no-think", action="store_true", help="enable_thinking=False in the chat template")
    ap.add_argument("--sft-adapter", default=None,
                    help="start from --model with this LoRA adapter merged in, as <repo>/<subfolder>")
    ap.add_argument("--adapter-only", action="store_true",
                    help="push only the RL LoRA adapter (to <output>/adapter), not a merged checkpoint")
    ap.add_argument("--template-kwargs", default=None, help="JSON chat-template kwargs")
    ap.add_argument("--batch-prompts", type=int, default=0, help="unused; kept for CLI compatibility")
    ap.add_argument("--kinds", default="", help="comma-separated edit kinds to train on (default all)")
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lr-scheduler", default="cosine", help="LR schedule (gemma-trainer default: cosine)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=0.5, help="gradient clipping norm (gemma-trainer RL: 0.1-0.5)")
    ap.add_argument("--optim", default=None, help="optimizer (defaults to adamw_bnb_8bit when bitsandbytes is installed)")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=16,
                    help="gradient accumulation steps (batch_size=8, grad_accum=16, num_generations=8 => 16 prompts/step)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--logging-steps", type=int, default=5)
    ap.add_argument("--max-image-width", type=int, default=0,
                    help="downscale input PIL images wider than N px (0 = keep full resolution)")
    ap.add_argument("--vllm", action="store_true", help="use vLLM (colocate) for fast rollouts")
    ap.add_argument("--seed", type=int, default=1, help="dataset shuffle seed")
    ap.add_argument("--skip-prompts", type=int, default=0, help="skip first N shuffled prompts for continuation runs")
    ap.add_argument("--n-eval", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=4)
    args = ap.parse_args()

    if args.unsloth:
        ensure_unsloth()
    bootstrap(args.dataset)
    base_model = args.model
    if args.sft_adapter:
        # Merge in a separate CPU-only process: loading a model here would initialize CUDA with both GPUs visible,
        # before the GPU split below (vLLM server on GPU 1, trainer on GPU 0) can take effect.
        code = ("import sys; from design_edit.lora import merge_adapter; "
                "merge_adapter(sys.argv[1], sys.argv[2], '/tmp/sft_merged')")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        subprocess.run([sys.executable, "-c", code, args.model, args.sft_adapter], env=env, check=True)
        args.model = "/tmp/sft_merged"
        if args.vision:
            for fn in ("processor_config.json", "preprocessor_config.json"):
                p_cfg = Path(args.model) / fn
                if p_cfg.is_file():
                    cfg_obj = json.loads(p_cfg.read_text())
                    changed_cfg = False
                    if "max_soft_tokens" in cfg_obj:
                        cfg_obj["max_soft_tokens"] = args.max_soft_tokens
                        changed_cfg = True
                    if "image_seq_length" in cfg_obj:
                        cfg_obj["image_seq_length"] = args.max_soft_tokens
                        changed_cfg = True
                    ip = cfg_obj.get("image_processor")
                    if isinstance(ip, dict) and "max_soft_tokens" in ip:
                        ip["max_soft_tokens"] = args.max_soft_tokens
                        if "image_seq_length" in ip:
                            ip["image_seq_length"] = args.max_soft_tokens
                        changed_cfg = True
                    if changed_cfg:
                        p_cfg.write_text(json.dumps(cfg_obj, indent=2))

    import time
    import urllib.request

    from design_edit.lora import is_inkling

    if args.reward == "visual" or args.geometry:
        subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
    server = None
    if args.vllm_server:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", VLLM_USE_FLASHINFER_SAMPLER="0")
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        if is_inkling(base_model):
            vllm_spec = importlib.util.find_spec("vllm")
            if vllm_spec and vllm_spec.submodule_search_locations:
                ink_py = Path(vllm_spec.submodule_search_locations[0]) / "models/inkling2/nvidia/model.py"
                if ink_py.is_file():
                    src_txt = ink_py.read_text()
                    old_tail = (
                        "        if self.visual is not None:\n"
                        '            loaded |= {f"visual.{n}" for n in self.visual.load_weights(visual_weights)}\n'
                        "        if missing := params.keys() - loaded:\n"
                        '            raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")\n'
                        "        return loaded"
                    )
                    new_tail = (
                        "        if self.visual is not None and visual_weights:\n"
                        '            loaded |= {f"visual.{n}" for n in self.visual.load_weights(visual_weights)}\n'
                        '        if not getattr(self, "_initial_load_done", False):\n'
                        "            if missing := params.keys() - loaded:\n"
                        '                raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")\n'
                        "            self._initial_load_done = True\n"
                        "        return loaded"
                    )
                    if old_tail in src_txt:
                        ink_py.write_text(src_txt.replace(old_tail, new_tail, 1))
                        print(f"Patched {ink_py} for partial 168-tensor BF16 RL weight sync", flush=True)
                life_py = Path(vllm_spec.submodule_search_locations[0]) / "model_executor/model_loader/reload/lifecycle.py"
                if life_py.is_file():
                    life_txt = life_py.read_text()
                    old_life = (
                        "def start_reload(model: torch.nn.Module) -> None:\n"
                        '    """Begin a weight update in the configured mode."""\n'
                        "    global _weight_update_active\n"
                        "    if reloads_directly(model):\n"
                        "        begin_direct_reload(model)\n"
                        "    else:\n"
                        "        initialize_layerwise_reload(model)\n"
                        "    _weight_update_active = True\n"
                        "\n"
                        "\n"
                        "def finish_reload(\n"
                        "    model: torch.nn.Module, model_config: ModelConfig, device: torch.device\n"
                        ") -> None:\n"
                        '    """Complete the weight update `start_reload` began."""\n'
                        "    global _weight_update_active\n"
                        "    _weight_update_active = False\n"
                        "    if reloads_directly(model):\n"
                        "        finish_direct_reload(model, model_config, device)\n"
                        "    else:\n"
                        "        finalize_layerwise_reload(model, model_config)"
                    )
                    new_life = (
                        "def start_reload(model: torch.nn.Module) -> None:\n"
                        '    """Begin a partial BF16 attention weight update without touching NVFP4/MXFP8 experts."""\n'
                        "    global _weight_update_active\n"
                        "    _weight_update_active = True\n"
                        "\n"
                        "\n"
                        "def finish_reload(\n"
                        "    model: torch.nn.Module, model_config: ModelConfig, device: torch.device\n"
                        ") -> None:\n"
                        '    """Complete the partial BF16 attention weight update."""\n'
                        "    global _weight_update_active\n"
                        "    _weight_update_active = False\n"
                        '    if device.type != "cpu":\n'
                        "        torch.accelerator.synchronize()"
                    )
                    if old_life in life_txt:
                        life_py.write_text(life_txt.replace(old_life, new_life, 1))
                        print(f"Patched {life_py} to preserve NVFP4/MXFP8 expert layouts during BF16 RL sync", flush=True)
        serve_cmd = ["trl", "vllm-serve", "--model", args.model, "--tensor-parallel-size", "1",
                     "--max-model-len", str(args.max_model_len), "--gpu-memory-utilization", "0.9"]
        if args.vision:
            serve_cmd += ["--limit-mm-per-prompt", '{"image": 2}']
            if not Path(args.model).is_dir() and not is_inkling(base_model):
                serve_cmd += ["--mm-processor-kwargs", json.dumps({"max_soft_tokens": args.max_soft_tokens})]
        server = subprocess.Popen(serve_cmd, env=env)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # trainer sees only GPU 0 (set before torch initializes CUDA)
        for _ in range(180):
            try:
                urllib.request.urlopen("http://localhost:8000/health/", timeout=5)
                break
            except OSError:
                if server.poll() is not None:
                    raise RuntimeError("vLLM server exited during startup")
                time.sleep(10)
        else:
            raise RuntimeError("vLLM server did not become healthy in 30 min")

    from datasets import load_dataset
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    from design_edit.checks import grade_checks, strip_redundant_judge_checks
    from design_edit.evaluate import evaluate, format_report
    from design_edit.leak import dsl_violations
    from design_edit.lora import build_bnb_config, build_peft_config, load_unsloth_model, stop_token_ids
    from design_edit.rewards import new_lint_issues, score
    from design_edit.schema import PatchError, apply_patch, diff, format_patch, parse, split_reasoning

    if Path(args.dataset).is_dir():  # local jsonl dir from build_dataset.py
        ds = load_dataset("json", data_files={s: str(Path(args.dataset) / f"{s}.jsonl") for s in ("train", "test")})
    else:
        ds = load_dataset(args.dataset)
    train = ds[args.split]
    if args.kinds:
        keep = set(args.kinds.split(","))
        train = train.filter(lambda r: r["kind"] in keep)
    train = train.shuffle(seed=args.seed)
    start_idx = min(max(0, args.skip_prompts), len(train))
    end_idx = min(start_idx + args.n_prompts, len(train))
    train = train.select(range(start_idx, end_idx))
    keep_cols = [c for c in ("prompt", "images", "image", "before", "after", "relax", "kind", "instruction",
                             "refs", "checks", "allowed", "design_system", "criteria", "item_id", "turn")
                 if c in train.column_names]
    train = train.select_columns(keep_cols)
    use_vision = args.vision or ("images" in train.column_names) or ("image" in train.column_names)
    if use_vision:
        from PIL import Image
        from trl.trainer.utils import remove_none_values

        max_w = args.max_image_width

        def _cap_img(im):
            if max_w > 0 and isinstance(im, Image.Image) and im.width > max_w:
                new_h = max(1, round(im.height * (max_w / im.width)))
                return im.resize((max_w, new_h), Image.Resampling.LANCZOS)
            return im

        def _mm_transform(batch):
            batch = remove_none_values(batch)
            if max_w > 0:
                if "images" in batch and isinstance(batch["images"], list):
                    batch["images"] = [
                        [_cap_img(x) for x in row] if isinstance(row, list) else _cap_img(row)
                        for row in batch["images"]
                    ]
                if "image" in batch and isinstance(batch["image"], list):
                    batch["image"] = [_cap_img(x) for x in batch["image"]]
            return batch

        train = train.with_transform(_mm_transform)

    unsloth_proc = None
    peft_cfg = None
    model_init_kwargs: dict = {"dtype": torch.bfloat16}
    if args.unsloth:
        model_obj, unsloth_proc, tok = load_unsloth_model(
            args.model,
            max_seq_length=args.max_model_len,
            lora_r=args.lora_r,
            load_in_4bit=not args.no_qlora,
        )
        model_init_kwargs = None
    elif args.qlora:
        from peft import prepare_model_for_kbit_training

        tok = AutoTokenizer.from_pretrained(args.model)
        bnb_cfg = build_bnb_config(base_model)
        model_obj = prepare_model_for_kbit_training(
            AutoModelForMultimodalLM.from_pretrained(args.model, dtype=torch.bfloat16, quantization_config=bnb_cfg)
        )
        peft_cfg = build_peft_config(base_model, r=args.lora_r, dropout=0.0)
        model_init_kwargs = None
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model_obj = args.model
        peft_cfg = build_peft_config(base_model, r=args.lora_r, dropout=0.0)

    proc_for_trainer = tok
    if use_vision:
        proc_for_trainer = unsloth_proc if unsloth_proc is not None else AutoProcessor.from_pretrained(args.model)
        img_proc = getattr(proc_for_trainer, "image_processor", None)
        if img_proc is not None and hasattr(img_proc, "max_soft_tokens"):
            img_proc.max_soft_tokens = args.max_soft_tokens
            if hasattr(img_proc, "image_seq_length"):
                img_proc.image_seq_length = args.max_soft_tokens
        if hasattr(proc_for_trainer, "image_seq_length"):
            proc_for_trainer.image_seq_length = args.max_soft_tokens

        class _CompatVisionProcessor(type(proc_for_trainer)):
            """Fixes two upstream TRL + Gemma4Processor mixed-batch edge cases:
            1. Converts ``[None, [PIL.Image]]`` -> ``[[], [PIL.Image]]`` in ``__call__``.
            2. Unpads ``apply_chat_template(..., tokenize=True, return_dict=True)`` when ``padding`` wasn't requested."""

            def __call__(self, *c_args, **c_kwargs):
                imgs = c_kwargs.get("images")
                if isinstance(imgs, list) and any(x is None for x in imgs):
                    c_kwargs = {**c_kwargs, "images": [[] if x is None else x for x in imgs]}
                return super().__call__(*c_args, **c_kwargs)

            def apply_chat_template(self, *c_args, **c_kwargs):
                was_padded = bool(c_kwargs.get("padding", False))
                out = super().apply_chat_template(*c_args, **c_kwargs)
                if (c_kwargs.get("tokenize") and c_kwargs.get("return_dict")
                        and not was_padded and "attention_mask" in out):
                    masks = out["attention_mask"]
                    if isinstance(masks, torch.Tensor):
                        masks = masks.tolist()
                    if isinstance(masks, list) and masks and isinstance(masks[0], list):
                        for k in ("input_ids", "mm_token_type_ids", "token_type_ids"):
                            if k in out:
                                vals = out[k].tolist() if isinstance(out[k], torch.Tensor) else out[k]
                                out[k] = [[v for v, m in zip(seq, mseq, strict=True) if m]
                                          for seq, mseq in zip(vals, masks, strict=True)]
                        out["attention_mask"] = [[1] * sum(mseq) for mseq in masks]
                return out

        proc_for_trainer.__class__ = _CompatVisionProcessor
        tok = getattr(proc_for_trainer, "tokenizer", tok)

    thinking_on = not args.no_think

    def extract_patch(c, tok_ids=None) -> str:
        raw = c[0]["content"] if isinstance(c, list) else str(c)
        _, ans = split_reasoning(raw, token_ids=tok_ids, tokenizer=tok, require_closed_think=thinking_on)
        return ans

    def _ids_iter(completions, completion_ids):
        return completion_ids if completion_ids is not None else [None] * len(completions)

    subj_cache: dict[str, bool] = {}
    subj_lock = threading.Lock() if "threading" in dir() else __import__("threading").Lock()

    def _subjective_ok(b: str, patch: str, ds_txt: str | None, instruction: str, criteria_json: str | None) -> bool:
        if not criteria_json:
            return True
        from build_eval_v2 import grade as judge_criteria

        bd = parse(b)
        ad = apply_patch(bd, patch)
        key = f"{instruction}\0{b}\0{format_patch(diff(bd, ad))}"
        with subj_lock:
            if key in subj_cache:
                return subj_cache[key]
        verdicts = judge_criteria(ds_txt or "", bd, instruction, json.loads(criteria_json), ad,
                                  model=args.judge_model)
        res = bool(verdicts) and all(verdicts)
        with subj_lock:
            subj_cache[key] = res
        return res

    def checks_reward(completions, before, after, relax, completion_ids=None, **kw):
        """0.7 * pass + 0.3 * no-op-renormalized keep-in/keep-out/lint score minus uncovered/keep-out/geometry
        penalties; 100% deterministic (redundant judge markers stripped via strip_redundant_judge_checks)."""
        from concurrent.futures import ThreadPoolExecutor as _Pool

        checks = kw.get("checks") or [""] * len(before)
        allowed = kw.get("allowed") or [""] * len(before)
        dss = kw.get("design_system") or [None] * len(before)
        instrs = kw.get("instruction") or [""] * len(before)
        crits = kw.get("criteria") or [None] * len(before)
        item_ids = kw.get("item_id") or [""] * len(before)
        turns = kw.get("turn") or ["first"] * len(before)
        staged: list = []
        subj_todo: list[tuple[int, str, str, str | None, str, str | None]] = []
        for idx, (c, tids, b, a, r, ch, al, ds_txt, ins, crit, it_id, trn) in enumerate(zip(
            completions, _ids_iter(completions, completion_ids), before, after, relax,
            checks, allowed, dss, instrs, crits, item_ids, turns
        )):
            len_pen = 0.0
            if args.soft_max_tokens > 0 and tids is not None and len(tids) > args.soft_max_tokens:
                span = max(1, args.max_completion_length - args.soft_max_tokens)
                len_pen = args.overlong_penalty * min(1.0, (len(tids) - args.soft_max_tokens) / span)
            t = extract_patch(c, tids)
            if not t.strip():
                staged.append(-0.5 - len_pen)
                continue
            if ch:
                ch_clean = strip_redundant_judge_checks(ch, it_id or "")
                g = grade_checks(b, t, ch_clean, al, ds_txt or None)
                if not g["valid"]:
                    staged.append(-0.5 - len_pen)
                    continue
                ok, n_new = g["pass"], 0
                ko_pen = (
                    args.turn2_keep_out_penalty
                    if (args.turn2_keep_out_penalty > 0.0 and trn and trn != "first")
                    else args.keep_out_penalty
                )
                extra = (ko_pen if g["keep_out"] < 1.0 else 0.0) + len_pen
                if args.uncovered_penalty:
                    try:
                        from design_edit.checks import uncovered_changes

                        bd0 = parse(b)
                        ref_free = set(uncovered_changes(bd0, a, ch_clean)) if (a and a.strip()) else set()
                        n_unc = len(set(uncovered_changes(bd0, apply_patch(bd0, t), ch_clean)) - ref_free)
                        extra += args.uncovered_penalty * min(n_unc, 4)
                    except Exception:  # noqa: BLE001
                        pass
                if args.geometry:
                    try:
                        bd = parse(b)
                        n_new = len(_renderer().new_issues(bd, apply_patch(bd, t)))
                    except Exception as e:  # noqa: BLE001
                        print(f"geometry error: {type(e).__name__}: {e}", flush=True)
                    ok = ok and n_new == 0
                if ok and args.judge_subjective and '"judge"' in ch_clean:
                    subj_todo.append((idx, b, t, ds_txt, ins, crit))
                staged.append((ok, g["score"], n_new, extra))
            else:
                s_ = score(b, a, t, r)
                staged.append((0.5 * s_.f1 + 0.5 * float(s_.exact) - len_pen) if s_.valid else (-0.5 - len_pen))
        if subj_todo:
            def _run_subj(item):
                i, b, t, ds_txt, ins, crit = item
                try:
                    return i, _subjective_ok(b, t, ds_txt, ins, crit)
                except Exception as e:  # noqa: BLE001
                    print(f"subjective judge error: {type(e).__name__}: {e}", flush=True)
                    return i, True

            with _Pool(min(8, len(subj_todo))) as pool:
                for i, subj_ok in pool.map(_run_subj, subj_todo):
                    ok, sc, n_new, extra = staged[i]
                    staged[i] = (ok and subj_ok, sc, n_new, extra)
        return [x if isinstance(x, float) else (0.7 * float(x[0]) + 0.3 * x[1] - 0.05 * min(x[2], 4) - x[3])
                for x in staged]

    def patch_reward(completions, before, after, relax, completion_ids=None, **_):
        return [score(b, a, extract_patch(c, tids), r).reward
                for c, tids, b, a, r in zip(completions, _ids_iter(completions, completion_ids), before, after, relax)]

    def valid_reward(completions, before, completion_ids=None, **_):
        """Observability metric (weight 0.0 in GRPOConfig so 0/k groups never reinforce wrong patches)."""
        vals = []
        for c, tids, b in zip(completions, _ids_iter(completions, completion_ids), before):
            t = extract_patch(c, tids)
            if not t.strip():
                vals.append(0.0)
                continue
            try:
                bd = parse(b)
                ad = apply_patch(bd, t)
                vals.append(1.0 if not dsl_violations(bd, ad) else 0.0)
            except (PatchError, ValueError, KeyError, IndexError):
                vals.append(0.0)
        return vals

    from concurrent.futures import ThreadPoolExecutor
    import threading

    from design_edit.goal_reward import goal_reward
    from design_edit.judge import judge_pass

    judge_stats = {"pass": 0, "fail": 0, "unreachable": 0}

    def _rubric_one(before_text, instruction, ds_txt, completion):
        if not completion.strip():
            return -1.0
        doc = parse(before_text)
        try:
            after_doc = apply_patch(doc, completion)
        except (PatchError, ValueError, KeyError, IndexError):
            return -1.0
        if dsl_violations(doc, after_doc):
            return -1.0
        canon = format_patch(diff(doc, after_doc)) if after_doc["id"] == doc["id"] else ""
        if not canon:
            return 0.0
        new_lint = len(new_lint_issues(doc, after_doc, ds_txt))
        verdict = judge_pass(instruction, before_text, canon, args.judge_model)
        judge_stats["unreachable" if verdict is None else ("pass" if verdict else "fail")] += 1
        return (1.0 if verdict else 0.0) - 0.25 * new_lint

    _tl = threading.local()

    def _renderer():
        if not hasattr(_tl, "r"):
            from design_edit.geometry import Renderer
            _tl.r = Renderer().__enter__()
        return _tl.r

    visual_stats = {"judged": 0, "unreachable": 0}

    def _visual_one(before_text, after_text, relax_text, instruction, ds_txt, completion, refs_text="[]"):
        if not completion.strip():
            return -1.0
        if after_text and after_text != before_text:
            return score(before_text, after_text, completion, relax_text).reward
        refs = json.loads(refs_text) if refs_text else []
        res = goal_reward(before_text, instruction, completion, judge_model=args.visual_judge, renderer=_renderer(),
                          free_changes=args.free_changes, version=args.reward_version, refs=refs, ds_text=ds_txt)
        if res["valid"] and res["verdict"] is None and not res["judge_reachable"]:
            visual_stats["unreachable"] += 1
        elif res["verdict"] is not None:
            visual_stats["judged"] += 1
        return res["reward"]

    visual_pool = ThreadPoolExecutor(8)

    def visual_reward(completions, before, after, relax, instruction, completion_ids=None, **kw):
        refs = kw.get("refs") or ["[]"] * len(before)
        dss = kw.get("design_system") or [None] * len(before)
        patches = [extract_patch(c, tids) for c, tids in zip(completions, _ids_iter(completions, completion_ids))]
        futs = [visual_pool.submit(_visual_one, *x)
                for x in zip(before, after, relax, instruction, dss, patches, refs)]
        out = []
        for f in futs:
            try:
                out.append(f.result(timeout=300))
            except Exception as e:  # noqa: BLE001
                visual_stats["unreachable"] += 1
                print(f"visual reward error: {type(e).__name__}: {e}", flush=True)
                out.append(0.0)
        print(f"visual judge stats: {visual_stats}", flush=True)
        return out

    def rubric_reward(completions, before, instruction, completion_ids=None, **kw):
        dss = kw.get("design_system") or [None] * len(before)
        patches = [extract_patch(c, tids) for c, tids in zip(completions, _ids_iter(completions, completion_ids))]
        with ThreadPoolExecutor(32) as pool:
            out = list(pool.map(lambda x: _rubric_one(*x), zip(before, instruction, dss, patches)))
        if sum(judge_stats.values()) % 256 < len(out):
            print(f"judge stats: {judge_stats}", flush=True)
        return out

    optim_name = args.optim or ("adamw_bnb_8bit" if importlib.util.find_spec("bitsandbytes") else "adamw_torch")
    if is_inkling(base_model):
        from design_edit.lora import patch_inkling_chunked_attention

        patch_inkling_chunked_attention()
        tkw = {"reasoning_effort": "none" if args.no_think else "xhigh"}
    else:
        tkw = {"enable_thinking": thinking_on}
    if args.template_kwargs:
        tkw.update(json.loads(args.template_kwargs))

    grpo_kwargs = dict(
        output_dir="grpo-out",
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler,
        warmup_steps=0.05,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        optim=optim_name,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=1.0,
        beta=args.beta,
        loss_type="dapo",
        mask_truncated_completions=args.mask_truncated,
        reward_weights=[1.0, 0.0],
        max_steps=args.max_steps,
        num_train_epochs=args.epochs,
        bf16=torch.cuda.is_available(),
        gradient_checkpointing=not args.unsloth,
        logging_steps=args.logging_steps,
        log_completions=True,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_steps=args.save_steps if args.save_steps > 0 else 500,
        save_total_limit=None,
        push_to_hub=args.save_steps > 0 and not args.no_push,
        hub_model_id=f"{args.output}-ckpt",
        hub_private_repo=True,
        hub_strategy="all_checkpoints",
        use_vllm=args.vllm_server or (args.vllm and not args.unsloth),
        vllm_mode="server" if args.vllm_server else "colocate",
        chat_template_kwargs=tkw,
        vllm_gpu_memory_utilization=args.vllm_mem,
        vllm_max_model_length=args.max_model_len,
        report_to=args.report_to,
        project="design-edit",
        run_name=f"grpo-{args.output.split('/')[-1]}",
    )
    if model_init_kwargs is not None:
        grpo_kwargs["model_init_kwargs"] = model_init_kwargs
    valid_params = set(inspect.signature(GRPOConfig.__init__).parameters)
    if "VAR_KEYWORD" not in {p.kind.name for p in inspect.signature(GRPOConfig.__init__).parameters.values()}:
        grpo_kwargs = {k: v for k, v in grpo_kwargs.items() if k in valid_params}
    config = GRPOConfig(**grpo_kwargs)
    trainer = GRPOTrainer(
        model=model_obj,
        processing_class=proc_for_trainer,
        reward_funcs=[{"rubric": rubric_reward, "visual": visual_reward, "checks": checks_reward}.get(args.reward, patch_reward),
                      valid_reward],
        train_dataset=train,
        args=config,
        peft_config=peft_cfg,
    )
    if is_inkling(base_model) and getattr(trainer, "vllm_generation", None) is not None:
        from design_edit.lora import _inkling_safetensor_key

        _orig_iter_named = trainer.vllm_generation._iter_named_params

        _INKLING_SYNC_SUFFIXES = (
            ".attn.wq_du.weight", ".attn.wr_du.weight", ".attn.gate_attn.weight",
            ".attn.attn_sink_proj.weight", ".attn.wk_dv.weight", ".attn.wv_dv.weight",
            ".attn.wo_ud.weight",
        )

        def _inkling_iter_named_params():
            for name, weight in _orig_iter_named():
                if name.endswith(".weight"):
                    native_name = _inkling_safetensor_key(name.removesuffix(".weight"))
                    if native_name is not None and native_name.endswith(_INKLING_SYNC_SUFFIXES):
                        yield native_name, weight.to(torch.bfloat16)

        trainer.vllm_generation._iter_named_params = _inkling_iter_named_params
    if use_vision:
        def _drop_empty_pixels(_mod, f_args, f_kwargs):
            pv = f_kwargs.get("pixel_values")
            if isinstance(pv, torch.Tensor) and pv.shape[0] == 0:
                return f_args, {**f_kwargs, "pixel_values": None, "image_position_ids": None, "image_grid_thw": None}
            return None

        for root_m in (trainer.model, getattr(trainer, "ref_model", None)):
            if root_m is None:
                continue
            for sub_m in root_m.modules():
                if sub_m.__class__.__name__ in (
                    "Gemma4ForConditionalGeneration", "Gemma4Model",
                    "Inkling2LoopForConditionalGeneration", "Inkling2LoopModel",
                ):
                    sub_m.register_forward_pre_hook(_drop_empty_pixels, with_kwargs=True)
    trainer.train()
    if args.adapter_only:
        trainer.model.save_pretrained("rl_adapter")
        if os.path.isdir("/data"):
            import shutil
            shutil.copytree("rl_adapter", f"/data/{args.output.replace('/', '__')}/adapter", dirs_exist_ok=True)
        if not args.no_push:
            from huggingface_hub import create_repo, upload_folder
            create_repo(args.output, private=True, exist_ok=True)
            upload_folder(repo_id=args.output, folder_path="rl_adapter", path_in_repo="adapter",
                          ignore_patterns=["README.md"])
            print(f"pushed RL adapter to https://huggingface.co/{args.output}/tree/main/adapter "
                  f"(apply on top of {base_model} + {args.sft_adapter})")
        if server is not None:
            server.terminate()
        os._exit(0)
    if args.unsloth and hasattr(trainer.model, "save_pretrained_merged"):
        trainer.model.save_pretrained_merged("merged_out", unsloth_proc or tok, save_method="merged_16bit")
        if not args.no_push:
            from huggingface_hub import create_repo, upload_folder
            create_repo(args.output, private=True, exist_ok=True)
            upload_folder(repo_id=args.output, folder_path="merged_out")
            copy_processor_files(base_model, args.output)
        if server is not None:
            server.terminate()
        return
    model = trainer.model.merge_and_unload()
    if not args.no_push:
        model.push_to_hub(args.output, private=True)
        trainer.processing_class.push_to_hub(args.output, private=True)
        copy_processor_files(base_model, args.output)

    if args.n_eval <= 0:
        print("skipping in-script eval (--n-eval 0)")
        return

    tok.padding_side = "left"
    eos_ids = stop_token_ids(tok)
    model.eval()
    model.config.use_cache = True
    trainer.optimizer = None
    trainer.model_wrapped = None
    import gc

    gc.collect()
    torch.cuda.empty_cache()

    @torch.no_grad()
    def generate(prompts):
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, **tkw) for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=args.max_completion_length, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=eos_ids or tok.eos_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)

    test = ds["test"].select(range(min(args.n_eval, len(ds["test"]))))
    result = evaluate(test, generate, batch_size=args.eval_batch)
    print(format_report(result))
    with open("eval_grpo.json", "w") as f:
        json.dump(result, f, indent=1)
    from huggingface_hub import upload_file

    if not args.no_push:
        upload_file(path_or_fileobj="eval_grpo.json", path_in_repo="eval_grpo.json", repo_id=args.output,
                    token=os.environ.get("HF_TOKEN"))


if __name__ == "__main__":
    main()
