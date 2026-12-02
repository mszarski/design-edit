# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "trl>=1.0",
#     "transformers>=5.0",
#     "torchvision",
#     "peft>=0.17",
#     "accelerate>=1.0",
#     "bitsandbytes>=0.45.5",
#     "datasets>=3.0",
#     "huggingface_hub>=0.34",
#     "trackio",
#     "kernels",
#     "flash-linear-attention",
# ]
# ///
"""Stage 1: supervised fine-tuning on (design, request) -> patch examples using Gemma 4 (or compatible models).

Follows Google's gemma-trainer SFT recipe:
  * Defaults to ``google/gemma-4-31B-it`` with ``--max-length 8192`` (so two-turn review episodes and large screens
    aren't silently truncated).
  * Supports ``--unsloth`` (single-GPU ``FastVisionModel`` 4-bit QLoRA / 16-bit LoRA) and ``--qlora``
    (Hugging Face ``BitsAndBytesConfig`` NF4).
  * Scopes PEFT ``LoraConfig`` to decoder projections while excluding frozen vision/audio towers (and MoE routers on
    ``26B-A4B``, while targeting fused 3D routed expert parameters).
  * Formats reasoning completions cleanly across both Gemma 4 (``<channel|>``) and ``<think>`` templates, and enables
    optional validation-loss tracking with ``eval_on_start=True``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path


def bootstrap(dataset_repo: str) -> None:
    """Make ``design_edit`` importable: use the local checkout, or fetch it from the dataset repo's code/ dir."""
    try:
        import design_edit  # noqa: F401
        return
    except ImportError:
        pass
    local = Path(__file__).resolve().parents[1]
    if (local / "design_edit").is_dir():
        sys.path.insert(0, str(local))
        return
    from huggingface_hub import snapshot_download

    path = snapshot_download(dataset_repo, repo_type="dataset", allow_patterns=["code/**"])
    sys.path.insert(0, str(Path(path) / "code"))


def ensure_unsloth() -> None:
    """Import ``unsloth`` before ``trl``/``transformers``/``peft`` into the active ``uv``/venv interpreter."""
    if importlib.util.find_spec("unsloth") is None:
        uv = os.popen("command -v uv").read().strip()
        cmd = ([uv, "pip", "install", "--python", sys.executable, "unsloth"]
               if uv else [sys.executable, "-m", "pip", "install", "unsloth"])
        subprocess.run(cmd, check=True)
    import unsloth  # noqa: F401


def format_structured_reasoning(row: dict, template_kwargs: dict) -> dict:
    """Convert embedded ``<|channel>thought...<channel|>`` or ``<think>...</think>`` completions into TRL's structured
    ``reasoning_content`` + ``content`` message dict when thinking is enabled."""
    from design_edit.schema import split_reasoning

    comp = row["completion"]
    msg = comp[0] if isinstance(comp, list) else {"role": "assistant", "content": str(comp)}
    if "reasoning_content" in msg:
        out = {"prompt": row["prompt"], "completion": [msg]}
        if template_kwargs:
            out["chat_template_kwargs"] = template_kwargs
        return out
    text = msg.get("content", "")
    if "<channel|>" in text or "</think>" in text or "<|content_text|>" in text:
        thought, answer = split_reasoning(text)
        new_msg = {"role": "assistant", "reasoning_content": thought, "content": answer}
    else:
        new_msg = {"role": "assistant", "content": text}
    out = {"prompt": row["prompt"], "completion": [new_msg]}
    if template_kwargs:
        out["chat_template_kwargs"] = template_kwargs
    return out


def render_as_inference(tok, prompt: list, completion: list, template_kwargs: dict) -> dict:
    """String prompt/completion whose prompt is the exact generation prompt used at inference.

    Handles Gemma 4 (``<|channel>thought...<channel|>``), Qwen (``<think>...</think>``), and Inkling-2 / Caveling-2
    (``<|message_model|><|content_thinking|>...<|end_message|><|message_model|><|content_text|>...``)."""
    from design_edit.schema import split_reasoning

    msg = completion[0]
    raw = msg.get("content", "")
    gen = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, **template_kwargs)
    if "reasoning_content" in msg:
        thought, answer = msg["reasoning_content"], raw
    elif "<channel|>" in raw or "</think>" in raw or "<|content_text|>" in raw:
        thought, answer = split_reasoning(raw)
    else:
        thought, answer = "", raw

    probe = answer if answer else "__DESIGN_EDIT_PROBE__"
    full = tok.apply_chat_template(prompt + [{"role": "assistant", "content": probe}], tokenize=False, **template_kwargs)
    end = full[full.rindex(probe) + len(probe):] if probe in full else "<turn|>\n"
    if not answer:
        end = end

    if thought:
        if "<channel|>" in raw or "<|turn>" in gen:
            comp_str = (f"{thought}<channel|>{answer}" if gen.endswith("thought\n")
                        else f"<|channel>thought\n{thought}<channel|>{answer}")
        elif "<|content_text|>" in raw or "<|content_model_end_sampling|>" in end:
            prefix = "" if gen.endswith("<|message_model|>") else "<|message_model|>"
            comp_str = f"{prefix}<|content_thinking|>{thought}<|end_message|><|message_model|><|content_text|>{answer}"
        else:
            comp_str = (f"{thought}\n</think>\n{answer}" if gen.rstrip().endswith("<think>")
                        else f"<think>\n{thought}\n</think>\n{answer}")
    else:
        if "<|content_model_end_sampling|>" in end and not gen.endswith("<|content_text|>"):
            prefix = "" if gen.endswith("<|message_model|>") else "<|message_model|>"
            comp_str = f"{prefix}<|content_text|>{answer}"
        else:
            comp_str = answer

    adds_bos = tok.bos_token_id is not None and tok(text="a")["input_ids"][:1] == [tok.bos_token_id]
    if adds_bos and tok.bos_token and gen.startswith(tok.bos_token):
        gen = gen[len(tok.bos_token):]
    return {"prompt": gen, "completion": comp_str + end}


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
    ap.add_argument("--output", required=True, help="Hub model id for the merged model or adapter")
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4, help="gemma-trainer SFT LoRA LR (1e-4 to 2e-4)")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=8192, help="max sequence length (8192 fits 2-turn review episodes)")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.05, help="held-out validation loss fraction (0 disables)")
    ap.add_argument("--optim", default=None, help="optimizer (defaults to adamw_bnb_8bit when bitsandbytes is installed)")
    ap.add_argument("--n-eval", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--base-adapter", default=None,
                    help="LoRA adapter(s) 'repo/sub' (comma-separated, merged in order) to train on top of")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-push", action="store_true", help="local smoke test: skip Hub uploads")
    ap.add_argument("--report-to", default="trackio")
    ap.add_argument("--match-inference-prompt", action="store_true",
                    help="pre-render exact generation prompt strings instead of structured chat messages")
    ap.add_argument("--adapter-only", action="store_true",
                    help="push only the LoRA adapter (to <output>/adapter) and skip merging and the in-script eval")
    ap.add_argument("--unsloth", action="store_true",
                    help="single-GPU Unsloth FastVisionModel loader (4-bit QLoRA by default unless --no-qlora)")
    ap.add_argument("--qlora", action="store_true",
                    help="4-bit NF4 QLoRA (via Unsloth when --unsloth is set, else Hugging Face BitsAndBytesConfig)")
    ap.add_argument("--no-qlora", action="store_true", help="with --unsloth: load in 16-bit LoRA instead of 4-bit QLoRA")
    ap.add_argument("--no-think", action="store_true",
                    help="train/eval with enable_thinking=False")
    ap.add_argument("--template-kwargs", default=None,
                    help='JSON chat-template kwargs, e.g. \'{"enable_thinking": true}\'')
    args = ap.parse_args()

    if args.unsloth:
        ensure_unsloth()
    bootstrap(args.dataset)

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    from design_edit.evaluate import evaluate, format_report
    from design_edit.lora import build_bnb_config, build_peft_config, is_inkling, load_unsloth_model, stop_token_ids

    if Path(args.dataset).is_dir():
        ds = load_dataset("json", data_files={s: str(Path(args.dataset) / f"{s}.jsonl") for s in ("train", "test")
                                              if (Path(args.dataset) / f"{s}.jsonl").exists()})
    elif args.dataset.endswith(".jsonl"):
        ds = load_dataset("json", data_files={"train": args.dataset})
    else:
        ds = load_dataset(args.dataset)
    train = ds["train"].shuffle(seed=args.seed)
    if args.max_train:
        train = train.select(range(min(args.max_train, len(train))))
    train = train.select_columns(["prompt", "completion"])

    if is_inkling(args.model):
        template_kwargs = {"reasoning_effort": "none" if args.no_think else "xhigh"}
    else:
        template_kwargs = {"enable_thinking": not args.no_think}
    if args.template_kwargs:
        template_kwargs.update(json.loads(args.template_kwargs))

    tok0 = AutoTokenizer.from_pretrained(args.model)
    if args.match_inference_prompt:
        train = train.map(lambda r: render_as_inference(tok0, r["prompt"], r["completion"], template_kwargs))
    else:
        # Test whether the tokenizer's template supports structured reasoning_content natively; fall back to
        # render_as_inference if the template strips reasoning_content on assistant turns.
        probe_msg = [{"role": "user", "content": "hi"},
                     {"role": "assistant", "reasoning_content": "UNIQUE_THOUGHT_PROBE", "content": "ok"}]
        try:
            rendered_probe = tok0.apply_chat_template(probe_msg, tokenize=False, **template_kwargs)
        except Exception:  # noqa: BLE001
            rendered_probe = ""
        if "UNIQUE_THOUGHT_PROBE" in rendered_probe or args.no_think:
            train = train.map(lambda r: format_structured_reasoning(r, template_kwargs))
        else:
            train = train.map(lambda r: render_as_inference(tok0, r["prompt"], r["completion"], template_kwargs))

    eval_ds = None
    if args.val_frac > 0 and len(train) >= 40:
        split_ds = train.train_test_split(test_size=args.val_frac, seed=42 + args.seed)
        train, eval_ds = split_ds["train"], split_ds["test"]

    model_path = args.model
    if args.base_adapter:
        from design_edit.lora import merge_adapter

        model_path = merge_adapter(args.model, args.base_adapter, "/tmp/base_merged")

    unsloth_proc = None
    peft_cfg = None
    model_init_kwargs: dict | None = {"dtype": torch.bfloat16}
    if args.unsloth:
        model_obj, unsloth_proc, tok = load_unsloth_model(
            model_path,
            max_seq_length=args.max_length,
            lora_r=args.lora_r,
            load_in_4bit=not args.no_qlora,
        )
        model_init_kwargs = None
    elif args.qlora:
        from peft import prepare_model_for_kbit_training

        tok = AutoTokenizer.from_pretrained(args.model)
        bnb_cfg = build_bnb_config(args.model)
        model_obj = prepare_model_for_kbit_training(
            AutoModelForMultimodalLM.from_pretrained(model_path, dtype=torch.bfloat16, quantization_config=bnb_cfg)
        )
        peft_cfg = build_peft_config(args.model, r=args.lora_r, dropout=0.05)
        model_init_kwargs = None
    else:
        tok = AutoTokenizer.from_pretrained(args.model)
        model_obj = model_path
        peft_cfg = build_peft_config(args.model, r=args.lora_r, dropout=0.05)

    optim_name = args.optim or ("adamw_bnb_8bit" if importlib.util.find_spec("bitsandbytes") else "adamw_torch")

    if is_inkling(args.model):
        from design_edit.lora import patch_inkling_chunked_attention

        patch_inkling_chunked_attention()

    config = SFTConfig(
        seed=42 + args.seed,
        data_seed=42 + args.seed,
        output_dir="sft-out",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        optim=optim_name,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,
        max_length=args.max_length,
        gradient_checkpointing=not args.unsloth,
        logging_steps=10,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=50 if eval_ds is not None else None,
        eval_on_start=eval_ds is not None,
        save_strategy="no",
        report_to=args.report_to,
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        project="design-edit",
        run_name=f"sft-{args.model.split('/')[-1]}",
        **({"model_init_kwargs": model_init_kwargs} if model_init_kwargs is not None else {}),
    )

    trainer = SFTTrainer(
        model=model_obj,
        train_dataset=train,
        eval_dataset=eval_ds,
        args=config,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    trainer.train()

    if args.adapter_only:
        trainer.model.save_pretrained("adapter")
        if os.path.isdir("/data"):
            import shutil
            shutil.copytree("adapter", f"/data/{args.output.replace('/', '__')}/adapter", dirs_exist_ok=True)
        if not args.no_push:
            from huggingface_hub import create_repo, upload_folder
            create_repo(args.output, private=True, exist_ok=True)
            upload_folder(repo_id=args.output, folder_path="adapter", path_in_repo="adapter",
                          ignore_patterns=["README.md"])
            print(f"pushed LoRA adapter to https://huggingface.co/{args.output}/tree/main/adapter")
        return

    if args.unsloth and hasattr(trainer.model, "save_pretrained_merged"):
        trainer.model.save_pretrained_merged("merged_sft", unsloth_proc or tok, save_method="merged_16bit")
        if not args.no_push:
            from huggingface_hub import create_repo, upload_folder
            create_repo(args.output, private=True, exist_ok=True)
            upload_folder(repo_id=args.output, folder_path="merged_sft")
            copy_processor_files(args.model, args.output)
        return

    model = trainer.model.merge_and_unload()
    if not args.no_push:
        model.push_to_hub(args.output, private=True)
        tok.push_to_hub(args.output, private=True)
        copy_processor_files(args.model, args.output)
        print(f"pushed merged model to https://huggingface.co/{args.output}")

    if args.n_eval <= 0 or "test" not in ds:
        print("skipping in-script eval (--n-eval 0)")
        return

    model.eval()
    model.config.use_cache = True
    trainer.optimizer = None
    trainer.model_wrapped = None
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    tok.padding_side = "left"
    eos_ids = stop_token_ids(tok)

    @torch.no_grad()
    def generate(prompts):
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, **template_kwargs)
                 for p in prompts]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**enc, max_new_tokens=1024, do_sample=False, pad_token_id=tok.pad_token_id,
                             eos_token_id=eos_ids or tok.eos_token_id)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)

    test = ds["test"].select(range(min(args.n_eval, len(ds["test"]))))
    result = evaluate(test, generate, batch_size=args.eval_batch)
    print(format_report(result))
    summary = {k: v for k, v in result.items() if k != "rows"}
    with open("eval_sft.json", "w") as f:
        json.dump(result, f, indent=1)
    from huggingface_hub import upload_file

    if not args.no_push:
        upload_file(path_or_fileobj="eval_sft.json", path_in_repo="eval_sft.json", repo_id=args.output,
                    token=os.environ.get("HF_TOKEN"))
    print(json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
