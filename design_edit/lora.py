"""LoRA / QLoRA / Unsloth configuration and adapter merging following Google's gemma-trainer guidelines."""

from __future__ import annotations

import os
import shutil
from typing import Any

DECODER_LINEAR_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
VISION_AUDIO_EXCLUDE = r"(model\.(vision_tower|audio_tower)|visual)\..*"
MOE_EXCLUDE = r"(model\.(vision_tower|audio_tower)\..*|visual\..*|.*router.*)"
MOE_EXPERT_PARAMS = ["experts.gate_up_proj", "experts.down_proj"]


def is_gemma4_moe(model_name: str) -> bool:
    """True for Gemma 4 26B-A4B MoE checkpoints (128 routed 3D expert tensors + learned router)."""
    low = (model_name or "").lower()
    return "26b-a4b" in low or "26b_a4b" in low


def build_peft_config(
    model_name: str,
    r: int = 32,
    alpha: int | None = None,
    dropout: float = 0.0,
) -> Any:
    """Build a PEFT ``LoraConfig`` scoped to language decoder projections.

    Follows ``gemma-trainer``:
    * Excludes frozen multimodal encoders (``model.vision_tower``, ``model.audio_tower``, ``visual``) so PEFT skips
      ``Gemma4ClippableLinear`` vision/audio layers during text fine-tuning.
    * For ``google/gemma-4-26B-A4B-it`` MoE, also targets the fused 3D routed expert parameter tensors
      (``experts.gate_up_proj``, ``experts.down_proj``) and freezes the router (``.*router.*``) to prevent collapse.
    """
    from peft import LoraConfig

    lora_alpha = alpha if alpha is not None else 2 * r
    kwargs: dict[str, Any] = {
        "r": r,
        "lora_alpha": lora_alpha,
        "lora_dropout": dropout,
        "bias": "none",
        "target_modules": list(DECODER_LINEAR_TARGETS),
        "exclude_modules": MOE_EXCLUDE if is_gemma4_moe(model_name) else VISION_AUDIO_EXCLUDE,
        "task_type": "CAUSAL_LM",
    }
    if is_gemma4_moe(model_name):
        kwargs["target_parameters"] = list(MOE_EXPERT_PARAMS)
    return LoraConfig(**kwargs)


def build_bnb_config(model_name: str = "") -> Any:
    """4-bit NF4 double-quantization ``BitsAndBytesConfig`` with ``bfloat16`` compute & storage."""
    if is_gemma4_moe(model_name):
        raise ValueError(
            "Standard bitsandbytes 4-bit quantization skips Gemma 4 26B-A4B's fused 3D expert tensors. "
            "Use --unsloth (FastVisionModel load_in_4bit=True) for 4-bit MoE QLoRA, or train 26B-A4B in bfloat16."
        )
    import torch
    from transformers import BitsAndBytesConfig

    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8) else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_storage=compute_dtype,
    )


def load_unsloth_model(
    model_name: str,
    *,
    max_seq_length: int = 8192,
    lora_r: int = 32,
    lora_alpha: int | None = None,
    load_in_4bit: bool = True,
) -> tuple[Any, Any, Any]:
    """Load a Gemma 4 (dense or 26B-A4B MoE) model + PEFT LoRA adapter via Unsloth ``FastVisionModel``.

    Must be called after ``import unsloth`` has run before ``trl`` / ``transformers`` / ``peft`` imports.
    Returns ``(model, processor, tokenizer)``.
    """
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel

    model, processor = FastVisionModel.from_pretrained(
        model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        load_in_16bit=not load_in_4bit,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,  # adapts shared + all 128 routed experts on 26B-A4B while keeping router frozen
        r=lora_r,
        lora_alpha=lora_alpha if lora_alpha is not None else 2 * lora_r,
        lora_dropout=0.0,
        bias="none",
    )
    FastVisionModel.for_training(model)
    tok = getattr(processor, "tokenizer", processor)
    return model, processor, tok


def stop_token_ids(tokenizer: Any) -> list[int]:
    """EOS + Gemma 4 ``<turn|>`` (token ID 106) stop token IDs for ``model.generate``."""
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, list):
        ids.extend(eos)
    unk = getattr(tokenizer, "unk_token_id", None)
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for tok_str in ("<turn|>", "<|eot_id|>", "<|im_end|>"):
        if tok_str in vocab:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk and tid not in ids:
                ids.append(tid)
    return ids


def merge_adapter(base: str, adapter: str, out_dir: str = "/tmp/merged_model") -> str:
    """`adapter` is <repo>/<subfolder> (e.g. user/run/adapter), or several separated by commas, merged in that order
    (an RL adapter trained on top of an SFT adapter). Returns the directory of the merged checkpoint."""
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from trl.trainer.utils import create_model_from_path

    specs = [s.strip() for s in adapter.split(",") if s.strip()]
    # Merge in fp32 when stacking multiple adapters so intermediate bf16 mantissa rounding doesn't accumulate.
    load_dtype = torch.float32 if len(specs) > 1 else torch.bfloat16
    merged = create_model_from_path(base, dtype=load_dtype, device_map="cpu")  # "auto" would spread it over the GPUs
    for spec in specs:
        repo, sub = spec.rsplit("/", 1)
        ckpt = os.path.join(snapshot_download(repo, allow_patterns=[f"{sub}/adapter_*"]), sub)
        merged = PeftModel.from_pretrained(merged, ckpt).merge_and_unload()
    if load_dtype != torch.bfloat16:
        merged = merged.to(torch.bfloat16)
    merged.save_pretrained(out_dir)
    aux = snapshot_download(base, ignore_patterns=["*.safetensors", "eval_*", "sample_*"])
    for f in os.listdir(aux):  # tokenizer, chat template, processor configs
        if os.path.isfile(os.path.join(aux, f)) and not os.path.exists(os.path.join(out_dir, f)):
            shutil.copy(os.path.join(aux, f), out_dir)
    del merged
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()  # leave the GPUs free for vLLM / training
    print(f"merged {adapter} into {base} -> {out_dir}", flush=True)
    return out_dir
