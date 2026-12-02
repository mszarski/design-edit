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
VISION_AUDIO_EXCLUDE = r"(model\.(vision_tower|audio_tower|visual)|visual)\..*"
MOE_EXCLUDE = r"(model\.(vision_tower|audio_tower|visual)\..*|visual\..*|.*router.*|.*\.mlp\.gate\..*)"
MOE_EXPERT_PARAMS = ["experts.gate_up_proj", "experts.down_proj"]
# Exact 24 x 7 = 168 BF16 attention nn.Linear projections in Inkling2LoopForConditionalGeneration,
# matching caveman-so/caveling-2-mini's BF16-only post-training recipe while leaving all 1,130
# NVFP4/MXFP8 routed expert, router, loop-controller, vision, and MTP tensors byte-identical.
INKLING_ATTN_REGEX = (
    r".*language_model\.layers\.\d+\.self_attn\."
    r"(?:(?:q_proj|k_proj|v_proj|o_proj|relative_position_bias)\.linear|o_proj\.gate_proj|sink_proj)$"
)
INKLING_MODULE_TO_SAFETENSOR = {
    "q_proj.linear": "attn.wq_du.weight",
    "k_proj.linear": "attn.wk_dv.weight",
    "v_proj.linear": "attn.wv_dv.weight",
    "relative_position_bias.linear": "attn.wr_du.weight",
    "o_proj.linear": "attn.wo_ud.weight",
    "o_proj.gate_proj": "attn.gate_attn.weight",
    "sink_proj": "attn.attn_sink_proj.weight",
    "k_proj.sconv.weight_proj": "attn.k_sconv.weight_proj",
    "v_proj.sconv.weight_proj": "attn.v_sconv.weight_proj",
}
INKLING_GATE_TO_SAFETENSOR = {
    ("q_message_gate", "down_proj"): "controllers.attn.down_weight",
    ("q_message_gate", "message_gate_proj"): "controllers.attn.gain_weight",
    ("q_message_gate", "forget_gate_proj"): "controllers.attn.forget_weight",
    ("k_message_gate", "down_proj"): "controllers.k.down_weight",
    ("k_message_gate", "message_gate_proj"): "controllers.k.gain_weight",
    ("k_message_gate", "forget_gate_proj"): "controllers.k.forget_weight",
    ("v_message_gate", "down_proj"): "controllers.v.down_weight",
    ("v_message_gate", "message_gate_proj"): "controllers.v.gain_weight",
    ("v_message_gate", "forget_gate_proj"): "controllers.v.forget_weight",
    ("mlp_message_gate", "down_proj"): "controllers.mlp.down_weight",
    ("mlp_message_gate", "message_gate_proj"): "controllers.mlp.gain_weight",
    ("mlp_message_gate", "forget_gate_proj"): "controllers.mlp.forget_weight",
}


def is_gemma4_moe(model_name: str) -> bool:
    """True for Gemma 4 26B-A4B MoE checkpoints (128 routed 3D expert tensors + learned router)."""
    low = (model_name or "").lower()
    return "26b-a4b" in low or "26b_a4b" in low


def is_inkling(model_name: str) -> bool:
    """True for Thinking Machines Inkling-2 / Caveman Caveling-2 looped MoE checkpoints."""
    low = (model_name or "").lower()
    return any(k in low for k in ("inkling", "caveling", "varloop"))


def build_peft_config(
    model_name: str,
    r: int = 32,
    alpha: int | None = None,
    dropout: float = 0.0,
) -> Any:
    """Build a PEFT ``LoraConfig`` scoped to language decoder projections.

    Follows ``gemma-trainer`` & Inkling-2 rules:
    * Excludes frozen multimodal encoders (``model.vision_tower``, ``model.audio_tower``, ``model.visual``, ``visual``)
      so PEFT skips vision/audio layers during text or frozen-ViT fine-tuning.
    * For ``google/gemma-4-26B-A4B-it`` MoE, also targets the fused 3D routed expert parameter tensors
      (``experts.gate_up_proj``, ``experts.down_proj``) and freezes the router (``.*router.*``) to prevent collapse.
    * For ``Inkling-2-Mini`` / ``caveling-2-mini``, targets the ``168`` BF16 decoder attention projections
      (``INKLING_ATTN_REGEX``) while freezing NVFP4/MXFP8 routed experts, routers, loop message gates, and ViT.
    """
    from peft import LoraConfig

    lora_alpha = alpha if alpha is not None else 2 * r
    if is_inkling(model_name):
        return LoraConfig(
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=dropout,
            bias="none",
            target_modules=INKLING_ATTN_REGEX,
            exclude_modules=MOE_EXCLUDE,
            task_type="CAUSAL_LM",
        )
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
    if is_gemma4_moe(model_name) or is_inkling(model_name):
        raise ValueError(
            f"Standard bitsandbytes 4-bit quantization breaks {model_name!r} (skips 3D MoE experts and quantizes "
            "Inkling's 3x loop message gates). Use --unsloth or native BF16-attention LoRA instead."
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
    finetune_mlp_modules: bool | None = None,
) -> tuple[Any, Any, Any]:
    """Load a Gemma 4 or Inkling-2 / Caveling-2 model + PEFT LoRA adapter via Unsloth ``FastVisionModel``.

    Must be called after ``import unsloth`` has run before ``trl`` / ``transformers`` / ``peft`` imports.
    On Inkling-2 / Caveling-2, ``finetune_mlp_modules`` defaults to ``False`` so LoRA updates stay in BF16
    attention/gate projections and merge losslessly back into the native 19.5 GB NVFP4+MXFP8 safetensor checkpoint.
    Returns ``(model, processor, tokenizer)``.
    """
    import unsloth  # noqa: F401
    from unsloth import FastVisionModel

    if finetune_mlp_modules is None:
        finetune_mlp_modules = not is_inkling(model_name)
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
        finetune_mlp_modules=finetune_mlp_modules,
        r=lora_r,
        lora_alpha=lora_alpha if lora_alpha is not None else 2 * lora_r,
        lora_dropout=0.0,
        bias="none",
    )
    FastVisionModel.for_training(model)
    tok = getattr(processor, "tokenizer", processor)
    return model, processor, tok


def stop_token_ids(tokenizer: Any) -> list[int]:
    """EOS + Gemma 4 ``<turn|>`` / Inkling-2 ``<|content_model_end_sampling|>`` stop token IDs.

    Note: Inkling-2's ``<|end_message|>`` (200010) closes BOTH the thinking block and the answer block inside a single
    assistant turn, so it must NEVER be included as a generation stop token; ``<|content_model_end_sampling|>`` (200006)
    marks the true end of the assistant turn.
    """
    ids: list[int] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        ids.append(eos)
    elif isinstance(eos, list):
        ids.extend(eos)
    unk = getattr(tokenizer, "unk_token_id", None)
    vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
    for tok_str in ("<turn|>", "<|eot_id|>", "<|im_end|>", "<|content_model_end_sampling|>"):
        if tok_str in vocab:
            tid = tokenizer.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk and tid not in ids:
                ids.append(tid)
    return ids


def _inkling_safetensor_key(lora_prefix: str) -> str | None:
    """Map a PEFT/Unsloth LoRA module prefix on ``Inkling2Loop*`` to its native BF16 safetensor key."""
    import re

    m = re.search(r"layers\.(\d+)\.self_attn\.([a-z0-9_.]+)$", lora_prefix)
    if m:
        layer_idx, mod_suffix = m.group(1), m.group(2)
        native_attr = INKLING_MODULE_TO_SAFETENSOR.get(mod_suffix)
        return f"model.llm.layers.{layer_idx}.{native_attr}" if native_attr else None
    mg = re.search(r"layers\.(\d+)\.((?:q|k|v|mlp)_message_gate)\.([a-z0-9_]+)$", lora_prefix)
    if mg:
        layer_idx, gate_name, proj_name = mg.group(1), mg.group(2), mg.group(3)
        native_gate = INKLING_GATE_TO_SAFETENSOR.get((gate_name, proj_name))
        return f"model.llm.layers.{layer_idx}.{native_gate}" if native_gate else None
    return None


def merge_inkling_native_safetensors(base: str, specs: list[str], out_dir: str = "/tmp/merged_model") -> str:
    """Losslessly merge stacked BF16-attention LoRA adapters directly into Inkling-2 / Caveling-2's native
    19.5 GB NVFP4+MXFP8 safetensor checkpoint without touching or re-quantizing any expert/vision/MTP tensor."""
    import json
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    os.makedirs(out_dir, exist_ok=True)
    base_dir = snapshot_download(base, ignore_patterns=["eval_*", "sample_*", "*.mp4", "prompts/*"])
    for fname in os.listdir(base_dir):
        if fname == "model-00001-of-00001.safetensors" or fname.startswith("."):
            continue
        src = os.path.join(base_dir, fname)
        dst = os.path.join(out_dir, fname)
        if os.path.isfile(src) and not os.path.exists(dst):
            shutil.copy(src, dst)
        elif os.path.isdir(src) and not os.path.exists(dst):
            shutil.copytree(src, dst)

    deltas: dict[str, torch.Tensor] = {}
    for spec in specs:
        repo, sub = spec.rsplit("/", 1)
        ckpt_root = snapshot_download(repo, allow_patterns=[f"{sub}/adapter_*"])
        ckpt = os.path.join(ckpt_root, sub)
        cfg = json.load(open(os.path.join(ckpt, "adapter_config.json")))
        r = float(cfg["r"])
        alpha = float(cfg.get("lora_alpha", r))
        scale = alpha / r
        st_path = os.path.join(ckpt, "adapter_model.safetensors")
        sd = load_file(st_path, device="cpu")
        a_keys = [k for k in sd if ".lora_A." in k]
        for ak in a_keys:
            bk = ak.replace(".lora_A.", ".lora_B.")
            prefix = ak.split(".lora_A.", 1)[0]
            native_key = _inkling_safetensor_key(prefix)
            if native_key is None:
                raise ValueError(
                    f"LoRA tensor {ak!r} does not map to a native BF16 Inkling attention projection; "
                    "use full dequantized merge for expert/MLP adapters."
                )
            upd = (sd[bk].to(torch.float32) @ sd[ak].to(torch.float32)) * scale
            deltas[native_key] = deltas[native_key] + upd if native_key in deltas else upd

    src_st = os.path.join(base_dir, "model-00001-of-00001.safetensors")
    dst_st = os.path.join(out_dir, "model-00001-of-00001.safetensors")
    tensors: dict[str, torch.Tensor] = {}
    metadata: dict[str, str] | None = None
    with safe_open(src_st, framework="pt", device="cpu") as f:
        metadata = f.metadata()
        for k in f.keys():
            t = f.get_tensor(k)
            if k in deltas:
                t = (t.to(torch.float32) + deltas[k]).to(torch.bfloat16)
            tensors[k] = t
    save_file(tensors, dst_st, metadata=metadata)
    print(f"merged {len(deltas)} BF16 attention tensors from {specs} into native NVFP4/MXFP8 {out_dir}", flush=True)
    return out_dir


def merge_adapter(base: str, adapter: str, out_dir: str = "/tmp/merged_model") -> str:
    """`adapter` is <repo>/<subfolder> (e.g. user/run/adapter), or several separated by commas, merged in that order
    (an RL adapter trained on top of an SFT adapter). Returns the directory of the merged checkpoint."""
    specs = [s.strip() for s in adapter.split(",") if s.strip()]
    if is_inkling(base):
        return merge_inkling_native_safetensors(base, specs, out_dir=out_dir)

    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from trl.trainer.utils import create_model_from_path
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


def patch_inkling_chunked_attention(q_chunk: int = 512) -> bool:
    """Patch ``transformers`` Inkling2Loop eager attention + relative position bias to slice along ``q_len``.

    Upstream ``Inkling2LoopRelativePositionBias`` + ``eager_attention_forward`` materialize five full
    ``[B, num_heads, Q, K]`` tensors at once (``INT64`` ``gather_index``, ``BF16`` ``position_bias``,
    ``BF16`` ``attn_weights``, ``FP32`` ``combined_logits``, ``FP32`` ``softmax`` = ``20 * B * H * Q * K`` bytes,
    exceeding 40–130 GiB on 8k–14k sequences). Slicing ``Q`` into ``q_chunk`` blocks with non-reentrant
    gradient checkpointing produces bit-identical forward outputs and parameter gradients in ``<1.5 GiB``.
    """
    import importlib
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    try:
        mod = importlib.import_module("transformers.models.inkling2_loop.modeling_inkling2_loop")
    except ModuleNotFoundError:
        return False
    if getattr(mod, "_design_edit_chunked_attn", False):
        return True

    orig_eager = mod.eager_attention_forward
    repeat_kv = mod.repeat_kv

    def _lazy_rel_pos_bias_forward(self, hidden_states, relative_distance, position_ids):
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        rel_logits = (relative_states @ self.proj).transpose(1, 2)
        if relative_distance.shape[-2] <= q_chunk:
            gather_index = relative_distance.clamp(0, self.rel_extent - 1).expand(*rel_logits.shape[:2], -1, -1)
            position_bias = rel_logits.gather(-1, gather_index)
            return position_bias.masked_fill((relative_distance < 0) | (relative_distance >= self.rel_extent), 0.0)
        return (rel_logits, relative_distance, self.rel_extent)

    def _chunked_eager_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        scaling: float,
        dropout: float = 0.0,
        position_bias=None,
        sinks=None,
        **kwargs,
    ):
        is_lazy = isinstance(position_bias, tuple)
        q_len = query.shape[2]
        if not is_lazy and q_len <= q_chunk:
            return orig_eager(
                module, query, key, value, attention_mask, scaling,
                dropout=dropout, position_bias=position_bias, sinks=sinks, **kwargs,
            )

        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        if is_lazy:
            rel_logits, relative_distance, rel_extent = position_bias
        else:
            rel_logits, relative_distance, rel_extent = None, None, 0

        def _step(q_c, k_s, v_s, rl_c, rd_c, pb_c, am_c, sk_c):
            attn_w = torch.matmul(q_c, k_s.transpose(2, 3)) * scaling
            if rl_c is not None:
                g_idx = rd_c.clamp(0, rel_extent - 1).expand(*rl_c.shape[:2], -1, -1)
                bias_c = rl_c.gather(-1, g_idx).masked_fill((rd_c < 0) | (rd_c >= rel_extent), 0.0)
                attn_w = attn_w + bias_c
            elif pb_c is not None:
                attn_w = attn_w + pb_c
            if am_c is not None:
                attn_w = attn_w + am_c
            if sk_c is not None:
                comb = torch.cat([attn_w, sk_c], dim=-1).float()
                probs = F.softmax(comb, dim=-1)[..., :-1].to(q_c.dtype)
            else:
                probs = F.softmax(attn_w, dim=-1, dtype=torch.float32).to(q_c.dtype)
            probs = F.dropout(probs, p=dropout, training=module.training)
            return torch.matmul(probs, v_s).transpose(1, 2)

        need_ckpt = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad
            for t in (query, key_states, value_states, rel_logits, sinks)
        )
        outs = []
        for q0 in range(0, q_len, q_chunk):
            q1 = min(q0 + q_chunk, q_len)
            q_c = query[:, :, q0:q1, :]
            rl_c = rel_logits[:, :, q0:q1, :] if rel_logits is not None else None
            rd_c = (relative_distance[..., q0:q1, :]
                    if (relative_distance is not None and relative_distance.shape[-2] > 1)
                    else relative_distance)
            pb_c = (None if is_lazy else
                    (position_bias[:, :, q0:q1, :]
                     if (position_bias is not None and position_bias.shape[-2] > 1)
                     else position_bias))
            am_c = (attention_mask[:, :, q0:q1, :]
                    if (attention_mask is not None and attention_mask.shape[-2] > 1)
                    else attention_mask)
            sk_c = sinks[:, :, q0:q1, :] if (sinks is not None and sinks.shape[-2] > 1) else sinks
            if need_ckpt:
                out_c = checkpoint(_step, q_c, key_states, value_states, rl_c, rd_c, pb_c, am_c, sk_c,
                                   use_reentrant=False)
            else:
                out_c = _step(q_c, key_states, value_states, rl_c, rd_c, pb_c, am_c, sk_c)
            outs.append(out_c)
        return torch.cat(outs, dim=1).contiguous(), None

    mod.Inkling2LoopRelativePositionBias.forward = _lazy_rel_pos_bias_forward
    mod.eager_attention_forward = _chunked_eager_attention_forward
    mod._design_edit_chunked_attn = True
    print(f"Patched Inkling2Loop attention + relative position bias with q_chunk={q_chunk}", flush=True)
    return True

