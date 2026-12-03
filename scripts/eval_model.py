# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch",
#     "transformers>=5.0",
#     "accelerate>=1.0",
#     "datasets>=3.0",
#     "huggingface_hub>=0.34",
#     "vllm>=0.22",
#     "trl==1.17.1",
#     "peft>=0.17",
#     "kernels",
#     "flash-linear-attention",
#     "playwright",
# ]
# ///
"""Score a Hub model (e.g. the SFT checkpoint) on one or more dataset splits, greedy decoding.

    hf jobs uv run --flavor l40sx1 --timeout 1h --secrets HF_TOKEN scripts/eval_model.py \
        --dataset <user>/design-edits --model <user>/design-edit-sft \
        --splits test,test_paraphrased,test_novel,test_novel_paraphrased

Writes eval_<split>.json (per-example outputs + summary) to the model repo unless --no-push.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def bootstrap(dataset_repo: str) -> None:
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


_RENDERER = None
ARGS = None


def review_content(prompt: list, output: str):
    """The review message; with --review-geometry includes Playwright pixel diagnostics, and with --review-image
    attaches an annotated side-by-side BEFORE | AFTER #id diff screenshot (ordered image-before-text for Gemma 4 Vision)."""
    from design_edit.revise import _design_of, review_message

    use_img = getattr(ARGS, "review_image", False) or getattr(ARGS, "review_image_structural", False)
    use_geo = getattr(ARGS, "review_geometry", False) or (
        use_img and not getattr(ARGS, "no_review_geometry", False)
    )
    rend = _renderer() if use_geo else None
    text = review_message(prompt, output, renderer=rend)
    if getattr(ARGS, "strict_review_scope", False):
        text += ("\n\nImportant: do not fix or polish anything else you notice on the screen — pre-existing "
                 "details or off-system values that the request did not ask about must stay untouched; remove "
                 "any unrequested changes from your patch.")
    if not use_img:
        return text
    import base64

    from design_edit.goal_reward import focus_node
    from design_edit.revise import normalize_patch_syntax
    from design_edit.schema import apply_patch, parse, parse_patch, strip_fences

    global _RENDERER
    if _RENDERER is None:
        from design_edit.geometry import Renderer

        _RENDERER = Renderer().__enter__()
    design = _design_of(prompt)
    raw_p = strip_fences(output).strip()
    clean_patch = raw_p if getattr(ARGS, "no_normalize_syntax", False) else normalize_patch_syntax(raw_p)
    try:
        before = parse(design)
        after = apply_patch(before, clean_patch)
        ops = parse_patch(clean_patch)
    except Exception:  # noqa: BLE001  the text already explains the failure
        return text
    if getattr(ARGS, "review_image_structural", False):
        has_struct = any(op.get("op") in ("insert", "move", "delete", "duplicate") for op in ops)
        if not has_struct and len(_RENDERER.new_issues(before, after)) == 0:
            return text
    if getattr(ARGS, "raw_review_image", False):
        imgs = [_RENDERER.screenshot(after)]
    else:
        imgs = [_RENDERER.diff_screenshot(before, after)]
    fid = focus_node(before, after)
    zoom = _RENDERER.crop(after, fid) if fid else None
    if zoom:
        imgs.append(zoom)
    note = (
        "\n\nAttached above: a side-by-side BEFORE | AFTER render of your patch with `#id` badges on changed elements "
        "(green) and their immediate siblings (dashed)"
        + (" plus a 2x close-up of the edited area." if zoom else ".")
        + " Use the visual diff ONLY to verify: (1) every requested target/sibling was updated and properly aligned, "
        "(2) no clipping/overlap/unreadable text was introduced, and (3) NO unrequested elements changed between BEFORE "
        "and AFTER (if an unrequested element has a green box, revert it). Trust the DSL text for exact hex colors, "
        "font sizes, and spacing tokens."
    )
    # gemma-trainer rule: always place image content blocks BEFORE text inside user turns.
    return [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}
        for b in imgs
    ] + [{"type": "text", "text": text + note}]


def _png_part(b: bytes) -> dict:
    import base64

    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b).decode()}}


def _renderer():
    global _RENDERER
    if _RENDERER is None:
        from design_edit.geometry import Renderer

        _RENDERER = Renderer().__enter__()
    return _RENDERER


def with_first_image(prompt: list) -> list:
    """The prompt with a screenshot of the original design attached before text in the user turn."""
    from design_edit.revise import _design_of
    from design_edit.schema import parse

    design = _design_of(prompt)
    if not design or not isinstance(prompt[-1]["content"], str):
        return prompt
    png = _renderer().screenshot(parse(design))
    text = prompt[-1]["content"] + "\n\nAttached above: a screenshot of the design as it is now (before your edit)."
    return prompt[:-1] + [{"role": "user", "content": [_png_part(png), {"type": "text", "text": text}]}]


COMPLETENESS = ("Above is a screenshot of the design after your patch. Check ONE thing only: is any part of the request "
                "still missing (an instance not updated, a requested element not added, a step not done)? If something "
                "is missing, reply with your full patch plus the extra lines needed; keep every line of your patch "
                "exactly as it is. If nothing is missing, reply with your patch unchanged. Do not change anything else.")


def completeness_content(prompt: list, output: str):
    from design_edit.revise import _design_of
    from design_edit.schema import apply_patch, parse, strip_fences

    try:
        after = apply_patch(parse(_design_of(prompt)), strip_fences(output).strip())
    except Exception:  # noqa: BLE001
        return COMPLETENESS.replace("Above is a screenshot of the design after your patch. ", "")
    return [_png_part(_renderer().screenshot(after)), {"type": "text", "text": COMPLETENESS}]


CHECKLIST = ("Before writing the patch, think it through: (1) restate what the request requires, including implied "
             "consequences; (2) list every element on the screen it affects, checking repeated components one by one; "
             "(3) note the design-system values that apply; (4) write the patch; (5) check the patch against your list "
             "and the design system, and fix anything missed or changed unnecessarily.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="google/gemma-4-31B-it")
    ap.add_argument("--splits", default="test")
    ap.add_argument("--n", type=int, default=None, help="max rows per split")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--vllm", action="store_true", help="generate with vLLM (much faster for large models)")
    ap.add_argument("--no-think", action="store_true", help="enable_thinking=False in the chat template")
    ap.add_argument("--template-kwargs", default=None, help="JSON chat-template kwargs")
    ap.add_argument("--results-repo", default=None,
                    help="upload eval JSONs here (prefixed by the model name) instead of to the model repo, e.g. for a third-party model")
    ap.add_argument("--multimodal", action="store_true",
                    help="transformers path for models that only load as AutoModelForMultimodalLM + AutoProcessor")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--max-model-len", type=int, default=12288, help="vLLM context (fits large screens + review round)")
    ap.add_argument("--revise-rounds", type=int, default=0,
                    help="after answering, show the model the applied result and let it revise (vLLM path)")
    ap.add_argument("--vote", type=int, default=0,
                    help="sample this many answers (temperature 0.8) and keep the one most samples agree on (vLLM)")
    ap.add_argument("--keep-special-tokens", action="store_true",
                    help="decode special tokens (auto-enabled when thinking is active so Gemma <channel|> stays separable)")
    ap.add_argument("--first-image", action="store_true",
                    help="the first turn also shows a screenshot of the ORIGINAL design (before any edit)")
    ap.add_argument("--completeness-check", action="store_true",
                    help="after the review rounds, one more turn shows a screenshot of the result and asks only whether "
                         "part of the request is missing; its patch is kept only if it contains every line of the "
                         "previous patch (it may add, never change)")
    ap.add_argument("--review-image", action="store_true",
                    help="review rounds attach a side-by-side BEFORE | AFTER #id visual diff (plus 2x close-up and "
                         "--review-geometry pixel diagnostics) ordered image-before-text for Gemma 4 Vision")
    ap.add_argument("--review-image-structural", action="store_true",
                    help="selective visual review: attach the BEFORE | AFTER #id diff ONLY when Turn 1 executes "
                         "structural ops (insert/move/delete/duplicate) or triggers a 4px Playwright layout issue, "
                         "using text + --review-geometry on pure property-set patches")
    ap.add_argument("--raw-review-image", action="store_true",
                    help="with --review-image: send an unannotated AFTER screenshot instead of the BEFORE | AFTER #id diff")
    ap.add_argument("--review-geometry", action="store_true",
                    help="review rounds run Playwright layout checks (geometry.Renderer) and include exact pixel "
                         "clip/overlap/overflow diagnostics in review_message whenever the patch broke layout")
    ap.add_argument("--no-review-geometry", action="store_true",
                    help="with --review-image: skip text Playwright geometry diagnostics")
    ap.add_argument("--max-soft-tokens", type=int, default=560, choices=[70, 140, 280, 560, 1120],
                    help="Gemma 4 Vision image token budget (560 keeps side-by-side #id badges sharp at low cost)")
    ap.add_argument("--strict-review-scope", action="store_true",
                    help="remind Turn-2 text review not to modify pre-existing off-system elements outside request scope")
    ap.add_argument("--system-suffix", default="",
                    help="text appended to the system prompt (vLLM path); 'checklist' = the built-in CHECKLIST")
    ap.add_argument("--tag", default="", help="subfolder for the result files, e.g. 'think' (keeps runs apart)")
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter(s) to merge into --model first, as <repo>/<subfolder>, comma-separated to stack (SFT,RL)")
    ap.add_argument("--dtype", default=None,
                    help="vLLM model dtype (defaults to 'auto' for NVFP4/MXFP8 Inkling/Caveling checkpoints, else 'bfloat16')")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="sampling temperature for single-pass/review decoding (default 0.0 greedy)")
    ap.add_argument("--retry-invalid", type=int, default=0,
                    help="max targeted re-samples when greedy decoding hits an unclosed thought or PatchError (0 = off)")
    ap.add_argument("--retry-temperature", type=float, default=0.5,
                    help="sampling temperature used only on --retry-invalid fallback attempts")
    ap.add_argument("--retry-presence-penalty", type=float, default=0.1,
                    help="presence_penalty used on --retry-invalid fallback attempts to break greedy audit loops")
    ap.add_argument("--no-normalize-syntax", action="store_true",
                    help="disable deterministic patch target/indent syntax normalization in revise.py")
    ap.add_argument("--escalate-from", default=None,
                    help="verifier-routed cascade: local path or '<dataset_repo>:<path_in_repo>' of fast-tier eval JSON; "
                         "runs --model ONLY on rows flagged by needs_cascade_escalation()")
    args = ap.parse_args()
    global ARGS
    ARGS = args
    use_mm = args.review_image or args.review_image_structural or args.first_image or args.completeness_check
    if args.review_geometry or use_mm:
        import subprocess

        subprocess.run([sys.executable, "-m", "playwright", "install", "--with-deps", "chromium"], check=True)
    bootstrap(args.dataset)

    out_repo, out_prefix, model_path = args.model, (args.tag + "/" if args.tag else ""), args.model
    if args.adapter:
        from design_edit.lora import merge_adapter

        model_path = merge_adapter(args.model, args.adapter, "/tmp/merged_model")
        repo, sub = args.adapter.split(",")[-1].strip().rsplit("/", 1)
        out_repo, out_prefix = repo, sub + "/" + out_prefix
        if use_mm:
            for fn in ("processor_config.json", "preprocessor_config.json"):
                p_cfg = Path(model_path) / fn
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

    import torch
    from datasets import load_dataset
    from huggingface_hub import upload_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from design_edit.evaluate import evaluate, format_report
    from design_edit.lora import is_inkling, stop_token_ids
    from design_edit.schema import split_reasoning, strip_fences

    inkling_mode = is_inkling(args.model)
    if inkling_mode:
        tkw = {"reasoning_effort": "none" if args.no_think else "xhigh"}
    else:
        tkw = {"enable_thinking": not args.no_think}
    if args.template_kwargs:
        tkw.update(json.loads(args.template_kwargs))
    if inkling_mode:
        thinking_on = tkw.get("reasoning_effort") not in ("none", 0, 0.0)
    else:
        thinking_on = bool(tkw.get("enable_thinking", not args.no_think))
    keep_special = args.keep_special_tokens or thinking_on
    vllm_dtype = args.dtype or ("auto" if inkling_mode else "bfloat16")

    if args.vllm:
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams

        llm = LLM(model=model_path, dtype=vllm_dtype, max_model_len=args.max_model_len, gpu_memory_utilization=0.9,
                  limit_mm_per_prompt={"image": 3 if use_mm else 0})
        params = SamplingParams(temperature=args.temperature, max_tokens=args.max_new_tokens,
                                skip_special_tokens=not keep_special,
                                **({"seed": 0} if args.temperature > 0 else {}))

        def generate(prompts):
            from design_edit.revise import needs_revision_retry, needs_sampling_retry

            if args.first_image:
                prompts = [with_first_image(p) for p in prompts]
            if args.system_suffix == "checklist":
                args.system_suffix = CHECKLIST
            if args.system_suffix:
                prompts = [[{**m, "content": m["content"] + "\n\n" + args.system_suffix} if m["role"] == "system"
                            else m for m in p] for p in prompts]
            if args.vote > 1:
                from design_edit.revise import _design_of
                from design_edit.vote import vote

                vparams = SamplingParams(n=args.vote, temperature=0.8, top_p=0.95, max_tokens=args.max_new_tokens,
                                         skip_special_tokens=not keep_special, seed=0)
                outs = llm.chat(prompts, vparams, chat_template_kwargs=tkw, use_tqdm=False)
                texts = []
                for p, o in zip(prompts, outs):
                    cands = [c.text if (c.finish_reason == "stop" or not thinking_on) else "" for c in o.outputs]
                    design = _design_of(p)
                    texts.append(cands[vote(design, cands)] if design else cands[0])
            else:
                outs = llm.chat(prompts, params, chat_template_kwargs=tkw, use_tqdm=False)
                # Guard Turn 1 against truncated reasoning (same failure mode as Turn 2 when <think> opens in prompt).
                texts = [o.outputs[0].text if (o.outputs[0].finish_reason == "stop" or not thinking_on) else ""
                         for o in outs]
                norm_syn = not args.no_normalize_syntax
                for att in range(args.retry_invalid):
                    bad = [idx for idx, (p, t) in enumerate(zip(prompts, texts))
                           if needs_sampling_retry(p, t, require_closed_think=thinking_on, normalize_syntax=norm_syn)]
                    if not bad:
                        break
                    rparams = SamplingParams(
                        temperature=args.retry_temperature,
                        top_p=0.95,
                        presence_penalty=args.retry_presence_penalty,
                        max_tokens=args.max_new_tokens,
                        skip_special_tokens=not keep_special,
                        seed=att + 1,
                    )
                    routs = llm.chat([prompts[i] for i in bad], rparams, chat_template_kwargs=tkw, use_tqdm=False)
                    recovered = 0
                    for idx, ro in zip(bad, routs):
                        cand = ro.outputs[0].text if (ro.outputs[0].finish_reason == "stop" or not thinking_on) else ""
                        if cand and not needs_sampling_retry(prompts[idx], cand, require_closed_think=thinking_on, normalize_syntax=norm_syn):
                            texts[idx] = cand
                            recovered += 1
                    print(f"Turn-1 retry #{att + 1}: recovered {recovered}/{len(bad)} invalid/unclosed outputs", flush=True)
            if not getattr(generate, "_shown", False):
                generate._shown = True
                for t in texts[:2]:
                    print("raw output sample:", repr(t[:200]), flush=True)
            norm_syn = not args.no_normalize_syntax
            if norm_syn and args.revise_rounds == 0:
                from design_edit.revise import repack_normalized_answer

                texts = [repack_normalized_answer(t, require_closed_think=thinking_on) for t in texts]
            for _ in range(args.revise_rounds):  # propose -> apply -> review -> revise
                from design_edit.revise import normalize_patch_syntax, resolve_revision

                def _assistant_patch(txt: str) -> str:
                    rp = strip_fences(txt, require_closed_think=thinking_on)
                    return normalize_patch_syntax(rp) if norm_syn else rp

                convs = [p + [{"role": "assistant", "content": _assistant_patch(t)},
                              {"role": "user", "content": review_content(p, t)}] for p, t in zip(prompts, texts)]
                outs = llm.chat(convs, params, chat_template_kwargs=tkw, use_tqdm=False)
                revised = [o.outputs[0].text if o.outputs[0].finish_reason == "stop" else "" for o in outs]
                for att in range(args.retry_invalid):
                    bad = [idx for idx, (p, t, r) in enumerate(zip(prompts, texts, revised))
                           if needs_revision_retry(p, t, r, require_closed_think=thinking_on, normalize_syntax=norm_syn)]
                    if not bad:
                        break
                    rparams = SamplingParams(
                        temperature=args.retry_temperature,
                        top_p=0.95,
                        presence_penalty=args.retry_presence_penalty,
                        max_tokens=args.max_new_tokens,
                        skip_special_tokens=not keep_special,
                        seed=100 + att + 1,
                    )
                    routs = llm.chat([convs[i] for i in bad], rparams, chat_template_kwargs=tkw, use_tqdm=False)
                    recovered = 0
                    for idx, ro in zip(bad, routs):
                        cand = ro.outputs[0].text if ro.outputs[0].finish_reason == "stop" else ""
                        if cand and not needs_revision_retry(prompts[idx], texts[idx], cand, require_closed_think=thinking_on, normalize_syntax=norm_syn):
                            revised[idx] = cand
                            recovered += 1
                    print(f"Turn-2 retry #{att + 1}: recovered {recovered}/{len(bad)} invalid/unclosed revisions", flush=True)
                texts = [resolve_revision(p, t, r, require_closed_think=thinking_on, normalize_syntax=norm_syn)
                         for p, t, r in zip(prompts, texts, revised)]
            if args.completeness_check:
                convs = [p + [{"role": "assistant", "content": strip_fences(t, require_closed_think=thinking_on)},
                              {"role": "user", "content": completeness_content(p, t)}] for p, t in zip(prompts, texts)]
                outs = llm.chat(convs, params, chat_template_kwargs=tkw, use_tqdm=False)
                added = 0
                for k, o in enumerate(outs):
                    if o.outputs[0].finish_reason != "stop" and thinking_on:
                        continue
                    new = strip_fences(o.outputs[0].text, require_closed_think=thinking_on).strip()
                    old_lines = [x.strip() for x in strip_fences(texts[k], require_closed_think=thinking_on).strip().splitlines() if x.strip()]
                    new_lines = {x.strip() for x in new.splitlines() if x.strip()}
                    if new and old_lines and all(x in new_lines for x in old_lines) and len(new_lines) > len(old_lines):
                        texts[k] = o.outputs[0].text
                        added += 1
                print(f"completeness check added lines to {added}/{len(texts)} answers", flush=True)
            return texts
    elif args.multimodal:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        proc = AutoProcessor.from_pretrained(model_path)
        tok = getattr(proc, "tokenizer", proc)
        tok.padding_side = "left"
        eos_ids = stop_token_ids(tok)
        model = AutoModelForMultimodalLM.from_pretrained(model_path, device_map="auto").eval()
        print("loaded", type(model).__name__, "dtype", next(model.parameters()).dtype, flush=True)

        @torch.no_grad()
        def generate(prompts):
            texts = [proc.apply_chat_template(p, tokenize=False, add_generation_prompt=True, **tkw) for p in prompts]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos_ids or tok.eos_token_id)
            raw = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=False)
            if not getattr(generate, "_shown", False):
                generate._shown = True
                print("prompt tail:", repr(texts[0][-300:]), flush=True)
                for t in raw[:3]:
                    print("raw output sample:", repr(t[:600]), flush=True)
            return raw
    else:
        tok = AutoTokenizer.from_pretrained(model_path)
        tok.padding_side = "left"
        eos_ids = stop_token_ids(tok)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto").eval()

        @torch.no_grad()
        def generate(prompts):
            texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True, **tkw) for p in prompts]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            out = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id, eos_token_id=eos_ids or tok.eos_token_id)
            return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=not keep_special)

    def _load_fast_rows(spec: str) -> list[dict]:
        p_local = Path(spec)
        if p_local.is_file():
            return json.loads(p_local.read_text())["rows"]
        if ":" in spec:
            from huggingface_hub import hf_hub_download

            r_id, r_file = spec.split(":", 1)
            dl = hf_hub_download(r_id, r_file, repo_type="dataset")
            return json.loads(Path(dl).read_text())["rows"]
        raise FileNotFoundError(f"--escalate-from spec not found: {spec}")

    overall = {}
    for split in args.splits.split(","):
        if args.dataset.endswith(".jsonl") and Path(args.dataset).is_file():
            ds = load_dataset("json", data_files={split: args.dataset}, split=split)
        else:
            ds = load_dataset(args.dataset, split=split)
        if args.n:
            ds = ds.select(range(min(args.n, len(ds))))

        esc_meta = {}
        if args.escalate_from:
            from collections import Counter
            from design_edit.revise import needs_cascade_escalation, repack_normalized_answer

            fast_rows = _load_fast_rows(args.escalate_from)[: len(ds)]
            assert len(fast_rows) == len(ds), f"fast rows {len(fast_rows)} != dataset {len(ds)}"
            rend = _renderer() if (args.review_geometry or use_mm) else None
            esc_indices: list[int] = []
            reasons = Counter()
            cached_outs: dict[int, str] = {}
            for i in range(len(ds)):
                row_i = ds[i]
                fast_out = fast_rows[i]["output"]
                if not args.no_normalize_syntax:
                    fast_out = repack_normalized_answer(fast_out)
                need, why = needs_cascade_escalation(
                    row_i["before"],
                    fast_out,
                    ds_text=row_i.get("design_system"),
                    instruction=row_i.get("instruction"),
                    renderer=rend,
                )
                if need:
                    esc_indices.append(i)
                    reasons[why.split(":", 1)[0]] += 1
                else:
                    cached_outs[i] = fast_out
            print(
                f"Cascade router: escalating {len(esc_indices)}/{len(ds)} "
                f"({100.0 * len(esc_indices) / max(1, len(ds)):.1f}%) rows -> {dict(reasons)}",
                flush=True,
            )
            esc_outs: dict[int, str] = {}
            if esc_indices:
                sub_ds = ds.select(esc_indices)
                sub_res = evaluate(sub_ds, generate, batch_size=args.batch)
                for pos, orig_idx in enumerate(esc_indices):
                    esc_outs[orig_idx] = sub_res["rows"][pos]["output"]

            hard_fail = ("empty_or_unclosed", "patch_error", "noop", "dsl_violation")

            def _routed_generate(batch_prompts):
                out_batch = []
                cur = getattr(_routed_generate, "_cursor", 0)
                for k_off in range(len(batch_prompts)):
                    idx_g = cur + k_off
                    if idx_g in cached_outs:
                        out_batch.append(cached_outs[idx_g])
                    else:
                        slow_raw = esc_outs[idx_g]
                        slow_cand = repack_normalized_answer(slow_raw) if not args.no_normalize_syntax else slow_raw
                        fast_cand = (
                            repack_normalized_answer(fast_rows[idx_g]["output"])
                            if not args.no_normalize_syntax
                            else fast_rows[idx_g]["output"]
                        )
                        sn, swhy = needs_cascade_escalation(
                            ds[idx_g]["before"],
                            slow_cand,
                            ds_text=ds[idx_g].get("design_system"),
                            renderer=rend,
                            max_think_words=0,
                            max_patch_ops=0,
                        )
                        _, fwhy = needs_cascade_escalation(
                            ds[idx_g]["before"],
                            fast_cand,
                            ds_text=ds[idx_g].get("design_system"),
                            instruction=ds[idx_g].get("instruction"),
                            renderer=rend,
                        )
                        if sn and any(swhy.startswith(p) for p in hard_fail) and not any(fwhy.startswith(p) for p in hard_fail):
                            out_batch.append(fast_cand)
                        else:
                            out_batch.append(slow_cand)
                _routed_generate._cursor = cur + len(batch_prompts)
                return out_batch

            result = evaluate(ds, _routed_generate, batch_size=max(1, len(ds)))
            esc_meta = {
                "escalated_count": len(esc_indices),
                "escalation_rate": round(len(esc_indices) / max(1, len(ds)), 4),
                "escalation_reasons": dict(reasons),
            }
        else:
            result = evaluate(ds, generate, batch_size=args.batch)
        print(f"\n=== {split} (n={len(ds)}) ===\n{format_report(result)}", flush=True)
        overall[split] = {**result["overall"], **esc_meta}
        outs = [r.get("output", "") for r in result.get("rows", [])]
        if outs:
            splits = [split_reasoning(o, require_closed_think=thinking_on) for o in outs]
            think = sorted(len(th.split()) for th, _ in splits)
            lines = sorted(len(ans.strip().splitlines()) for _, ans in splits)
            overall[split] |= {"think_words_median": think[len(think) // 2], "patch_lines_median": lines[len(lines) // 2],
                               "empty": sum(1 for _, ans in splits if not ans.strip())}
        path = f"eval_{split}.json"
        Path(path).write_text(json.dumps(result, indent=1))
        if not args.no_push:
            if args.results_repo:
                upload_file(path_or_fileobj=path, repo_id=args.results_repo, repo_type="dataset",
                            path_in_repo=f"{args.model.replace('/', '__')}/{out_prefix}{path}")
            else:
                upload_file(path_or_fileobj=path, path_in_repo=out_prefix + path, repo_id=out_repo)
    print("\nSUMMARY " + json.dumps(overall))
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
