"""Review turn for propose -> apply -> review -> revise (the text analogue of CADGenBench's render-and-review loop).

After the model answers, the harness applies the patch and shows the outcome: every change in plain words, the
resulting design, or the error if the patch didn't apply. The model then keeps or corrects its answer.
"""

from __future__ import annotations

import re

from typing import Any

from .schema import PatchError, apply_patch, parse, serialize, strip_fences

REVIEW = """I applied your patch. {outcome}

Check the result against the request{ds}.{geo_fix} If it fully and minimally does what was asked, reply with the same patch.
Otherwise reply with a corrected complete patch (relative to the ORIGINAL design). Reply with the patch only."""


def _text(content) -> str:
    """Message content as text (multimodal content is a list of parts; keep the text parts)."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content


def _design_of(prompt: list[dict]) -> str | None:
    m = re.search(r"Design:\n(.*?)\n\nRequest: ", _text(prompt[-1]["content"]), re.S)
    return m.group(1) if m else None


def review_message(prompt: list[dict], output: str, *, renderer: Any = None) -> str:
    from .goal_reward import describe_changes

    text = _design_of(prompt)
    ds = " and the design system" if "Design system:" in _text(prompt[-1]["content"]) else ""
    patch = strip_fences(output).strip()
    if text is None:
        return REVIEW.format(outcome="", ds=ds, geo_fix="")
    before = parse(text)
    if not patch:
        return REVIEW.format(outcome="Your reply contained no patch, so nothing changed.", ds=ds, geo_fix="")
    try:
        after = apply_patch(before, patch)
    except (PatchError, ValueError, KeyError, IndexError) as e:
        return REVIEW.format(outcome=f"It failed to apply: {e}. Nothing changed.", ds=ds, geo_fix="")
    changes = describe_changes(before, after) or "(no changes)"
    geo_block, geo_fix = "", ""
    if renderer is not None:
        try:
            geo_lines = renderer.describe_new_issues(before, after)
        except Exception:  # noqa: BLE001
            geo_lines = []
        if geo_lines:
            geo_block = ("\n\nLayout issues introduced by your patch (rendered in Chromium):\n"
                         + "\n".join(f"- {line}" for line in geo_lines))
            geo_fix = " Fix the layout issues your patch introduced without changing unrelated elements."
    return REVIEW.format(
        outcome=f"Changes it made:\n{changes}{geo_block}\n\nResulting design:\n{serialize(after)}",
        ds=ds,
        geo_fix=geo_fix,
    )


def _repack_answer(raw_revision: str, new_patch: str, *, require_closed_think: bool = False) -> str:
    """Preserve ``raw_revision``'s reasoning block while replacing its patch body."""
    from .schema import split_reasoning

    th, _ = split_reasoning(raw_revision, require_closed_think=require_closed_think)
    if not th:
        return new_patch
    if "<|content_text|>" in raw_revision:
        return f"<|content_thinking|>{th}<|end_message|><|message_model|><|content_text|>{new_patch}<|end_message|>"
    if "<channel|>" in raw_revision:
        return f"<|channel>thought\n{th}<channel|>{new_patch}"
    return f"<think>\n{th}\n</think>\n{new_patch}"


def resolve_revision(
    prompt: list[dict],
    draft: str,
    revision: str,
    *,
    require_closed_think: bool = False,
) -> str:
    """Resolve a Turn-2 ``revision`` against the original design and Turn-1 ``draft``.

    1. If ``revision`` contains no patch (or an unclosed thought block), keep ``draft``.
    2. If ``revision`` applies directly to ``before``, return ``revision`` unchanged.
    3. If ``revision`` fails on ``before`` (e.g. an incremental delta targeting nodes inserted into
       ``Resulting design:`` in Turn 1), try applying ``revision`` on top of ``after1 = apply_patch(before, draft)``
       and compose ``diff(before, after2)`` into a canonical complete patch relative to ``before``.
    4. If ``revision`` applies to neither ``before`` nor ``after1`` while ``draft`` applies cleanly to ``before``,
       keep ``draft`` rather than overwriting a valid patch with a ``PatchError``.
    """
    from .schema import diff, docs_equal, format_patch

    p2 = strip_fences(revision, require_closed_think=require_closed_think).strip()
    if not p2:
        return draft
    text = _design_of(prompt)
    if text is None:
        return revision
    before = parse(text)
    try:
        apply_patch(before, p2)
        return revision
    except (PatchError, ValueError, KeyError, IndexError):
        pass

    p1 = strip_fences(draft, require_closed_think=require_closed_think).strip()
    if not p1:
        return revision
    try:
        after1 = apply_patch(before, p1)
    except (PatchError, ValueError, KeyError, IndexError):
        return revision
    try:
        after2 = apply_patch(after1, p2)
    except (PatchError, ValueError, KeyError, IndexError):
        return draft
    if docs_equal(before, after2):
        return draft
    composed = format_patch(diff(before, after2))
    return _repack_answer(revision, composed, require_closed_think=require_closed_think) if composed.strip() else draft


def needs_sampling_retry(prompt: list[dict], output: str, *, require_closed_think: bool = False) -> bool:
    """Return True iff Turn-1 ``output`` has an unclosed thought / empty patch or fails ``apply_patch`` / DSL vocab."""
    from .leak import dsl_violations

    patch = strip_fences(output, require_closed_think=require_closed_think).strip()
    if not patch:
        return True
    text = _design_of(prompt)
    if text is None:
        return False
    before = parse(text)
    try:
        after = apply_patch(before, patch)
    except (PatchError, ValueError, KeyError, IndexError):
        return True
    return bool(dsl_violations(before, after))


def needs_revision_retry(
    prompt: list[dict],
    draft: str,
    revision: str,
    *,
    require_closed_think: bool = False,
) -> bool:
    """Return True iff Turn-2 ``revision`` is empty/unclosed or fails to apply to both ``before`` and ``after1``."""
    from .leak import dsl_violations

    p2 = strip_fences(revision, require_closed_think=require_closed_think).strip()
    if not p2:
        return True
    text = _design_of(prompt)
    if text is None:
        return False
    before = parse(text)
    try:
        after2 = apply_patch(before, p2)
        if not dsl_violations(before, after2):
            return False
    except (PatchError, ValueError, KeyError, IndexError):
        pass

    p1 = strip_fences(draft, require_closed_think=require_closed_think).strip()
    if not p1:
        return True
    try:
        after1 = apply_patch(before, p1)
        after2 = apply_patch(after1, p2)
        return bool(dsl_violations(before, after2))
    except (PatchError, ValueError, KeyError, IndexError):
        return True
