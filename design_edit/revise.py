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
