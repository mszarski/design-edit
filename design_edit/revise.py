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

_INDENTED_CHILD_RE = re.compile(r"^(\s+)([A-Za-z_]\w*)#(?:n)?(\d+)\b(.*)$")
_INSERT_LINE_RE = re.compile(
    r"^insert\s+(?:[A-Za-z_]\w*#)?#?(?:n)?(\d+)\s+(\d+)\s+([A-Za-z_]\w*)#(?:n)?(\d+)\b(.*)$"
)
_MOVE_LINE_RE = re.compile(
    r"^move\s+(?:[A-Za-z_]\w*#)?#?(?:n)?(\d+)\s+(?:[A-Za-z_]\w*#)?#?(?:n)?(\d+)\s+(\d+)\b(.*)$"
)
_TARGET_OP_RE = re.compile(r"^(set|unset|delete)\s+(?:[A-Za-z_]\w*#)?#?(?:n)?(\d+)\b(.*)$")


def normalize_patch_syntax(patch_text: str) -> str:
    """Deterministically canonicalize common syntactic slips without altering valid DSL patches.

    Repairs:
      1. Indented subtree lines beneath an ``insert`` container -> explicit ``insert <pid> <k> ...`` lines.
      2. Accidental ``<type>#nX`` or ``#nX`` target prefixes (``insert frame#n86 3 ...`` -> ``insert n86 3 ...``).
      3. Missing ``n`` prefix on numeric node IDs (``frame#108`` -> ``frame#n108``).
    """
    expanded: list[str] = []
    stack: list[tuple[int, str, int]] = []
    for raw_line in patch_text.splitlines():
        if not raw_line.strip():
            continue
        stripped = raw_line.strip()
        m_ins_top = _INSERT_LINE_RE.match(stripped) if not raw_line.startswith((" ", "\t")) else None
        if m_ins_top:
            pid, idx_s, ntype, new_num, rest = m_ins_top.groups()
            new_id = f"n{new_num}"
            expanded.append(f"insert n{pid} {idx_s} {ntype}#{new_id}{rest}")
            stack = [(0, new_id, 0)]
            continue
        m_child = _INDENTED_CHILD_RE.match(raw_line)
        if m_child and stack:
            indent_s, ctype, cnum, crest = m_child.groups()
            indent = len(indent_s.expandtabs(2))
            while len(stack) > 1 and stack[-1][0] >= indent:
                stack.pop()
            p_ind, p_id, next_k = stack[-1]
            stack[-1] = (p_ind, p_id, next_k + 1)
            cid = f"n{cnum}"
            expanded.append(f"insert {p_id} {next_k} {ctype}#{cid}{crest}")
            stack.append((indent, cid, 0))
            continue
        stack = []
        m_ins = _INSERT_LINE_RE.match(stripped)
        if m_ins:
            pid, idx_s, ntype, new_num, rest = m_ins.groups()
            expanded.append(f"insert n{pid} {idx_s} {ntype}#n{new_num}{rest}")
            continue
        m_mov = _MOVE_LINE_RE.match(stripped)
        if m_mov:
            nid, pid, idx_s, rest = m_mov.groups()
            expanded.append(f"move n{nid} n{pid} {idx_s}{rest}")
            continue
        m_top = _TARGET_OP_RE.match(stripped)
        if m_top:
            op, nid, rest = m_top.groups()
            expanded.append(f"{op} n{nid}{rest}")
            continue
        expanded.append(stripped)
    return "\n".join(expanded)


def repack_normalized_answer(raw_output: str, *, require_closed_think: bool = False) -> str:
    """Normalize the patch body inside ``raw_output`` while preserving its reasoning block."""
    raw_patch = strip_fences(raw_output, require_closed_think=require_closed_think).strip()
    if not raw_patch:
        return raw_output
    norm_patch = normalize_patch_syntax(raw_patch)
    if norm_patch == raw_patch:
        return raw_output
    return _repack_answer(raw_output, norm_patch, require_closed_think=require_closed_think)


def _text(content) -> str:
    """Message content as text (multimodal content is a list of parts; keep the text parts)."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return content


def _design_of(prompt: list[dict]) -> str | None:
    m = re.search(r"Design:\n(.*?)\n\nRequest: ", _text(prompt[-1]["content"]), re.S)
    return m.group(1) if m else None


def _ds_of(prompt: list[dict]) -> str | None:
    m = re.search(r"Design system:\n(.*?)\n\nDesign:\n", _text(prompt[-1]["content"]), re.S)
    return m.group(1) if m else None


def review_message(prompt: list[dict], output: str, *, renderer: Any = None) -> str:
    from .goal_reward import describe_changes

    text = _design_of(prompt)
    ds = " and the design system" if "Design system:" in _text(prompt[-1]["content"]) else ""
    patch = normalize_patch_syntax(strip_fences(output).strip())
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
    normalize_syntax: bool = True,
) -> str:
    """Resolve a Turn-2 ``revision`` against the original design and Turn-1 ``draft``.

    1. If ``revision`` contains no patch (or an unclosed thought block), keep ``draft``.
    2. If ``revision`` applies directly to ``before``, return ``revision`` (with normalized patch syntax).
    3. If ``revision`` fails on ``before`` (e.g. an incremental delta targeting nodes inserted into
       ``Resulting design:`` in Turn 1), try applying ``revision`` on top of ``after1 = apply_patch(before, draft)``
       and compose ``diff(before, after2)`` into a canonical complete patch relative to ``before``.
    4. If ``revision`` applies to neither ``before`` nor ``after1`` while ``draft`` applies cleanly to ``before``,
       keep ``draft`` rather than overwriting a valid patch with a ``PatchError``.
    """
    from .schema import diff, docs_equal, format_patch

    raw_p2 = strip_fences(revision, require_closed_think=require_closed_think).strip()
    p2 = normalize_patch_syntax(raw_p2) if normalize_syntax else raw_p2
    norm_draft = repack_normalized_answer(draft, require_closed_think=require_closed_think) if normalize_syntax else draft
    if not p2:
        return norm_draft
    text = _design_of(prompt)
    if text is None:
        return _repack_answer(revision, p2, require_closed_think=require_closed_think) if p2 != raw_p2 else revision
    before = parse(text)
    try:
        apply_patch(before, p2)
        return _repack_answer(revision, p2, require_closed_think=require_closed_think) if p2 != raw_p2 else revision
    except (PatchError, ValueError, KeyError, IndexError):
        pass

    raw_p1 = strip_fences(draft, require_closed_think=require_closed_think).strip()
    p1 = normalize_patch_syntax(raw_p1) if normalize_syntax else raw_p1
    if not p1:
        return _repack_answer(revision, p2, require_closed_think=require_closed_think) if p2 != raw_p2 else revision
    try:
        after1 = apply_patch(before, p1)
    except (PatchError, ValueError, KeyError, IndexError):
        return _repack_answer(revision, p2, require_closed_think=require_closed_think) if p2 != raw_p2 else revision
    try:
        after2 = apply_patch(after1, p2)
    except (PatchError, ValueError, KeyError, IndexError):
        return norm_draft
    if docs_equal(before, after2):
        return norm_draft
    composed = format_patch(diff(before, after2))
    return _repack_answer(revision, composed, require_closed_think=require_closed_think) if composed.strip() else norm_draft


def needs_sampling_retry(
    prompt: list[dict],
    output: str,
    *,
    require_closed_think: bool = False,
    normalize_syntax: bool = True,
) -> bool:
    """Return True iff Turn-1 ``output`` has an unclosed thought / empty patch or fails ``apply_patch`` / DSL vocab."""
    from .leak import dsl_violations

    raw_patch = strip_fences(output, require_closed_think=require_closed_think).strip()
    patch = normalize_patch_syntax(raw_patch) if normalize_syntax else raw_patch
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
    normalize_syntax: bool = True,
) -> bool:
    """Return True iff Turn-2 ``revision`` is empty/unclosed or fails to apply to both ``before`` and ``after1``."""
    from .leak import dsl_violations

    raw_p2 = strip_fences(revision, require_closed_think=require_closed_think).strip()
    p2 = normalize_patch_syntax(raw_p2) if normalize_syntax else raw_p2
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

    raw_p1 = strip_fences(draft, require_closed_think=require_closed_think).strip()
    p1 = normalize_patch_syntax(raw_p1) if normalize_syntax else raw_p1
    if not p1:
        return True
    try:
        after1 = apply_patch(before, p1)
        after2 = apply_patch(after1, p2)
        return bool(dsl_violations(before, after2))
    except (PatchError, ValueError, KeyError, IndexError):
        return True


def needs_cascade_escalation(
    before_text: str,
    output: str,
    *,
    ds_text: str | None = None,
    instruction: str | None = None,
    renderer: Any = None,
    require_closed_think: bool = False,
    max_think_words: int = 750,
    max_patch_ops: int = 16,
) -> tuple[bool, str]:
    """Reference-free, zero-judge verifier predicate for escalating from a fast local model to a larger cloud model.

    Escalates iff the fast model's answer:
      1. Is empty/unclosed, raises ``PatchError``, makes no change, or violates the DSL vocabulary.
      2. Introduces a new design-system lint issue or (when ``renderer`` is supplied) a 4px Chromium layout defect.
      3. Violates unanimous sibling container props (``layout``, ``gap``, ``pad``, ``radius``, ``fill``, ``stroke``,
         ``align``, ``justify``) when inserting a new ``frame`` into a container with ``>= 2`` uniform ``frame`` siblings.
      4. Leaves remaining design-system lint errors on an explicit design-system audit request.
      5. Exceeds the reasoning-trace self-doubt threshold (``max_think_words``) or patch sprawl threshold (``max_patch_ops``).
    """
    from .leak import dsl_violations
    from .rewards import lint, new_lint_issues
    from .schema import split_reasoning, walk

    th, _ = split_reasoning(output, require_closed_think=require_closed_think)
    patch = normalize_patch_syntax(strip_fences(output, require_closed_think=require_closed_think).strip())
    if not patch:
        return True, "empty_or_unclosed"
    before = parse(before_text)
    try:
        after = apply_patch(before, patch)
    except (PatchError, ValueError, KeyError, IndexError) as e:
        return True, f"patch_error:{str(e)[:60]}"
    if serialize(after) == serialize(before):
        return True, "noop"
    if dsl_violations(before, after):
        return True, "dsl_violation"
    if new_lint_issues(before, after, ds_text):
        return True, "new_lint_issue"
    if renderer is not None:
        try:
            if renderer.new_issues(before, after):
                return True, "geometry_issue"
        except Exception:  # noqa: BLE001
            pass

    # Reference-free unanimous sibling container property check on newly inserted frames
    before_ids = {n["id"] for n, _ in walk(before)}
    sib_keys = ("layout", "gap", "pad", "radius", "fill", "stroke", "align", "justify")
    for na, _ in walk(after):
        if na["type"] != "frame":
            continue
        old_frames = [c for c in na.get("children", []) if c["id"] in before_ids and c["type"] == "frame"]
        new_frames = [c for c in na.get("children", []) if c["id"] not in before_ids and c["type"] == "frame"]
        if len(old_frames) >= 2 and new_frames:
            common_kv = set(old_frames[0]["props"].items())
            for of in old_frames[1:]:
                common_kv &= set(of["props"].items())
            consensus = {k: v for k, v in common_kv if k in sib_keys}
            for nf in new_frames:
                for ck, cv in consensus.items():
                    if nf["props"].get(ck) != cv:
                        return True, "sibling_prop_mismatch"

    if instruction and ds_text:
        req_low = instruction.lower()
        if any(w in req_low for w in ("design-system", "design system", "drifted", "off-system", "on-system")):
            if lint(after, ds_text):
                return True, "audit_remaining_lint"

    if max_patch_ops > 0 and len(patch.splitlines()) >= max_patch_ops:
        return True, "patch_sprawl"
    if max_think_words > 0 and len(th.split()) >= max_think_words:
        return True, "think_uncertainty"
    return False, ""

