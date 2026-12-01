"""Render a design to HTML/PNG, for eyeballing data and for vision-model judges."""

from __future__ import annotations

import html

from .schema import Node

_JUSTIFY = {"start": "flex-start", "end": "flex-end", "center": "center", "between": "space-between"}
_ALIGN = {"start": "flex-start", "end": "flex-end", "center": "center", "stretch": "stretch"}


def _style(node: Node) -> str:
    p = node["props"]
    s: list[str] = ["box-sizing:border-box"]
    if node["type"] == "frame":
        layout = p.get("layout")
        if layout in ("row", "col"):
            s += ["display:flex", f"flex-direction:{'row' if layout == 'row' else 'column'}"]
            if "gap" in p:
                s.append(f"gap:{p['gap']}px")
            if "justify" in p:
                s.append(f"justify-content:{_JUSTIFY.get(p['justify'], p['justify'])}")
            s.append(f"align-items:{_ALIGN.get(p.get('align', 'stretch'), 'stretch')}")
        else:
            s.append("position:relative")
        if "pad" in p:
            s.append(f"padding:{p['pad']}px")
    if node["type"] == "text":
        s += [f"font-size:{p.get('size', 14)}px", f"font-weight:{p.get('weight', 400)}",
              f"color:{p.get('color', '#111827')}", "line-height:1.35"]
    if "x" in p or "y" in p:
        s += ["position:absolute", f"left:{p.get('x', 0)}px", f"top:{p.get('y', 0)}px"]
    for key, css in (("w", "width"), ("h", "height")):
        if key in p:
            s.append(f"{css}:{p[key]}px")
            s.append(f"flex-shrink:0")  # fixed sizes are fixed, as in Figma: overflow is visible, not hidden
    if "fill" in p and node["type"] != "text":
        s.append(f"background:{p['fill']}")
    if "stroke" in p:
        s.append(f"border:1px solid {p['stroke']}")
    if "radius" in p:
        s.append(f"border-radius:{p['radius']}px")
    if "opacity" in p:
        s.append(f"opacity:{p['opacity']}")
    return ";".join(s)


def to_html_fragment(node: Node) -> str:
    inner = html.escape(str(node["props"].get("text", ""))) if node["type"] == "text" else ""
    inner += "".join(to_html_fragment(c) for c in node["children"])
    title = html.escape(f"{node['id']} {node['props'].get('name', '')}")
    return f'<div data-id="{node["id"]}" title="{title}" style="{_style(node)}">{inner}</div>'


def to_html(node: Node) -> str:
    return ("<!doctype html><html><head><meta charset='utf-8'><style>body{margin:0;font-family:"
            "Inter,system-ui,sans-serif}</style></head><body>" + to_html_fragment(node) + "</body></html>")


def diff_highlight_ids(before: Node, after: Node) -> tuple[set[str], set[str], set[str]]:
    """Return ``(changed_after_ids, deleted_before_ids, sibling_after_ids)`` for visual diff overlays.

    Highlights only nodes whose own properties/parent changed, newly inserted nodes, deleted nodes, and immediate
    siblings inside small containers (``<= 12`` children) so missed instances in repeated rows/cards carry ``#id``
    badges without cluttering unrelated regions of large screens."""
    from .schema import index_nodes

    b_idx, a_idx = index_nodes(before), index_nodes(after)
    deleted_before = set(b_idx) - set(a_idx)
    inserted_after = set(a_idx) - set(b_idx)
    changed_after = set(inserted_after)
    for nid in set(a_idx) & set(b_idx):
        bn, bp = b_idx[nid]
        an, ap = a_idx[nid]
        if bn["props"] != an["props"] or ((bp["id"] if bp else None) != (ap["id"] if ap else None)):
            changed_after.add(nid)
    siblings_after: set[str] = set()
    for nid in list(changed_after):
        parent = a_idx[nid][1] if nid in a_idx else None
        if parent is not None and 2 <= len(parent["children"]) <= 12:
            for c in parent["children"]:
                if c["id"] not in changed_after:
                    siblings_after.add(c["id"])
    return changed_after, deleted_before, siblings_after


def to_diff_html(before: Node, after: Node) -> str:
    """Side-by-side BEFORE | AFTER HTML with floating ``#id`` overlays that do not alter Flexbox layout."""
    import json

    changed_after, deleted_before, siblings_after = diff_highlight_ids(before, after)
    before_targets = sorted((changed_after & {n for n in _all_ids(before)}) | deleted_before)
    spec = json.dumps({
        "before_changed": sorted(changed_after & _all_ids(before)),
        "before_deleted": sorted(deleted_before),
        "after_changed": sorted(changed_after),
        "after_siblings": sorted(siblings_after),
        "before_any": before_targets,
    })
    script = f"""<script>
(() => {{
  const S = {spec};
  function annotate(panelId, groups) {{
    const host = document.getElementById(panelId);
    const layer = host.querySelector('.ov-layer');
    const hr = host.getBoundingClientRect();
    for (const [ids, color, dashed] of groups) {{
      for (const id of ids) {{
        const el = host.querySelector(`[data-id="${{id}}"]`);
        if (!el) continue;
        const r = el.getBoundingClientRect();
        if (r.width < 1 || r.height < 1) continue;
        const box = document.createElement('div');
        box.style.cssText = `position:absolute;left:${{r.left - hr.left}}px;top:${{r.top - hr.top}}px;` +
          `width:${{r.width}}px;height:${{r.height}}px;box-sizing:border-box;pointer-events:none;` +
          `border:2px ${{dashed ? 'dashed' : 'solid'}} ${{color}};border-radius:3px;`;
        const tag = document.createElement('div');
        tag.textContent = '#' + id;
        const alignRight = (r.left - hr.left) > hr.width * 0.55;
        tag.style.cssText = `position:absolute;${{alignRight ? 'right:0' : 'left:0'}};top:-14px;background:${{color}};color:#fff;` +
          `font:700 10px/12px ui-monospace,monospace;padding:1px 4px;border-radius:3px;white-space:nowrap;`;
        box.appendChild(tag);
        layer.appendChild(box);
      }}
    }}
  }}
  annotate('panel-before', [[S.before_changed, '#4F46E5', true], [S.before_deleted, '#DC2626', true]]);
  annotate('panel-after', [[S.after_siblings, '#64748B', true], [S.after_changed, '#16A34A', false]]);
}})();
</script>"""
    return (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        "body{margin:0;background:#0F172A;font-family:Inter,system-ui,sans-serif}"
        ".wrap{display:inline-flex;gap:16px;padding:14px;align-items:flex-start}"
        ".col{display:flex;flex-direction:column;gap:6px}"
        ".hdr{color:#F8FAFC;font:600 13px/18px Inter,system-ui,sans-serif;letter-spacing:0.02em}"
        ".stage{position:relative;background:#FFFFFF;overflow:visible}"
        ".ov-layer{position:absolute;inset:0;pointer-events:none;overflow:visible}"
        "</style></head><body><div class='wrap' id='diff-root'>"
        "<div class='col'><div class='hdr'>BEFORE (Original — keep unrequested elements unchanged)</div>"
        f"<div class='stage' id='panel-before'>{to_html_fragment(before)}<div class='ov-layer'></div></div></div>"
        "<div class='col'><div class='hdr'>AFTER (Your patch — green=#changed, dashed=#sibling)</div>"
        f"<div class='stage' id='panel-after'>{to_html_fragment(after)}<div class='ov-layer'></div></div></div>"
        f"</div>{script}</body></html>"
    )


def _all_ids(node: Node) -> set[str]:
    out = {node["id"]}
    for c in node["children"]:
        out |= _all_ids(c)
    return out


def screenshot(node: Node, path: str, width: int = 1280) -> str:
    """Render to PNG with Playwright (optional dependency)."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": width, "height": 800})
        page.set_content(to_html(node))
        page.screenshot(path=path, full_page=True)
        browser.close()
    return path
