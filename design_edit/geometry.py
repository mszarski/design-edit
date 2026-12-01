"""Deterministic layout validators from real rendered geometry (Playwright + Chromium).

The lint in rewards.py checks values (contrast, spacing scale). This module renders the design and
checks what designers actually see go wrong: elements clipped by their container, siblings
overlapping, text overflowing its box, content pushed off the page.

    with Renderer() as r:
        issues = r.issues(doc)              # set of strings like "clip:n12", "overlap:n4|n5"
        new = r.new_issues(before, after)   # issues the edit introduced
        png = r.screenshot(doc)             # bytes, for a visual judge
"""

from __future__ import annotations

import glob
import os

from .render import to_html
from .schema import Node

_JS_BOXES = """() => {
  const out = {};
  for (const el of document.querySelectorAll('[data-id]')) {
    const r = el.getBoundingClientRect();
    const p = el.parentElement && el.parentElement.closest('[data-id]');
    out[el.dataset.id] = {x: r.x, y: r.y, w: r.width, h: r.height,
      sw: el.scrollWidth, cw: el.clientWidth, sh: el.scrollHeight, ch: el.clientHeight,
      parent: p ? p.dataset.id : null, abs: getComputedStyle(el).position === 'absolute',
      text: el.childElementCount === 0 && el.textContent.trim().length > 0};
  }
  return out;
}"""

TOL = 4.0  # px: overflows under ~4px are invisible and mostly inherited from the screens themselves (e.g. a 1px stroke)


def _chromium() -> str | None:
    if os.environ.get("CHROMIUM_PATH"):
        return os.environ["CHROMIUM_PATH"]
    hits = sorted(glob.glob("/opt/pw-browsers/chromium-*/chrome-linux64/chrome"))
    return hits[-1] if hits else None


def _px(v: float) -> str:
    return f"{int(round(v))}px" if abs(v - round(v)) < 0.05 else f"{v:.1f}px"


def format_issue_details(doc: Node, boxes: dict, issues: set[str]) -> list[str]:
    """Format rendered geometry issues with exact pixel dimensions and overflow deltas."""
    from .schema import index_nodes

    if not issues:
        return []
    idx = index_nodes(doc)

    def label(nid: str) -> str:
        if nid in idx:
            n = idx[nid][0]
            return f'{nid} "{n["props"].get("name", n["type"])}"'
        return nid

    root = boxes.get(doc["id"])
    lines: list[str] = []
    for iss in sorted(issues):
        if ":" not in iss:
            lines.append(iss)
            continue
        kind, target = iss.split(":", 1)
        if kind == "clip":
            r = boxes.get(target)
            p = boxes.get(r["parent"]) if (r and r.get("parent")) else None
            if r and p:
                sides = []
                if p["x"] - r["x"] > TOL:
                    sides.append(f"left by {_px(p['x'] - r['x'])}")
                if p["y"] - r["y"] > TOL:
                    sides.append(f"top by {_px(p['y'] - r['y'])}")
                if (r["x"] + r["w"]) - (p["x"] + p["w"]) > TOL:
                    sides.append(f"right by {_px((r['x'] + r['w']) - (p['x'] + p['w']))}")
                if (r["y"] + r["h"]) - (p["y"] + p["h"]) > TOL:
                    sides.append(f"bottom by {_px((r['y'] + r['h']) - (p['y'] + p['h']))}")
                where = ", ".join(sides) if sides else "parent bounds"
                lines.append(
                    f"{iss} ({label(target)} [w={_px(r['w'])}, h={_px(r['h'])}] overflows parent "
                    f"{label(r['parent'])} [w={_px(p['w'])}, h={_px(p['h'])}] on {where})"
                )
            else:
                lines.append(iss)
        elif kind == "text_overflow":
            r = boxes.get(target)
            if r and "sw" in r and "cw" in r:
                lines.append(
                    f"{iss} ({label(target)} text scrollWidth={_px(r['sw'])} exceeds box width={_px(r['cw'])} "
                    f"by {_px(r['sw'] - r['cw'])})"
                )
            else:
                lines.append(iss)
        elif kind == "offscreen":
            r = boxes.get(target)
            if r and root:
                sides = []
                if root["x"] - r["x"] > TOL:
                    sides.append(f"left by {_px(root['x'] - r['x'])}")
                if (r["x"] + r["w"]) - (root["x"] + root["w"]) > TOL:
                    sides.append(f"right by {_px((r['x'] + r['w']) - (root['x'] + root['w']))}")
                where = ", ".join(sides) if sides else "viewport bounds"
                lines.append(
                    f"{iss} ({label(target)} [x={_px(r['x'])}, w={_px(r['w'])}] extends past root "
                    f"{label(doc['id'])} [w={_px(root['w'])}] on {where})"
                )
            else:
                lines.append(iss)
        elif kind == "overlap" and "|" in target:
            a, c = target.split("|", 1)
            A, C = boxes.get(a), boxes.get(c)
            if A and C:
                ix = min(A["x"] + A["w"], C["x"] + C["w"]) - max(A["x"], C["x"])
                iy = min(A["y"] + A["h"], C["y"] + C["h"]) - max(A["y"], C["y"])
                lines.append(
                    f"{iss} (siblings {label(a)} [x={_px(A['x'])}..{_px(A['x'] + A['w'])}, "
                    f"y={_px(A['y'])}..{_px(A['y'] + A['h'])}] and {label(c)} "
                    f"[x={_px(C['x'])}..{_px(C['x'] + C['w'])}, y={_px(C['y'])}..{_px(C['y'] + C['h'])}] "
                    f"overlap by {_px(ix)} x {_px(iy)})"
                )
            else:
                lines.append(iss)
        else:
            lines.append(iss)
    return lines


class Renderer:
    def __init__(self, width: int = 1280, recycle_every: int = 250, cache_size: int = 512) -> None:
        from collections import OrderedDict

        self.width = width
        self.recycle_every = recycle_every
        self.cache_size = cache_size
        self._calls = 0
        self._issues_cache: OrderedDict[str, set[str]] = OrderedDict()
        self._boxes_cache: OrderedDict[str, dict] = OrderedDict()
        self._pw = self._browser = self._page = None

    def __enter__(self) -> "Renderer":
        from playwright.sync_api import sync_playwright

        self._pw = sync_playwright().start()
        exe = _chromium()
        self._browser = self._pw.chromium.launch(**({"executable_path": exe} if exe else {}),
                                                 args=["--no-sandbox", "--disable-dev-shm-usage"])
        self._page = self._browser.new_page(viewport={"width": self.width, "height": 900})
        return self

    def __exit__(self, *exc) -> None:
        if self._browser:
            self._browser.close()
        if self._pw:
            self._pw.stop()

    def _recycle_if_needed(self) -> None:
        self._calls += 1
        if self.recycle_every > 0 and self._calls % self.recycle_every == 0 and self._browser is not None:
            if self._page is not None:
                self._page.close()
            self._page = self._browser.new_page(viewport={"width": self.width, "height": 900})

    def boxes(self, doc: Node) -> dict:
        self._recycle_if_needed()
        self._page.set_content(to_html(doc))
        return self._page.evaluate(_JS_BOXES)

    def issues(self, doc: Node) -> set[str]:
        from .schema import serialize

        key = serialize(doc)
        if key in self._issues_cache:
            self._issues_cache.move_to_end(key)
            if key in self._boxes_cache:
                self._boxes_cache.move_to_end(key)
            return set(self._issues_cache[key])
        b = self.boxes(doc)
        root = b.get(doc["id"])
        out: set[str] = set()
        kids: dict[str | None, list[str]] = {}
        for nid, r in b.items():
            kids.setdefault(r["parent"], []).append(nid)
            if r["w"] <= 0 or r["h"] <= 0:
                continue
            p = b.get(r["parent"]) if r["parent"] else None
            if p and (r["x"] < p["x"] - TOL or r["y"] < p["y"] - TOL or
                      r["x"] + r["w"] > p["x"] + p["w"] + TOL or r["y"] + r["h"] > p["y"] + p["h"] + TOL):
                out.add(f"clip:{nid}")
            if r["text"] and (r["sw"] > r["cw"] + TOL and r["cw"] > 0):
                out.add(f"text_overflow:{nid}")
            if root and nid != doc["id"] and (r["x"] + r["w"] > root["x"] + root["w"] + TOL or r["x"] < root["x"] - TOL):
                out.add(f"offscreen:{nid}")
        for sibs in kids.values():
            vis = [s for s in sibs if b[s]["w"] > 0 and b[s]["h"] > 0]
            for i, a in enumerate(vis):
                for c in vis[i + 1:]:
                    A, C = b[a], b[c]
                    ix = min(A["x"] + A["w"], C["x"] + C["w"]) - max(A["x"], C["x"])
                    iy = min(A["y"] + A["h"], C["y"] + C["h"]) - max(A["y"], C["y"])
                    if ix > TOL and iy > TOL:
                        out.add(f"overlap:{min(a, c)}|{max(a, c)}")
        if self.cache_size > 0:
            self._issues_cache[key] = set(out)
            self._boxes_cache[key] = b
            if len(self._issues_cache) > self.cache_size:
                self._issues_cache.popitem(last=False)
            if len(self._boxes_cache) > self.cache_size:
                self._boxes_cache.popitem(last=False)
        return out

    def new_issues(self, before: Node, after: Node) -> set[str]:
        return self.issues(after) - self.issues(before)

    def describe_new_issues(self, before: Node, after: Node) -> list[str]:
        """Plain-English pixel diagnostics for layout defects introduced between ``before`` and ``after``."""
        from .schema import serialize

        new = self.new_issues(before, after)
        if not new:
            return []
        key = serialize(after)
        b = self._boxes_cache.get(key)
        if b is None:
            b = self.boxes(after)
        return format_issue_details(after, b, new)

    def crop(self, doc: Node, node_id: str, scale: int = 2) -> bytes | None:
        """Close-up of one node (and its subtree) at ``scale``x, for judging subtle changes."""
        if not hasattr(self, "_zoom"):
            ctx = self._browser.new_context(viewport={"width": self.width, "height": 900}, device_scale_factor=scale)
            self._zoom = ctx.new_page()
        self._zoom.set_content(to_html(doc))
        el = self._zoom.query_selector(f'[data-id="{node_id}"]')
        if el is None:
            return None
        box = el.bounding_box()
        if not box or box["width"] < 1 or box["height"] < 1:
            return None
        return el.screenshot(type="png")

    def screenshot(self, doc: Node) -> bytes:
        self._page.set_content(to_html(doc))
        el = self._page.query_selector(f'[data-id="{doc["id"]}"]')
        return (el or self._page).screenshot(type="png")

    def diff_screenshot(self, before: Node, after: Node) -> bytes:
        """Side-by-side BEFORE | AFTER PNG with ``#id`` overlays on changed nodes and their siblings."""
        from .render import to_diff_html

        if not hasattr(self, "_diff_page"):
            ctx = self._browser.new_context(viewport={"width": max(2600, self.width * 2 + 80), "height": 1000})
            self._diff_page = ctx.new_page()
        self._diff_page.set_content(to_diff_html(before, after))
        el = self._diff_page.query_selector("#diff-root")
        return (el or self._diff_page).screenshot(type="png")
