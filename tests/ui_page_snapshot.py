"""Structure snapshot of a window page, used to prove page extraction changed nothing.

Records, for every widget under a page: class, objectName, accessible name and
description, visible text / placeholder / tooltip, focus policy, hidden and
enabled flags; which window attributes point at it; and its i18n bindings.
"""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

PAGE_KEYS = ("memory", "media", "browser", "teams", "core")


def _text_of(w: QWidget) -> dict:
    out = {}
    for prop in ("text", "placeholderText", "title", "toolTip"):
        fn = getattr(w, prop, None)
        if callable(fn):
            try:
                val = fn()
            except TypeError:
                continue
            if isinstance(val, str) and val:
                out[prop] = val
    return out


def snapshot_page(window, key: str) -> list[dict]:
    root = window.panels[key]
    widgets = [root] + root.findChildren(QWidget)
    index = {id(w): i for i, w in enumerate(widgets)}
    attrs: dict[int, list[str]] = {}
    for name, value in vars(window).items():
        targets = list(value.values()) if isinstance(value, dict) else [value]
        for target in targets:
            if id(target) in index:
                attrs.setdefault(index[id(target)], []).append(name)
    binds: dict[int, list[list[str]]] = {}
    for widget, bkey, prop in getattr(window, "_i18n", []):
        if id(widget) in index:
            binds.setdefault(index[id(widget)], []).append([bkey, prop])
    rows = []
    for i, w in enumerate(widgets):
        rows.append(
            {
                "i": i,
                "class": type(w).__name__,
                "object": w.objectName(),
                "name": w.accessibleName(),
                "desc": w.accessibleDescription(),
                "focus": int(w.focusPolicy().value),
                "hidden": w.isHidden(),
                "enabled": w.isEnabled(),
                "texts": _text_of(w),
                "attrs": sorted(attrs.get(i, [])),
                "binds": sorted(binds.get(i, [])),
            }
        )
    return rows


def snapshot_all(window) -> dict:
    return {key: snapshot_page(window, key) for key in PAGE_KEYS}
