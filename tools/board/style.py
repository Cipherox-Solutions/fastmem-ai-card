"""Shared look for every board diagram: one colour per block kind, one font, Graphviz defaults."""

from __future__ import annotations

FILL = {
    "connector": ("#f1f5f9", "#475569"),
    "chip": ("#e0e7ff", "#6366f1"),
    "memory": ("#dcfce7", "#16a34a"),
    "management": ("#fef9c3", "#ca8a04"),
    "power": ("#fee2e2", "#dc2626"),
    "clock": ("#e0f2fe", "#0284c7"),
    "reset": ("#fae8ff", "#c026d3"),
    "sensor": ("#ffedd5", "#ea580c"),
}
FONT = "Segoe UI, Arial, sans-serif"


def quote(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def graph_header(title: str, rankdir: str = "TB") -> list[str]:
    return [
        "digraph card {",
        f'  graph [rankdir={rankdir}, label={quote(title)}, labelloc=t, fontsize=20, fontname={quote(FONT)}, '
        'pad=0.3, nodesep=0.35, ranksep=0.55, bgcolor="#ffffff"];',
        f'  node [shape=box, style="rounded,filled", penwidth=1.6, fontsize=12, fontname={quote(FONT)}, margin="0.15,0.08"];',
        f'  edge [color="#475569", fontsize=10, fontcolor="#334155", fontname={quote(FONT)}, arrowsize=0.7];',
    ]


def node(node_id: str, label: str, kind: str, note: str = "") -> str:
    fill, stroke = FILL[kind]
    html = f"<B>{_html(label)}</B>" + (f'<BR/><FONT POINT-SIZE="10" COLOR="#64748b">{_html(note)}</FONT>' if note else "")
    return f"  {quote(node_id)} [label=<{html}>, fillcolor={quote(fill)}, color={quote(stroke)}];"


def _html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
