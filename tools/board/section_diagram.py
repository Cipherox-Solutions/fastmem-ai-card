"""Draw a `card/<name>.yaml` made of `use`, `blocks`, `groups` and `links` as a Graphviz block diagram."""

from __future__ import annotations

from typing import Any

from board_model import KINDS, Card
from style import graph_header, node, quote

EDGE_STYLES = {
    "signal": "",
    "control": "style=dashed",
    "bus": "dir=none, penwidth=1.6",
    "return": "style=dashed, constraint=false",
    "two_way": "dir=both, arrowtail=odot",
}
MEMORY_SUMMARY = "mem*"


def render_section(card: Card, name: str) -> str:
    """Draw `card/<name>.yaml`.

    `use` lists shared blocks with a note for this diagram, `blocks` adds local ones, and each link is
    `[source, target, label, style]`; `row` optionally orders blocks left to right. `chip*` expands to every compute chip and `mem*` to each chip's
    memory summary node; a `chip*` -> `mem*` link pairs each chip with its own memories.
    """
    data = card.sections[name]
    nodes: dict[str, str] = {}

    def add(node_id: str, label: str, kind: str, note: str) -> None:
        if node_id in nodes:
            raise ValueError(f"{name}.yaml: duplicate node {node_id!r}")
        if kind not in KINDS:
            raise ValueError(f"{name}.yaml: {node_id}: kind {kind!r} is not one of {KINDS}")
        nodes[node_id] = node(node_id, label, kind, note)

    def expand(ref: str) -> list[str]:
        if ref == MEMORY_SUMMARY:
            ids = [f"{chip}.mem" for chip in card.ids("chip*")]
        elif ref.endswith("*"):
            ids = card.ids(ref)
        else:
            ids = [ref]
        for node_id in ids:
            if node_id not in nodes:
                raise KeyError(f"{name}.yaml: {node_id!r} is neither in `use` nor in `blocks`")
        return ids

    for ref, note in data["use"].items():
        if ref == MEMORY_SUMMARY:
            for chip in card.ids("chip*"):
                memories = [b for b in card.blocks.values() if b.parent == chip]
                add(f"{chip}.mem", f"{len(memories)} × {memories[0].label.split()[0]}", "memory", note)
        else:
            for block_id in card.ids(ref):
                block = card.block(block_id)
                add(block_id, block.label, block.kind, note)
    for raw in data.get("blocks", []):
        add(raw["id"], raw["label"], raw["kind"], raw.get("note", ""))

    lines = graph_header(data["title"], data.get("rankdir", "TB"))
    lines.extend(nodes.values())
    for index, group in enumerate(data.get("groups", [])):
        lines.append(f"  subgraph cluster_{index} {{")
        lines.append(f'    style="rounded,dashed"; color="#94a3b8"; fontsize=12; label={quote(group["label"])};')
        lines.extend(f"    {quote(node_id)};" for ref in group["nodes"] for node_id in expand(ref))
        lines.append("  }")
    for source, target, label, *style in data["links"]:
        style_name = style[0] if style else "signal"
        sources, targets = expand(source), expand(target)
        if target == MEMORY_SUMMARY and source.endswith("*"):
            pairs = list(zip(sources, targets, strict=True))
        else:
            pairs = [(s, t) for s in sources for t in targets]
        for i, (s, t) in enumerate(pairs):
            attrs = [EDGE_STYLES[style_name]] if EDGE_STYLES[style_name] else []
            # A fanned-out link is labelled once to keep the sheet readable.
            if label and i == 0:
                attrs.append(f"label={quote(label)}")
            lines.append(f"  {quote(s)} -> {quote(t)} [{', '.join(attrs)}];")
    if "row" in data:
        # Invisible edges keep numbered blocks in order, left to right.
        row = [quote(node_id) for ref in data["row"] for node_id in expand(ref)]
        lines.append(f"  {{ rank=same; {' -> '.join(row)} [style=invis]; }}")
    lines.append("}")
    return "\n".join(lines)
