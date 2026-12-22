"""System block diagram: every chip, memory, connector and data bus on the card."""

from __future__ import annotations

from board_model import Card
from style import graph_header, node, quote

TITLE = "System block diagram (baseline 16-pod card, roles not parts)"


def render(card: Card) -> str:
    lines = graph_header(TITLE)
    for block in card.blocks.values():
        if block.parent is None:
            lines.append(node(block.id, block.label, block.kind, block.note))
    for chip in card.ids("chip*"):
        lines.append(f"  subgraph {quote('cluster_' + chip)} {{")
        lines.append('    style="rounded,dashed"; color="#94a3b8"; label="";')
        lines.append(node(chip, card.block(chip).label, "chip", card.block(chip).note))
        memories = [b for b in card.blocks.values() if b.parent == chip]
        # One summary node per chip keeps 16 memories readable.
        lines.append(node(chip + ".mem", f"{len(memories)} × {memories[0].label.split()[0]}", "memory", memories[0].note))
        lines.append("  }")
    seen_memory_links: set[str] = set()
    for link in card.links:
        source, target = link.source, link.target
        if card.block(target).parent:
            target = card.block(target).parent + ".mem"
            if target in seen_memory_links:
                continue
            seen_memory_links.add(target)
        lines.append(f"  {quote(source)} -> {quote(target)} [label={quote(link.label)}, dir=both];")
    lines.append("  { rank=same; " + " ".join(quote(c) for c in card.ids("chip*")) + " }")
    lines.append("}")
    return "\n".join(lines)
