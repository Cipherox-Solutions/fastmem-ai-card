"""Clock block diagram: references, generators, fan-out buffers and every clock receiver."""

from __future__ import annotations

from board_model import Card
from section_diagram import render_section


def render(card: Card) -> str:
    return render_section(card, "clock")
