"""Reset block diagram: PERST#, supervisors, the management MCU as reset owner, per-chip resets."""

from __future__ import annotations

from board_model import Card
from section_diagram import render_section


def render(card: Card) -> str:
    return render_section(card, "reset")
