"""Power-off sequence: the power-on steps reversed (see `card/sequence.yaml` for the exceptions)."""

from __future__ import annotations

from board_model import Card
from diagrams.power_on import wave_json

FORMAT = "wavedrom"


def render(card: Card) -> str:
    sequence = card.sections["sequence"]
    skipped = set(sequence["off_first"]) | set(sequence["always_on"])
    reversed_steps = [[s for s in step if s not in skipped] for step in reversed(sequence["steps"])]
    steps = [sequence["off_first"], *(step for step in reversed_steps if step)]
    return wave_json(card, "Power-off sequence", steps, rising=False)
