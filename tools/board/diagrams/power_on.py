"""Power-on sequence: order only, one column per step of `card/sequence.yaml`."""

from __future__ import annotations

import json
from typing import Any

from board_model import Card

FORMAT = "wavedrom"


def render(card: Card) -> str:
    return wave_json(card, "Power-on sequence", card.sections["sequence"]["steps"], rising=True)


def wave_json(card: Card, title: str, steps: list[list[str]], rising: bool) -> str:
    """One WaveDrom lane per signal; it changes level in the step that names it."""
    sequence = card.sections["sequence"]
    _check(card, sequence)
    step_of = {signal: n for n, step in enumerate(steps, start=1) for signal in step}
    before, after = ("0", "1") if rising else ("1", "0")
    columns = len(steps) + 2

    def wave(signal_id: str) -> str:
        if signal_id not in step_of:
            return "1" + "." * (columns - 1)
        at = step_of[signal_id]
        return before + "." * (at - 1) + after + "." * (columns - at - 1)

    groups = [
        [group["name"], *({"name": s["name"], "wave": wave(s["id"])} for s in group["signals"])]
        for group in sequence["groups"]
    ]
    return json.dumps({
        "signal": groups,
        "head": {"text": f"{title}: order only, timings per datasheet, TBD", "tick": 0},
        "foot": {"text": "columns are steps, not time · roles, not parts"},
        "config": {"hscale": 1},
    }, indent=1, ensure_ascii=False)


def _check(card: Card, sequence: dict[str, Any]) -> None:
    signals = [s for group in sequence["groups"] for s in group["signals"]]
    ids = [s["id"] for s in signals]
    stepped = [i for step in sequence["steps"] for i in step]
    if sorted(ids) != sorted(stepped) or len(set(ids)) != len(ids):
        raise ValueError(f"sequence.yaml: signals and steps differ: {set(ids) ^ set(stepped)}")
    unknown = set(sequence["off_first"] + sequence["always_on"]) - set(ids)
    if unknown:
        raise ValueError(f"sequence.yaml: unknown signals {unknown}")
    # board_model.load() checks every power rail appears once in the order.
