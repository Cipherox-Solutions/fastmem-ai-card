"""Management bus diagram: host SMBus, local I2C/PMBus segments and every device on them."""

from __future__ import annotations

import copy

from board_model import Card
from section_diagram import render_section


def render(card: Card) -> str:
    """Regulators on the PMBus come from `power.yaml`, so both diagrams list the same regulators."""
    merged = copy.deepcopy(card)
    section = merged.sections["management"]
    for rail_id, rail in card.sections["power"]["rails"].items():
        bus = rail.get("pmbus", "pmbus")  # bus id from management.yaml, or false for no telemetry
        if bus:
            section["blocks"].append({"id": rail_id, "label": rail["label"], "kind": "power", "note": f"{rail['text']}, addr TBD"})
            section["links"].append([bus, rail_id, "", "bus"])
    return render_section(merged, "management")
