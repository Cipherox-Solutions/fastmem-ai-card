"""Power block diagram: inputs, protection, one regulator per role, and the power budget."""

from __future__ import annotations

from typing import Any

from board_model import Card
from style import FILL, graph_header, quote

TITLE = "Power block diagram (16-pod card at target load; roles not parts, estimates)"


def render(card: Card) -> str:
    power = card.sections["power"]
    inputs, rails = power["inputs"], power["rails"]
    input_w = _check_budget(power)

    lines = graph_header(TITLE, rankdir="LR")
    for input_id, spec in inputs.items():
        card.block(spec["block"])
        limit = f"limit {spec['limit_w']:g} W" if spec["limit_w"] is not None else "limit unconfirmed (CEM)"
        lines.append(_node(input_id, spec["label"], "connector", [f"{input_w[input_id]:.1f} W used · {limit}"]))
    for protection_id, spec in power["protection"].items():
        lines.append(_node(protection_id, spec["label"], "management", [spec["note"]]))
    for rail_id, rail in rails.items():
        amps = rail["watts"] / rail["volts"]
        detail = [f"{rail['text']} · {rail['watts']:.1f} W · ~{amps:.1f} A"]
        if rail["loads"]:
            detail.append("loads: " + _loads(card, rail["loads"]))
        if "note" in rail:
            detail.append(rail["note"])
        lines.append(_node(rail_id, rail["label"], "power", detail))

    for input_id, spec in inputs.items():
        if "protection" in spec:
            lines.append(f"  {quote(input_id)} -> {quote(spec['protection'])};")
    for rail_id, rail in rails.items():
        spec = inputs[rail["input"]]
        lines.append(f"  {quote(spec.get('protection', rail['input']))} -> {quote(rail_id)}"
                     f" [label={quote(spec['label'].removeprefix('Slot ').removeprefix('8-pin '))}];")
    lines.append(_budget_node(power, input_w))
    lines.append("}")
    return "\n".join(lines)


def _check_budget(power: dict[str, Any]) -> dict[str, float]:
    """Input power per connector. Fails when the budget drifts or a connector is over its limit."""
    input_w = dict.fromkeys(power["inputs"], 0.0)
    for rail in power["rails"].values():
        input_w[rail["input"]] += rail["watts"] / power["efficiency"]
    for input_id, watts in input_w.items():
        limit = power["inputs"][input_id]["limit_w"]
        if limit is not None and watts > limit:
            raise ValueError(f"input {input_id}: {watts:.1f} W is over its {limit} W limit")
    total = sum(input_w.values())
    if abs(total - power["budget_w"]) > power["tolerance_w"]:
        raise ValueError(f"rails need {total:.1f} W, budget is {power['budget_w']} W")
    return input_w


def _loads(card: Card, patterns: list[str]) -> str:
    names = []
    for pattern in patterns:
        found = card.ids(pattern)
        if pattern == "chip*":
            names.append(f"{len(found)} compute chips")
        elif pattern == "dram*":
            names.append(f"{len(found)} × LPDDR5X")
        else:
            names.extend(found)
    return ", ".join(names)


def _node(node_id: str, label: str, kind: str, detail: list[str]) -> str:
    fill, stroke = FILL[kind]
    small = "".join(f'<BR/><FONT POINT-SIZE="10" COLOR="#475569">{_html(d)}</FONT>' for d in detail)
    return f"  {quote(node_id)} [label=<<B>{_html(label)}</B>{small}>, fillcolor={quote(fill)}, color={quote(stroke)}];"


def _budget_node(power: dict[str, Any], input_w: dict[str, float]) -> str:
    load = sum(r["watts"] for r in power["rails"].values())
    total = sum(input_w.values())
    slot = total - input_w["aux12"]
    rows = [
        ("Loads (regulator outputs)", load),
        (f"Regulator loss ({power['efficiency']:.0%} efficient)", total - load),
        ("Card total", total),
        ("from the slot (max 75 W)", slot),
        ("from the 8-pin (max 150 W)", input_w["aux12"]),
    ]
    cells = "".join(f'<TR><TD ALIGN="LEFT">{_html(n)}</TD><TD ALIGN="RIGHT">{w:.1f} W</TD></TR>' for n, w in rows)
    table = f'<TABLE BORDER="0" CELLSPACING="2"><TR><TD COLSPAN="2"><B>Power budget</B></TD></TR>{cells}</TABLE>'
    return f'  budget [label=<{table}>, fillcolor="#ffffff", color="#475569"];'


def _html(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
