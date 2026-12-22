"""Load the card description in `card/*.yaml` and expand repeated blocks.

Every diagram reads the same model, so all diagrams describe one card.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

CARD_DIR = Path(__file__).parent / "card"
KINDS = ("connector", "chip", "memory", "management", "power", "clock", "reset", "sensor")


@dataclass(frozen=True)
class Block:
    id: str
    label: str
    kind: str
    note: str = ""
    parent: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"block {self.id}: kind {self.kind!r} is not one of {KINDS}")


@dataclass(frozen=True)
class Link:
    source: str
    target: str
    label: str


@dataclass
class Card:
    blocks: dict[str, Block] = field(default_factory=dict)
    links: list[Link] = field(default_factory=list)
    sections: dict[str, Any] = field(default_factory=dict)

    def block(self, block_id: str) -> Block:
        if block_id not in self.blocks:
            raise KeyError(f"unknown block {block_id!r}; known: {sorted(self.blocks)}")
        return self.blocks[block_id]

    def ids(self, pattern: str) -> list[str]:
        """`chip*` matches every expanded instance of `chip`; a plain id matches itself."""
        if pattern.endswith("*"):
            stem = pattern[:-1]
            found = [i for i in self.blocks if i.split(".")[-1].rstrip("0123456789") == stem]
            if not found:
                raise KeyError(f"pattern {pattern!r} matches no block")
            return found
        self.block(pattern)
        return [pattern]


def _expand(raw: dict[str, Any], parents: list[Block]) -> list[Block]:
    count = int(raw.get("count", 1))
    blocks = []
    for parent in parents:
        for n in range(count):
            suffix = str(n) if "count" in raw else ""
            block_id = f"{parent.id}.{raw['id']}{suffix}" if parent.id else f"{raw['id']}{suffix}"
            blocks.append(Block(block_id, raw["label"].format(n=n), raw["kind"], raw.get("note", ""), parent.id or None))
    return blocks


def load(card_dir: Path = CARD_DIR) -> Card:
    card = Card()
    blocks_file = yaml.safe_load((card_dir / "blocks.yaml").read_text(encoding="utf-8"))
    root = Block("", "card", "chip")
    for raw in blocks_file["blocks"]:
        parents = [root] if "per" not in raw else [card.block(i) for i in card.ids(raw["per"] + "*")]
        for block in _expand(raw, parents):
            if block.id in card.blocks:
                raise ValueError(f"duplicate block id {block.id!r}")
            card.blocks[block.id] = block
    for source, target, label in blocks_file["links"]:
        card.links.extend(_pair_links(card, source, target, label))
    for path in sorted(card_dir.glob("*.yaml")):
        if path.name != "blocks.yaml":
            card.sections[path.stem] = yaml.safe_load(path.read_text(encoding="utf-8"))
    _check(card)
    return card


def _check(card: Card) -> None:
    """One definition per block, and every power rail in the power-on order: the diagrams must describe one card."""
    owner: dict[str, str] = {block_id: "blocks" for block_id in card.blocks}
    for name, section in card.sections.items():
        for raw in section.get("blocks", []) if isinstance(section, dict) else []:
            if raw["id"] in owner:
                raise ValueError(f"block {raw['id']!r} is defined in both {owner[raw['id']]}.yaml and {name}.yaml")
            owner[raw["id"]] = name
    if "power" in card.sections and "sequence" in card.sections:
        rails = set(card.sections["power"]["rails"])
        sequenced = [s["rail"] for g in card.sections["sequence"]["groups"] for s in g["signals"] if "rail" in s]
        missing, repeated = rails - set(sequenced), {r for r in sequenced if sequenced.count(r) > 1}
        if missing or repeated:
            raise ValueError(f"power-on order: rails missing {sorted(missing)}, repeated {sorted(repeated)}")


def _pair_links(card: Card, source: str, target: str, label: str) -> list[Link]:
    sources, targets = card.ids(source), card.ids(target)
    if source.endswith("*") and target.endswith("*"):
        # chip* -> dram*: each memory joins its own parent chip.
        return [Link(card.block(t).parent or "", t, label) for t in targets if card.block(t).parent in sources]
    return [Link(s, t, label) for s in sources for t in targets]
