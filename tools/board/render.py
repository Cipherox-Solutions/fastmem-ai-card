"""Render the board diagrams from `card/*.yaml` to SVG in `.docs/research/board/`.

    python render.py            # every diagram
    python render.py system     # one diagram

Block diagrams go through Graphviz `dot`; timing diagrams (power sequences) through `wavedrom-cli`.
Each module in `diagrams/` exposes `render(card) -> str` and `FORMAT` ("dot", default, or "wavedrom").
"""

from __future__ import annotations

import argparse
import importlib
import pkgutil
import subprocess
import tempfile
from pathlib import Path

import board_model
import diagrams

OUT_DIR = Path(__file__).resolve().parents[2] / ".docs" / "research" / "board"


def diagram_names() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(diagrams.__path__))


def render_one(name: str, card: board_model.Card, out_dir: Path) -> Path:
    module = importlib.import_module(f"diagrams.{name}")
    source = module.render(card)
    out = out_dir / f"{name}.svg"
    if getattr(module, "FORMAT", "dot") == "wavedrom":
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as f:
            f.write(source)
        subprocess.run(["wavedrom-cli", "-i", f.name, "-s", str(out)], check=True)
    else:
        svg = subprocess.run(["dot", "-Tsvg"], input=source, capture_output=True, text=True, check=True).stdout
        out.write_text(svg, encoding="utf-8")
    (out_dir / "src").mkdir(exist_ok=True)
    (out_dir / "src" / f"{name}.{getattr(module, 'FORMAT', 'dot').replace('wavedrom', 'json')}").write_text(source, encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"default: all of {diagram_names()}")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    card = board_model.load()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.names or diagram_names():
        print(render_one(name, card, args.out))


if __name__ == "__main__":
    main()
