# Board diagrams

Generates the card's overview diagrams (system, power, power sequence, clock, reset, management bus) as SVG in
`.docs/research/board/`, from one description in `card/` (decision D-0011).

| Path | What |
|---|---|
| `card/blocks.yaml` | Every block (chip, memory, connector, management) and data link. Shared by all diagrams. |
| `card/<name>.yaml` | Extra data for one diagram (rails, clocks, bus addresses, reset nets, sequence). |
| `board_model.py` | Loads and checks the YAML; expands repeated blocks (`count`, `per`). |
| `style.py` | Shared colours per block kind and Graphviz defaults. |
| `diagrams/<name>.py` | One diagram: `render(card) -> str`, Graphviz DOT, or WaveDrom JSON with `FORMAT = "wavedrom"`. |
| `render.py` | Renders all diagrams, or the ones named. |

## Render

Graphviz, WaveDrom and Python run in Docker; the repo is mounted, so the SVGs land in `.docs/research/board/`.

```sh
docker build -t board-diagrams tools/board
docker run --rm -v "$PWD:/work" board-diagrams                  # all diagrams
docker run --rm -v "$PWD:/work" board-diagrams python3 render.py power
docker rmi board-diagrams
```

## Rules

- Roles, not part numbers, until parts are chosen (roadmap phase 7).
- Mark every value as an estimate, or give its source.
- A diagram may add blocks only in its own `card/<name>.yaml`; shared blocks live in `card/blocks.yaml`.
