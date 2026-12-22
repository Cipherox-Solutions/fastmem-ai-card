# Concept: system-level hardware description language

Status: idea only, nothing built. Example diagrams from the user are still to come.

## Idea

gatescript describes what happens inside an FPGA. This language goes one level up: boards and systems. Describe the components, power, clocks and buses in a short script, and get back:

- Architecture diagrams generated from the script, like the card and chip diagrams in this folder.
- Validation:
  - Unconnected pins or ports.
  - Voltage mismatch between connected parts.
  - Current budget per power rail, and total power against the slot limit (75 W) plus auxiliary connectors.
  - Bandwidth budget per bus and memory channel.
  - Clock domains and their crossings.
  - Thermal budget.
- High-level blocks that expand into proven implementations. Example: "sync clocks across chips" picks one of these and generates its parts:
  - a shared reference clock with a PLL in each chip,
  - a forwarded clock,
  - a clock embedded in the SerDes data stream (clock and data recovery).
- Example: a 12 V input feeding buck converters that generate the core and memory rails, checked for voltage, current and efficiency.

## Prior art to check before building

- **atopile:** electronics described as code, with constraints such as voltage and current checks.
- **JITX:** commercial code-based circuit board design.
- **SKiDL:** schematics written in Python.
- **tscircuit:** circuit boards written as React components.
- **SysML v2:** a textual systems-architecture modeling standard.

atopile and JITX already cover part of this, so the new language should do only what they cannot: architecture-level blocks, budgets and auto-expanding patterns, possibly built on top of one of them.

## Decision: build on atopile

- atopile already does part libraries, custom component definitions, imports, units with tolerances, and assertions. A constraint solver rejects bad wiring, and it outputs a KiCad layout, BOM and fabrication data. Sketch: [atopile-example.ato](atopile-example.ato).
- What it lacks, and what our layer adds:
  - Architecture-level diagrams: block diagram, power tree, clock tree, boot sequence.
  - Power-up sequencing rules (which rail or chip starts first).
  - Clock-domain and clock-sync patterns across chips.
  - Thermal, power and bandwidth budgets.
- Our layer compiles down to `.ato`. Routing and fabrication files stay with atopile and KiCad.
- Chip fabs (e.g. TSMC) take GDSII chip layouts. Board fabs (e.g. JLCPCB, PCBWay) take Gerber/ODB++, drill, BOM and pick-and-place files, which KiCad exports.

## Next step

Collect the user's example diagrams, compare them with the prior art, then write a one-page spec with a sample script for this card.
