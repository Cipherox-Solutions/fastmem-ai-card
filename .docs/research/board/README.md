# Board overview diagrams

The overview sheets a real board schematic opens with, drawn for our card before any parts are chosen (D-0011).
Every diagram is generated from one card description in `tools/board/card/`; edit the YAML, then run
`tools/board/README.md`'s render command. Boxes are roles, not part numbers. Values are estimates unless a source is given.

| Diagram | File | Notes |
|---|---|---|
| System block | [system.svg](system.svg) | chips, memories, connectors, data buses |
| Power block | [power.svg](power.svg) | input → regulators → rails → loads ([power.md](power.md)) |
| Power on / off sequence | [power_on.svg](power_on.svg), [power_off.svg](power_off.svg) | order only; timings per datasheet, TBD |
| Clock block | [clock.svg](clock.svg) | oscillators, generators, fan-out, receivers ([clock.md](clock.md)) |
| Reset block | [reset.svg](reset.svg) | PERST#, supervisors, per-chip resets ([reset.md](reset.md)) |
| Management bus (I2C/SMBus) | [management.svg](management.svg) | sensors, EEPROM, regulators, addresses ([management.md](management.md)) |

## Not drawn yet (needs real parts, roadmap phase 7)

- One sheet per chip I/O bank, pin assignments, unused-bank tie-offs.
- Decoupling per rail.
- One sheet per memory channel.

## Facts every diagram uses

- PCIe x16 slot: 75 W max (12 V × 5.5 A = 66 W, 3.3 V × 3 A = 9.9 W). The card is ~90 W (estimate), so it needs an auxiliary 12 V connector: an 8-pin adds 150 W, a 12V-2x6 up to 600 W. Source: secondary summaries of PCIe CEM (techspot.com, gigabyte.com FAQ); the CEM spec is not public.
- Slot sideband: PERST# (reset), 100 MHz REFCLK (HCSL), SMBus (SMCLK/SMDAT), 3.3 Vaux, WAKE#, PRSNT#. Pin numbers unconfirmed against CEM.
- LPDDR5X rails: VDD1 1.8 V, VDD2H 1.05 V, VDD2L 0.9 V (can tie to VDD2H), VDDQ 0.5 V. Source: Micron LPDDR5X datasheet. Power-up order VDD1 → VDD2H → VDD2L → VDDQ per TI app note SBAA792, which cites JEDEC; JESD209-5 itself not read (see power.md).
