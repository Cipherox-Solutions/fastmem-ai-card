# Card power tree and sequencing

Roles, not parts. Sources are [power.yaml](../../../tools/board/card/power.yaml) and [sequence.yaml](../../../tools/board/card/sequence.yaml).

- Diagrams: [power block](power.svg), [power on](power_on.svg), [power off](power_off.svg).
- VR (voltage regulator): makes one rail (a supply voltage) from an input. eFuse / hot-swap: switch that limits current and cuts faults.

## Inputs

| Input | Used (estimate) | Limit | Feeds |
|---|---|---|---|
| 8-pin aux 12 V | 70.9 W | 150 W | compute-chip core, LPDDR5X |
| Slot 12 V | 17.0 W | 66 W | controller core, SerDes, NAND, fan |
| Slot 3.3 V | 1.7 W | 9.9 W | 3.3 V and 1.8 V I/O |
| Slot 3.3 Vaux | 0.6 W | unconfirmed (PCIe CEM) | management standby |

- Limits come from [README.md](README.md).
- Keeping slot 12 V and aux 12 V as separate trees is a design assumption. The CEM spec is not public.
- 3.3 Vaux powers the management MCU whenever the PC has standby power.

## Rails

Watts are at the regulator output: 16 pods at target load. SerDes is the high-speed serial link circuit; PHY is the circuit that drives a bus.

| Rail | Voltage | W | A | Loads |
|---|---|---|---|---|
| Compute-chip core | ~0.75 V* | 33.6 | 44.8 | 4 compute chips, incl. memory-bus PHY |
| LPDDR5X VDD1 | 1.8 V | 2.9 | 1.6 | 16 DRAM |
| LPDDR5X VDD2H | 1.05 V | 19.2 | 18.3 | 16 DRAM |
| LPDDR5X VDD2L | 0.9 V | 1.0 | 1.1 | 16 DRAM; may tie to VDD2H |
| LPDDR5X VDDQ | 0.5 V | 5.7 | 11.4 | 16 DRAM |
| Controller core | ~0.8 V* | 6.0 | 7.5 | controller |
| SerDes / PCIe PHY | ~0.9 V* | 4.0 | 4.4 | controller, compute chips |
| NAND VCC | ~2.5 V* | 2.0 | 0.8 | NAND |
| NAND VCCQ | ~1.2 V* | 1.0 | 0.8 | NAND, controller |
| 3.3 V I/O | 3.3 V | 0.9 | 0.3 | boot flash, controller, MCU |
| 1.8 V I/O | 1.8 V | 0.6 | 0.3 | controller, compute chips |
| Management standby | 3.3 V | 0.5 | 0.2 | MCU |
| Fan (no VR) | 12 V | 2.0 | 0.2 | cooler fan |

\* Estimate. The chosen chip, IP or flash sets the real value.

## Budget

| Item | W |
|---|---|
| Loads | 79.4 |
| Regulator loss (88% efficient) | 10.8 |
| **Card total** | **90.2** |
| from the slot (max 75 W) | 19.3 |
| from the 8-pin | 70.9 |

- All values are estimates. The total follows the power model in `index.html` (Heat and power).
- From that model:
  - DRAM reads 19.2 W (~533 GB/s at 4.5 pJ/bit).
  - DRAM background 9.6 W (32 packages × 0.3 W).
  - Memory-bus PHY 9.6 W and compute + SRAM 24 W: both on the compute-chip core rail.
  - Fixed 17 W.
- Guesses made here, with no source:
  - How the 28.8 W of DRAM splits across VDD1, VDD2H, VDD2L and VDDQ.
  - How the 17 W fixed splits: controller 6, SerDes 4, NAND 3, I/O 1.5, standby 0.5, fan 2.
- The fan bypasses the regulators, so the 88% loss on it (~0.3 W) is slightly pessimistic.
- A real design would give the memory-bus PHY its own rail if the chip needs it.
- VR current ratings need peak load and margin. These are average currents.

## Sequence

- Power-on: standby and management → 12 V and 3.3 V → cores → memory → I/O → power-good → local clocks locked → REFCLK → PERST# release → chip resets → DRAM RESET_n.
  - PERST# is the host's reset signal to the card. REFCLK is the host's 100 MHz clock.
- Power-off: the host asserts PERST#, then the rest in reverse. Standby stays on.
- Timings per datasheet, TBD.
- LPDDR5X order: VDD1 → VDD2H → VDD2L → VDDQ, power-down reversed.
  - Source: TI application brief [SBAA792](https://www.ti.com/lit/pdf/sbaa792) (February 2026), citing JEDEC. Higher-voltage rails reach their level no later than lower ones.
  - It also says VDD2H must not exceed VDD1, and start-up completes within 20 ms.
  - Secondary source: the JESD209-5 text was not read.
- LPDDR5X voltage ranges: Micron LPDDR5X datasheet, Rev. G, May 2025.
- Order between core, memory, NAND and I/O groups, and controller reset before compute resets: our proposal (estimate).

## Open

- [reset.md](reset.md): the MCU releases core resets after power-good and clock lock, not necessarily after PERST#. Pick one order.
- [management.md](management.md) draws one VDD2 and one NAND regulator, and none for I/O. This tree splits them.
- Core-before-memory, NAND and SerDes ordering: check against the chosen chips' datasheets.
- LPDDR5X order and RESET_n timing: confirm in JESD209-5 or the chosen DRAM's datasheet.
- Sudden power loss: rails may fall out of order. Do the regulators need forced sequenced shutdown?
- 3.3 Vaux current limit, and any slot power limit before the host configures the card (CEM).
- Peak and transient current per rail. NAND power during model load is not budgeted.
