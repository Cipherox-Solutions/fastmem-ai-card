# Reset block diagram

![Reset block diagram](reset.svg)

Source: `tools/board/card/reset.yaml`. Roles, not parts. Timings are TBD.

## Terms

- **PERST#**: the slot's fundamental reset, active low.
- **Supervisor**: a small chip that holds reset until a supply voltage is in range.
- **Power-good (PG)**: a regulator output that says its rail is in range.
- **Watchdog**: a timer that resets a processor that stops "kicking" it.
- **RESET_n**: the LPDDR5X reset pin, active low.

## Reset sources and owners

| Reset | Driven by | Condition |
|---|---|---|
| MCU reset | standby supervisor, external watchdog | 3.3 Vaux bad, or MCU hung |
| Controller PCIe reset | hardware gate | PERST# AND card power good |
| Controller core reset | MCU | after card power good and clocks locked |
| Compute chip reset ×4 | MCU, one line each | one chip can be reset alone |
| LPDDR5X RESET_n | each compute chip's memory controller | part of DRAM initialization |
| Firmware SPI flash reset | MCU | recovers a flash stuck mid-command |
| NAND | controller, by command (no reset line drawn) | after NAND power-up |
| Clock generator reset / enable | MCU | before chip resets are released |

## Design points

- Release order (one rule, a design choice, not a sourced fact): the controller's PCIe reset follows PERST# AND power good in hardware; the MCU releases the controller core and compute-chip resets once local clocks are locked; each chip then releases its LPDDR5X RESET_n. The order is kept in `tools/board/card/sequence.yaml` (power_on.svg).
- The management MCU owns the local resets. PERST# also reaches the PCIe endpoint in hardware, so MCU boot time does not delay it.
- Each chip reset should be held low by a pull-down until the MCU releases it.
- The MCU runs on 3.3 Vaux; reset lines into 1.8 V inputs need level shifting.
- Heartbeats from the controller and compute chips let the MCU reset a hung chip.

## Open questions

- PERST#: direct to the controller through the gate (drawn), or gated by the MCU?
- Can the PCIe endpoint be ready for link training in time after PERST# release? A figure of ~20 ms is often quoted (unverified against the specs); firmware load time must fit.
- Can one compute chip be reset without retraining the whole chip-to-chip interconnect?
- Do the compute chips boot from the shared SPI flash or get firmware from the controller?
- Should PERST# also reset the compute chips, or only the PCIe endpoint?

## Not confirmed

- All reset timings and the release order: need JESD209-5 (LPDDR5X), the PCIe CEM spec and the chosen parts.
- Whether the chosen flash has a hardware reset pin.

## Sources

- Slot sideband signals: [board README](README.md), from secondary summaries of PCIe CEM (not public).
- Everything else is our design proposal or an estimate.
