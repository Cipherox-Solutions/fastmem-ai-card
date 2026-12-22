# Clock block diagram

![Clock block diagram](clock.svg)

Source: `tools/board/card/clock.yaml`. Roles, not parts. All frequencies are estimates unless noted.

## Terms

- **REFCLK**: the 100 MHz PCIe reference clock that the slot supplies.
- **HCSL**: high-speed current steering logic, the differential signal type of REFCLK.
- **SerDes**: serializer/deserializer, the high-speed link transceiver.
- **PLL**: phase-locked loop, multiplies a reference clock inside a chip.
- **SSC**: spread-spectrum clocking, slow frequency modulation that lowers radio emissions.
- **SRIS**: separate reference clocks with independent SSC; each end of a PCIe link uses its own clock.
- **XO**: crystal oscillator.

## Who gets what

| Clock | From | To |
|---|---|---|
| REFCLK 100 MHz HCSL (slot) | edge connector, via clock select | controller PCIe PHY |
| Local 100 MHz (option) | clock generator, via clock select | controller PCIe PHY |
| SerDes reference, 100 or 156.25 MHz (estimate) | generator → link fan-out, 5 outputs | controller + 4 compute chips |
| PLL reference, ~100 MHz (estimate) | generator → memory/core fan-out, 5 outputs | controller core, compute chips |
| CK + WCK (LPDDR5X command and data clocks) | each compute chip's own PLL | its 4 LPDDR5X only |
| NAND strobes, SPI SCK | controller | NAND, firmware flash |
| MCU clock | own crystal or internal oscillator | board management MCU |

## Design points

- The MCU has its own clock, so it runs before the generator is configured.
- The chip-to-chip links use the local reference, not REFCLK, so they do not depend on the host.
- The MCU sets up the generator over I2C ([management.md](management.md)).

## Open questions

- PCIe clocking: common clock (use slot REFCLK) or SRIS (local clock)? Common clock is the usual add-in card choice (unverified against the CEM spec). The select block may be dropped once decided.
- Chip-to-chip link: which protocol and reference frequency? Jitter budget?
- Does each compute chip need a separate memory reference, or can one reference feed memory and core PLLs?
- Can the generator's own outputs replace the two fan-out buffers (10 outputs plus PCIe)?
- Does the controller need its own DRAM? If yes, it needs a memory reference too (none drawn).

## Not confirmed

- Reference frequencies, jitter limits and REFCLK SSC limits: need the chosen parts and the PCIe CEM / base specs.

## Sources

- Slot sideband signals: [board README](README.md), from secondary summaries of PCIe CEM (not public).
- Everything else is our design proposal or an estimate.
