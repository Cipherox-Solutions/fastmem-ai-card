# Management bus diagram (I2C / SMBus)

![Management bus diagram](management.svg)

Source: `tools/board/card/management.yaml`. Roles, not parts.

## Terms

- **I2C**: two-wire control bus (clock and data).
- **SMBus**: a stricter form of I2C used by PC hosts.
- **PMBus**: a command set over SMBus for power regulators.
- **FRU EEPROM**: field-replaceable-unit memory holding board ID, serial and revision.
- **3.3 Vaux**: slot standby supply, present while the PC is off but plugged in.

## Buses

| Bus | Power | Devices |
|---|---|---|
| Host SMBus (slot) | 3.3 V | isolator → MCU only |
| A: standby I2C | 3.3 Vaux | FRU EEPROM, board temperature, standby regulator |
| B: sensor I2C | 3.3 V main, behind a switch | 5 chip temperatures, fan controller, clock generator |
| C: PMBus | 3.3 V | 7 regulators (table below) |
| Controller port | 1.8 V, via level shifter | controller chip management port |

## Addresses (7-bit)

"Typical" means a common default for that device class. It is **unverified**; the chosen part and its straps decide.

| Device | Address |
|---|---|
| Board management MCU, host side | TBD, must be unique per card |
| FRU / board-ID EEPROM | 0x50 (typical) |
| Board temperature | 0x48 (typical) |
| Compute chip 0–3 temperature | 0x49–0x4C (typical) |
| Controller temperature | 0x4D (typical) |
| Compute core, controller core, SerDes regulators | TBD |
| LPDDR5X VDD1, VDD2, VDDQ regulators | TBD |
| NAND, standby regulators | TBD |
| Fan controller, clock generator, controller port | TBD |

- VDD2 is one regulator here: VDD2L (0.9 V) can tie to VDD2H (1.05 V). Source: [board README](README.md).

## Design points

- The host sees only the MCU. Local devices are hidden behind it and cannot collide with other cards.
- The MCU host address must be unique per card: a PC holds 2 or 4 of these cards ([SPEC](../../SPEC.md)).
- The isolator stops an unpowered card from loading the host bus.
- The switch on bus B keeps unpowered devices off the MCU until card power is good.
- Separate buses stop one stuck device from blocking sensors and power telemetry together.

## Open questions

- Does the motherboard wire all slots to one SMBus, mux them per slot, or leave it unconnected (unverified, board dependent)?
- How does each card get a unique host address: slot or strap selection, or SMBus ARP (dynamic assignment, SMBus 2.0)?
- MCU port count: host target plus 4 controller ports. Use an I2C mux if the chosen MCU has fewer.
- Temperature sensing: on-die diode read by a sensor chip, or an I2C sensor inside each compute chip?
- Do compute chips need their own management port, or does the controller reach them over the chip link?
- Is a fan controller needed, or does the MCU drive the fan directly?
- Does PMBus need its own isolation while regulators are unpowered?
- Should the host also see a temperature sensor directly (BMC-style polling in workstations)?
- 12 V input current/power monitor: add one?

## Not confirmed

- All addresses, and each bus's voltage and speed.
- Whether the standby regulator has PMBus.
- SMBus sideband electrical rules: the PCIe CEM spec is not public.

## Sources

- Slot sideband signals: [board README](README.md), from secondary summaries of PCIe CEM (not public).
- Everything else is our design proposal or an estimate.
