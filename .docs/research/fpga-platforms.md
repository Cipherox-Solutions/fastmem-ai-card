# FPGA platforms for the prototype

Which FPGA the prototype (roadmap phase 5) runs on, and whether we can rent it in the cloud.

## What matters for this project

- The workload is memory-bandwidth bound (see `SPEC.md`), so **memory bandwidth per FPGA** matters more than logic size.
- Our compute block is small: a ~32×32 MAC array, a vector unit, DMA and a sequencer. It fits in mid-size FPGAs.
- Logic size starts to matter only if we put several "chips" on one FPGA, or keep weights in on-chip memory.

## Candidates

| | AMD Versal Premium VP1902 | AMD Virtex UltraScale+ VU47P (AWS F2) |
|---|---|---|
| Logic | 18.5M system logic cells, 8,460K LUTs: the largest FPGA AMD sells | ~2.85M logic cells (unverified; check AMD datasheet) |
| On-chip memory | 239 Mb block RAM + 619 Mb UltraRAM ≈ 107 MB | ~ 345 Mb total ≈ 43 MB (unverified) |
| External memory | 14 hard DDR controllers (DDR4 / LPDDR4); no HBM | 16 GiB HBM at up to 460 GiB/s, plus 64 GiB DDR4 per FPGA on the AWS card |
| Serial links | up to 160 transceivers, PCIe Gen5 hard IP | PCIe Gen3/4 class (AWS shell) |
| Made for | chip emulation and prototyping | data-center acceleration |
| Cloud | Not offered on AWS. Sold as on-premises emulation systems (e.g. Siemens proFPGA) | AWS EC2 F2: 1, 2 or 8 FPGAs per instance |

Sources: AMD VP1902 product brief; AWS F2 product page and launch blog. Checked 2026-12-15.

## AWS: F2 yes, F3 no

- **AWS EC2 F2** uses the **VU47P**, not the VP1902.
  - Sizes: `f2.6xlarge` (1 FPGA), `f2.12xlarge` (2), `f2.48xlarge` (8). Host CPU AMD EPYC 7R13.
  - Built with the AWS FPGA HDK (GitHub `aws/aws-fpga`) into an Amazon FPGA Image (AFI).
- **There is no AWS F3.** No announcement, product page or SDK target found; a 30 Nov 2026 price list shows only F1 and F2.
- **No major cloud rents the VP1902** as far as we found. Getting one means buying or borrowing a board.

## Recommendation

1. **Start on AWS F2 (`f2.6xlarge`, 1 FPGA).** Rent by the hour, no hardware purchase, and its HBM (460 GiB/s) is the closest thing on an FPGA to our card's per-chip bandwidth (~250 GB/s target).
2. **Use a VP1902 board where its strength counts:**
   - Logic-heavy work: several compute "chips" plus their chip-to-chip links on one device.
   - Bring-up with all weights of a tiny model in on-chip memory (~107 MB).
   - Board-level practice: its power tree, clocks and boot sequence are the same problems our card has (see `hardware-description-language-concept.md`).
3. Don't judge tokens/s on a VP1902 board that has only LPDDR4 or DDR4 (no HBM): its bandwidth caps speed well below the card's target.

## Open

- Exact VU47P logic and memory counts (AMD datasheet).
- Which VP1902 board is available, its memory speed grade, and which host it plugs into.
