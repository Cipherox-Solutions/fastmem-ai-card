# Card variants

A family of cards sized by model. Every variant holds the **whole model in DRAM** (D-0001, D-0017). Numbers come from `tools/perf/card_variants.py`; all are **estimates**.

## Why full-in-DRAM for every variant

- MoE routers are trained to spread tokens evenly over the experts.
- So a card that holds 80% of the experts misses some on almost every token, not on a few rare ones.
- Each miss waits on flash, and the speed falls to the flash tier's speed (D-0016).
- So each variant is sized to hold its model fully. A model bigger than the largest card runs on several cards.

## The variants

- Same pod everywhere: one 32-bit LPDDR5X bus (~34 GB/s) with two DRAM packages.
- Speed follows *active* parameters, and open MoE models activate ~22–50B whatever their size. So every card keeps at least 16 pods (16 buses).
- S, M and L share one 16-pod board. Only the DRAM package size changes (8, 16 or 24 GB).
- XL is a second board with 24 pods (the practical limit per card) and 32 GB packages.
- Two board designs, four products.

| Card | Pods × GB | DRAM | Bandwidth | Power | Cost (1k units) | Largest model |
|---|---|---|---|---|---|---|
| S | 16 × 16 | 256 GB | 544 GB/s | ~90 W | ~$11.5k | ~400B |
| M | 16 × 32 | 512 GB | 544 GB/s | ~90 W | ~$16.5k | ~800B |
| L (baseline) | 16 × 48 | 768 GB | 544 GB/s | ~90 W | ~$21.5k | ~1.2T |
| XL | 24 × 64 | 1.5 TB | 816 GB/s | ~126 W | ~$39.7k | ~2.5T |

## Which model fits which card

| Model | Needs (weights + KV at 128K) | Card | Fill | tok/s |
|---|---|---|---|---|
| Qwen3-235B-A22B | 151 GB | S | 59% | 36 |
| GLM-4.5, 355B / 32B active | 232 GB | S | 91% | 25 |
| DeepSeek-V3 / R1, 671B / 37B active | 398 GB | M | 78% | 21 |
| Kimi K2, 1.04T / 32B active | 615 GB | L | 80% | 25 |
| Ling-1T, 1T / ~50B active | 597 GB | L | 78% | 16 |
| 2T / ~64B active (hypothetical) | 1.18 TB | XL | 77% | 19 |
| 4T / ~128B active (hypothetical) | 2.37 TB | 2 × XL | 77% | 18 |

- Model sizes and active counts are from the model cards, recalled, **unverified** here. 2T and 4T models are hypothetical, with Kimi K2's active share (~3.2%).
- Several cards slice every expert across all their pods, so bandwidth adds. Each extra card costs ~3% (the exchange below).
- A model that activates many parameters (Ling-1T) is slower on the same card. If 20 tok/s matters for it, use XL.

## Several cards: clocks and sync

- **No shared clock is needed.** Cards sync on data, not on time.
  - Every card runs the same per-layer program.
  - At each sync point a card sends its ~14 KB partial result and waits until the others' arrive.
  - That is two sync points per layer: after attention and after the experts.
  - A card that runs a few ppm faster simply waits a little longer.
- **Each card has its own clocks.**
  - It takes the slot's 100 MHz PCIe reference, or its own crystal (PCIe SRIS mode).
  - On-card chips and DRAM use local PLLs.
  - Data crosses between clock domains through small FIFOs (first-in, first-out buffers), as on any chip.
- **Links recover their own clock.** SerDes receivers lock to the incoming data (clock-data recovery), both chip-to-chip on a card (D-0014) and card-to-card. So no clock wire runs between cards.
- **Card-to-card path**, in order of preference:
  1. A bridge cable between cards, using the chip-to-chip link protocol. ~1–2 µs per exchange.
  2. PCIe peer-to-peer through the CPU. ~2–5 µs (**estimate**), and not all consumer boards allow it (open question).
  3. Through host memory: the runtime copies it. ~10 µs (**estimate**). It always works.
- **Cost per token:** 61 layers × 2 exchanges × 10 µs ≈ 1.2 ms in the worst case (host path), ~2.5% of the 50 ms budget at 20 tok/s.
- **Ordering:** the host sends each token id to all cards. The runtime sequences the steps, as for chips on one card. Nothing depends on cards being in lockstep.
- **Start-up:** the runtime checks that every card has the same model and slice map, then starts. If a card stops answering, a timeout raises an error; the runtime does not guess.

## Inputs

- Weights: 0.57 bytes per parameter (D-0013: experts ~4.5 bits with scales, the rest 8-bit), plus 3% runtime space.
- Bytes read per token: 22 GB per 32B active (D-0013), scaled by active parameters.
- KV cache, FP8, 128K context: MLA models ~4.5 GB. GQA models are larger: Qwen3-235B ~13 GB, GLM-4.5 ~24 GB (from layer and head counts; **estimate**).
- DRAM $19.5/GB (`pricing-2026-12.md`). The rest of the card is ~$6.5k at 16 pods, scaled per pod.
- Power: 17 W fixed plus ~4.6 W per pod (`pods-power-cost.md`).

## Risks

- XL needs 32 GB LPDDR5X packages (64 GB per bus). Large stacked packages may force a lower speed grade (`pods-power-cost.md`); **unverified**.
- Fallback for XL: 32 pods × 48 GB gives the same 1.5 TB at ~1.1 TB/s, but 32 pods is the theoretical board limit (D-0009).
- DRAM cost dominates. S costs half of L, so smaller models get a much cheaper card.
