# Pods, power and cost

The model behind the Pods, Heat and power, and Cost pages in `index.html`. Numbers are **estimates** unless a source is named.

## Pod

- One compute engine + SRAM A/B (~16 MB each) + one 32-bit LPDDR5X bus (~34 GB/s at 8533 MT/s) with 2 × 24 GB packages = 48 GB.
- A chip holds 4–8 pods (chip edge: ~1.5–2 mm per bus).
- Baseline card: 16 pods (4 chips × 4) = 768 GB, ~550 GB/s.

## How many pods a model needs

- Capacity pods = model GB × 1.1 (KV cache) ÷ GB per pod.
- Speed pods = active GB per token × target tok/s ÷ (bus GB/s × 0.6 efficiency).
- Kimi K2 class (1T, 4-bit, ~16 GB active, 20 tok/s): 12 for capacity, 16 for speed → 16 pods.

## Expert mapping (Kimi K2 class, 16 pods, experts only, per layer)

| Mapping | Pods | Time per layer | Buses busy |
|---|---|---|---|
| One expert per pod | 385 | 0.65 ms | ~2% |
| Whole experts grouped | 16 | ~1.4 ms (busiest pod, Monte Carlo) | ~25% |
| Each expert sliced across all pods | 16 | 0.36 ms | 100% |

- Slicing wins: every pod reads 1/16 of each active expert, so all buses work on every token.
- Between pods only the 7,168-value vector moves, twice per layer (after attention, after experts): ~14 KB in, ~14 KB of partial sums out each time.
- Per token ≈ 3.5 MB per pod; at 20 tok/s ≈ 70 MB/s. Link latency ~1–2 µs × 4 per layer × 61 layers ≈ 0.25–0.5 ms per token, about 1% of the 50 ms budget; ~2–3% across two cards.

## Sweet spot: DRAM per bus

- A bus gives the same bandwidth whatever its capacity. Only more buses add speed.
- Too small (2 GB/bus): 275 buses, 9 cards for a 1T model.
- Too big (64 GB+): fewer buses than speed needs; large stacked packages may force a lower speed grade.
- Sweet spot for a 1T MoE at 20 tok/s: 32–48 GB per bus, where capacity and speed need the same bus count.
- Dense models read all weights every token and would want small GB per bus; MoE reads ~3%.

| Chip | 32-bit buses | GB per bus | Bandwidth |
|---|---|---|---|
| AMD Strix Halo | 8 | 16 | 256 GB/s |
| Apple M3 Max | 16 | 8 | ~400 GB/s |
| Apple M3 Ultra | 32 | 16 | ~800 GB/s |
| NVIDIA Grace | ~16 (estimate) | ~30 | ~500 GB/s |

## Limits per card (full-height, full-length PCIe, 312 × 111 mm)

- Board area: ~64 DRAM packages over both sides → ~24 pods practical, ~32 theoretical.
- Routing: ~60 wires per bus.
- Heat: ~4–5 W per pod; not the limit.
- Cost: the real limit. Past ~32 pods, add a second card.

## Power model

- DRAM reads 4.5 pJ/bit; 0.3 W background per package; PHY 0.6 W per pod; compute + SRAM 1.5 W per pod; 17 W fixed; regulators 88% efficient.
- 16 pods at target load ≈ 90 W. Fits a 75 W slot + one 8-pin (225 W).
- DRAM above 85 °C doubles its refresh rate; keep airflow over the packages.

## Cost

- Prices in `pricing-2026-12.md`.
- A pod is ~15 mm² at 7nm; a 4-pod chip ~70 mm² → ~$12 die, ~$30 packaged.
- DRAM dominates: 768 GB at ~$20/GB ≈ $15k of a ~$21.7k card at 1k units (2026 prices).
