# Expert offload: part of the experts in DRAM, the rest from flash

The model behind the "Smaller card: flash" page in `index.html`. All numbers are **estimates**.

## Model

- Always in DRAM: attention, shared expert, KV cache (~5.4 GB for Kimi K2 class at 4-bit, plus 10% KV).
- Cached in DRAM: a share `c` of routed experts per layer.
- Hit rate `h`: with random routing `h = c`. With reuse `L` between nearby tokens (only when the cache holds at least `k` experts per layer): `h = L + (1 − L) × c`.
- Read from flash per token = layers × k × (1 − h) × expert size. Kimi K2 class: 60 × 8 × 22 MB ≈ 10.6 GB of routed experts per token.
- Time per token:
  - wait for the router, then load: DRAM time + flash time;
  - perfect next-layer prediction (best case): max(DRAM time, flash time).
- DRAM time = active GB ÷ (pods × 34 GB/s × 0.6).

## Results (Kimi K2 class, 16 pods, 28 GB/s on-card flash, 30% reuse, router-then-load)

| Experts in DRAM | DRAM | Hit rate | Flash per token | Speed |
|---|---|---|---|---|
| 100% | 564 GB | 100% | 0 GB | 20 tok/s |
| 90% | 508 GB | 93% | 0.7 GB | 13 tok/s |
| 75% | 424 GB | 83% | 1.8 GB | 8.7 tok/s |
| 50% | 285 GB | 65% | 3.7 GB | 5.5 tok/s |
| 25% | 145 GB | 48% | 5.5 GB | 4.1 tok/s |
| 10% | 62 GB | 37% | 6.7 GB | 3.5 tok/s |

- With perfect prediction and 56 GB/s flash, 75% cached reaches 20 tok/s.
- 100-expert example with 10 cached: 3.5 tok/s (router-then-load, 28 GB/s).

## Takeaways

- Waiting for flash on each miss is too slow for chat, even at 90% cached.
- Prediction (prefetch) is what could make a cheaper flash-cached card work. Its accuracy is unmeasured.
- Keep the bus count when shrinking DRAM: use smaller packages on the same buses.
- The first word waits: a prompt of a few hundred tokens touches almost every expert, so all uncached experts load once first. At 25% cached: ~380 GB, ~14 s at 28 GB/s, ~55 s at 7 GB/s.
- Value: the rest of the card costs ~$6.3k, so cost per tok/s rises from ~$880 (full DRAM) to ~$2.2k (10–25% cached).
- The full model stays in DRAM (D-0001) until roadmap phase 1 measures real reuse and prediction accuracy.

## Flash controllers and the hit-rate cutoff (D-0016)

From `tools/perf/flash_tier.py`, with D-0013 bytes: 22 GB per token, ~11.9 GB of it routed experts, 550 GB/s DRAM, 14 GB/s per SSD-class flash controller. All numbers are **estimates**.

| Effective hit rate | 1 controller | 2 | 4 | 8 |
|---|---|---|---|---|
| 70% | 3.9 tok/s | 7.9 | 15.7 | 25 |
| 80% | 5.9 | 11.8 | 23.6 | 25 |
| 90% | 11.8 | 23.6 | 25 | 25 |

- These figures assume perfect prefetch. Without prefetch, 20 tok/s needs 96–99% for any controller count.
- Cutoff for 20 tok/s with prefetch: 94% / 88% / 76% / 53% for 1 / 2 / 4 / 8 controllers.
- Cutoff for 10 tok/s with prefetch: 88% / 76% / 53% / 6%.
- A circular window that streams all flash-resident experts every token does not work for one user. Prefetch hides the wait but not the bytes: 1.5 TB at 50 GB/s is ~30 s per token.
- Batching would share that cost across users, but this card serves one user.

## Open

- Real reuse between nearby tokens for Kimi K2 / DeepSeek-V3 routing traces.
- Accuracy of next-layer expert prediction.
- On-card flash bandwidth per channel and controller cost.
