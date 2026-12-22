# Compute at long context: prompt processing and attention

Until now the project treated compute as small: one token needs ~2 × active parameters of math, a few TOPS. That holds for the weights. It fails for attention at long context, and for processing a long prompt (prefill). This note sizes both.

Numbers come from `tools/perf/compute_time.py` (run it to reproduce). Model shape: Kimi K2, from its `config.json` on Hugging Face: 61 layers, 64 attention heads, MLA latent 512 + 64 rope dims, ~32B active parameters. Bytes per token follow D-0013: experts at 4.5 bits, other weights at 8 bits (~22 GB per token), FP8 KV cache (35 KB per token). All times are **estimates and lower bounds**: they assume the MAC array runs at 100% utilisation.

## Terms

- **Prefill**: processing the prompt before the first new token appears. All prompt tokens go through the model at once, so weights are reused across tokens and the MAC array, not memory, sets the pace.
- **Decode**: generating one token at a time. Normally memory-bound.
- **MLA** (multi-head latent attention, DeepSeek and Kimi): the KV cache stores one 576-number latent per token per layer (70 KB per token in total) instead of full keys and values per head.
- **Absorbed vs expanded MLA**: decode works directly on the latent (small cache, more math per past token). Prefill expands the latent into per-head keys and values once and reuses them across many queries (less math per pair).
- **Prefix cache**: keeping the KV cache of earlier turns so a new turn only processes its new tokens.

## Why attention is different

- Weights: ~2 MACs per byte read (4-bit weights, one MAC per weight).
- MLA attention in decode: 4.25 M MAC per past token, per 70 KB of cache read, so ~60 MACs per byte.
- Attention needs ~30× more math per byte than the weights. At long context it overtakes memory as the limit.

## Results

Baseline compute: 4 chips × 32×32 MACs at 1 GHz = ~4 TMAC/s for the card.

Decode speed (tok/s) by context length, card bandwidth 550 GB/s (memory-bound ceiling ~25 tok/s at short context):

| MAC array per chip | 1K | 10K | 32K | 128K |
|---|---|---|---|---|
| 32×32 (baseline) | 25 | 24 | 23 | **7** |
| 64×64 | 25 | 24 | 23 | 20 |
| 128×128 | 25 | 24 | 23 | 20 |

- 🔴 The baseline misses the 20 tok/s goal at long context. At 128K it gives ~7 tok/s.
- 20 tok/s at 128K needs ~11.5 TMAC/s for the card. A 64×64 array per chip (16 TMAC/s) is enough; beyond that, memory is the limit again.

Prefill time (seconds) for a whole prompt with no prefix cache:

| Where | 1K | 10K | 32K | 128K |
|---|---|---|---|---|
| Card, 32×32 | 8 | 93 | 406 | 3,499 |
| Card, 64×64 | 2 | 23 | 102 | 875 |
| Card, 128×128 | 0.5 | 6 | 25 | 219 |
| Host GPU, weights streamed from the card | 12 | 12 | 17 | 143 |

A new 2,000-token turn when the history's KV cache is kept (prefix cache):

| History length | 1K | 10K | 32K | 128K |
|---|---|---|---|---|
| Card, 32×32 | 17 | 22 | 36 | 94 |
| Card, 64×64 | 4 | 6 | 9 | 24 |
| Card, 128×128 | 1 | 1 | 2 | 6 |

- Prefix caching removes the history's own cost, but the new tokens still attend to the whole history. At long history attention dominates even here.

## Options

1. **Bigger MAC array (64×64 per chip).** Fixes long-context decode and cuts prefill 4×.
   - Area is small next to the SRAM and DRAM PHYs. **Estimate:** a few mm² per chip in a 7 nm-class process; unverified.
   - Power scales with MACs actually done, not array size. At 128K decode: ~11 TMAC/s × 0.5–1 pJ per MAC with operand moves ≈ 5–10 W more for the card (**estimate**). Inside the 75 W slot + 150 W 8-pin budget.
2. **Prefix cache.** Keep the KV cache between turns in DRAM; save it to on-card NAND for later sessions (4.5 GB at 128K in FP8, ~0.1 s to reload at 50 GB/s). Software only. Always worth doing.
3. **Prefill on the host GPU.** The GPU holds no weights: each chunk of up to ~32K prompt tokens streams the model (594 GB) from the card over PCIe 5 x16 (~50 GB/s in practice, **estimate**), ~12 s per pass. One layer (~10 GB) at a time fits a 24–32 GB consumer GPU. The KV cache comes back to the card (35 KB per token in FP8). Best for long first prompts (pasting a codebase); worse than the card for short ones. Needs a GPU kernel that reads our 4-bit format.
   - GPU speed assumed ~100 TMAC/s dense 16-bit (**unverified**, check the target GPU's spec).
4. **Sparse attention models.** Attending only to the top-k past tokens caps both attention math and KV reads. DeepSeek V3.2 has this; Kimi K2 does not. Depends on which model the user runs, so it cannot be the only answer.
5. **Accept slower long context.** Keep 32×32 and document ~7 tok/s at 128K. Cheapest, but breaks the stated goal.

Chosen direction (D-0012, proposed): 1 + 2 as the baseline, 3 as an optional software path, 4 as a bonus when the model supports it.

## KV cache placement

- MLA's latent is shared by all 64 heads of a layer. Splitting the cache "by attention head" across chips would copy the whole cache to every chip (4 × 4.5 GB at 128K in FP8).
- Split by **sequence position** instead: each chip holds a quarter of the past tokens. Each chip computes attention over its quarter for all heads and returns a partial result; the parts merge with a log-sum-exp step (as in FlashAttention's split-K / "flash decoding").
- Merge traffic per layer per chip: 64 heads × (512 values + 2 scalars) × 2 bytes ≈ 66 KB. Over 61 layers ≈ 4 MB per token per chip, ~80 MB/s at 20 tok/s. Small for the chip-to-chip links.

## Open

- MAC energy per operation and array area in the target process: need a source or a synthesis run.
- Real MAC utilisation for attention on our array (the tables assume 100%).
- Which target models use sparse attention, and how the router of each fits our pods.
- Host-GPU path: real PCIe throughput card → host, and a GPU kernel for the 4-bit format.
