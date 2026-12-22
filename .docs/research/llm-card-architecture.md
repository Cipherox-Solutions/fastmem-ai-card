# Local frontier-LLM PCIe card — high-level architecture (draft)

Feasibility study. Goal: one PCIe card in a home PC runs a 1–3T-parameter MoE model at ~20 tokens/s for one user.

## Diagram

![Card architecture](llm-card-architecture.svg)

## Inside one compute chip

![Chip internals](llm-chip-internals.svg)

- A MAC array of about 32×32 processing elements at ~1 GHz gives ~1 TMAC/s, which matches ~250 GB/s of 4-bit weights per chip. Attention at long context needs more: 64×64 (~4 TMAC/s) keeps ~20 tok/s at 128K and speeds up prompt processing (prefill) 4× (D-0012, proposed; [compute-at-long-context.md](compute-at-long-context.md)).
- Each PE holds a weight register, an activation register, a multiplier and an accumulator. It is not a full ALU.
- A vector unit handles the non-matrix operations: RMSNorm, softmax, SiLU gating, RoPE and router top-k. It is a small programmable SIMD core with fast paths for these, so new layer types need firmware, not a new chip (D-0015, proposed; [future-model-readiness.md](future-model-readiness.md)).
- The weight SRAM is double-buffered: buffer A holds the current layer's experts while DMA fills buffer B with the next layer's.

## KV cache

- A layer's output (the hidden state, ~14 KB) is not the KV cache. It passes to the next layer through activation SRAM and is then discarded.
- The KV cache holds the keys and values of every past token, for every layer, for the whole conversation. It lives in DRAM, split across chips by sequence position: the MLA latent is shared by all heads, so a split by head would copy it to every chip.
- Size: ~70 KB per token with MLA (DeepSeek and Kimi style) in BF16, so ~9 GB at 128K context; FP8 halves it (D-0013). GQA models need ~250 KB per token, so ~30 GB.
- Every token reads the whole cache, so at long context KV reads compete with weight reads for bandwidth. Mitigations: 8-bit or 4-bit KV, and sparse attention that reads only the top-k past tokens.

## Memory tiers

| Tier | Type | Where | Size | Speed | Holds |
|---|---|---|---|---|---|
| 0 | SRAM | inside each compute chip | 100–500 MB/chip | ~10+ TB/s | current + next layer's weights (double buffer), attention, shared experts |
| 1 | DRAM | separate chips on the card | 256 GB – 1.5 TB | 0.3–1 TB/s total | whole model (ideal) or hot experts (cache) |
| 2 | NAND flash | separate chips on the card | 1–4 TB | ~50–200 GB/s with many channels | full model copy; cold experts |
| — | Host SSD | outside the card, via PCIe | any | ≤14 GB/s, shared bus | install/boot only |

- SRAM: on-chip, fastest, tiny, very expensive per bit. Never off-chip in this design.
- DRAM: off-chip memory chips; the main working memory.
- NAND flash: SSD-type memory; huge and cheap, slow, fine for reads.

## Per-token data flow

1. Host sends the token id over PCIe (bytes).
2. For each layer: router picks experts, each chip reads its slice of those experts from DRAM into SRAM buffer B while computing buffer A, then they swap.
3. Chips exchange small activation vectors (KB) per layer.
4. The last layer produces the next token; host gets bytes back.

## Budget (4-bit weights, 20 tok/s target)

| Model class | Total | Active | Full model | Read/token | Needed bandwidth |
|---|---|---|---|---|---|
| ~0.5T MoE | 500B | 30B | 250 GB | 15 GB | 300 GB/s |
| ~1.6T (DeepSeek V4 Pro class) | 1.6T | ~49B | 800 GB | ~25 GB | ~500 GB/s |
| ~2.8T (Kimi K3 class) | 2.8T | ~104B | 1.4 TB | ~52 GB | ~1 TB/s |

Compute is ~2 × active ops per token, a few TOPS at 20 tok/s: small.

## Design decisions

- The full model lives on the card. Streaming it from the host SSD over PCIe gives about 1 token/s or less.
- Bandwidth comes from many independent memory channels, not a faster clock. Each DRAM pin has a fixed maximum rate.
- Every expert is striped across all chips and channels, so every channel works on every token. One expert per memory unit would overload some channels and leave others idle.
- Prefetching hides load time only up to the compute time. Since compute is small, prefetching keeps memory busy but does not raise the bandwidth ceiling.
- The DRAM-as-cache option: if DRAM holds only the hot experts, speed depends on the hit rate. Example: 70% hit, 15 GB/token active, 100 GB/s flash, so 4.5 GB/token misses, about 22 tok/s from flash alone. Hit rates must be measured on real routing traces.
- Multiple chips are split by experts (all chips work on each token). Splitting by layers would leave all but one chip idle for one user.

## Open questions

- Measure expert reuse between consecutive tokens (cache hit rate) on real models.
- DRAM capacity cost vs. flash-cache design at 1–1.5 TB.
- Card power budget (75 W slot + aux connectors up to ~600 W).
- Flash-native option: compute near or inside the flash dies to skip DRAM.
- KV cache size and placement at long context.
