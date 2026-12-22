# Future model readiness: what the chip must handle without a redesign

The card is meant to run whatever frontier open-weight model is current when it ships, not only Kimi K2.
This note checks the chip design (SPEC, [llm-card-architecture.md](llm-card-architecture.md)) against model and hardware trends.
Trend descriptions are from general knowledge and still need sources (**unverified**).

## Terms

- **Hybrid model**: some layers use normal attention, others use a layer type with a fixed-size state (below).
- **Fixed-size state** (state-space models such as Mamba, linear attention, gated delta nets): instead of a KV cache that grows by one entry per token, the layer keeps one state of fixed size and updates it each token.
- **Sparse attention**: a small scorer (an "indexer") picks the top-k past tokens, and attention reads only those, not the whole KV cache.
- **Ternary weights** ("1.58-bit", BitNet style): each weight is −1, 0 or +1, so a multiply becomes an add or a skip. The model must be trained this way.
- **Multi-token step**: one pass over the weights produces or checks several tokens (multi-token prediction, speculative decoding; see [speculative-decoding-moe.md](speculative-decoding-moe.md)).

## What the design already covers

- Number formats: INT4, FP4, FP8, BF16 (D-0013).
- Expert count, expert size and layer count are data, not hardware: experts are sliced across all pods (D-0002, D-0008).
- A MAC array sized for several tokens at once (64×64, D-0012) also serves prefill and multi-token steps.
- Host-side model conversion splits any checkpoint into per-pod slices (D-0014).

## Gaps found

| # | Trend | Gap in the current design | Change |
|---|---|---|---|
| 1 | New layer types and router rules (sigmoid routing with bias, new activations, normalisations) | The vector unit lists fixed operations (RMSNorm, softmax, SiLU, RoPE, top-k) | Make the vector unit programmable: a small SIMD core with its own instruction memory, plus fast paths for the common operations |
| 2 | Hybrid models | The sequencer runs one layer shape 61 times; memory planning assumes only a growing KV cache | Sequencer runs a per-layer program loaded by the host (layer type, shapes, buffers); DRAM manager keeps both a growing KV region and fixed-size state regions |
| 3 | Sparse attention | DMA moves contiguous weight slices only | DMA engines gather KV rows by a list of token indices (scatter/gather), fed by an indexer step on the vector unit and MAC array |
| 4 | Ternary weights | No ternary format | Dequantizer reads 2-bit-packed ternary (−1/0/+1 plus a scale) into the INT8 path; a few gates per lane (estimate) |
| 5 | Multi-token steps | Router and sequencer assume one token per pass | Router handles up to 4 tokens per pass and the sequencer reads the union of their experts once per layer |
| 6 | Faster or stacked memory (LPDDR6, HBM4, DRAM stacked on logic, memory that computes) | Memory controller is tied to LPDDR5X in the docs | Keep the memory controller and PHY a swappable block behind one internal interface; ASIC phase re-checks stacked DRAM and processing-in-memory before choosing |

Not a gap: analog, photonic or SRAM-only compute cut the cost of multiply-adds. Our limit is moving bytes, so they do not change the design.

## Cost

- Items 1, 2 and 5 are control logic and firmware. Most of the work is verification, not area.
- Item 3 adds index FIFOs to each DMA engine (small).
- Item 4 adds a lookup on the dequantizer lanes (small).
- Item 6 is an interface rule, no area.
- All six fit on the FPGA prototype first; none changes the board.

## Open

- Sources for each trend and the first 1T-class model that uses it.
- Size of the vector core's instruction memory and its speed on the router and the sparse-attention indexer.
