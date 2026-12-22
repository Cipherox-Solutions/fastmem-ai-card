# fastmem-ai-card

**A PCIe card that runs trillion-parameter mixture-of-experts language models locally, by spreading the model across many DRAM channels.**

<img src=".docs/research/llm-card-architecture.svg" width="100%" alt="Card architecture: DRAM channels, compute/memory units, interconnect and PCIe host link">

*The card: many DRAM channels, each with its own compute/memory unit, joined to the host over PCIe.*

## Why

- Generating text one token at a time is limited by **memory bandwidth, not compute**. Every token needs the active weights read from memory once.
- A good mixture-of-experts (MoE) model uses only about 3–6% of its weights per token. A 1T-parameter model is about 500 GB at 4-bit, but its ~32B active parameters are only about 16 GB read per token.
- So the speed rule is simple: **tokens/s ≈ memory bandwidth ÷ active bytes per token**.
- GPUs offer far more compute than this needs and too little memory for the whole model. A card with many cheap DRAM channels fits the problem better.

## How it works

The card is split into **compute/memory units**. Experts are spread across the DRAM channels, about 50 GB/s each, and every channel works on every token. Each unit holds a MAC (multiply-accumulate) array and two SRAM buffers (A and B). While the array computes from buffer A, the next weights stream from DRAM into buffer B, then the roles swap. Memory stays busy and compute never waits.

```
   DRAM channel 1        DRAM channel 2             DRAM channel N
   (~50 GB/s)            (~50 GB/s)                 (~50 GB/s)
        |                     |                          |
 +------v-------+      +------v-------+           +------v-------+
 | SRAM A | B   |      | SRAM A | B   |    ...    | SRAM A | B   |
 |  (double buf)|      |  (double buf)|           |  (double buf)|
 |  MAC array   |      |  MAC array   |           |  MAC array   |
 +------+-------+      +------+-------+           +------+-------+
        |                     |                          |
        +---------------- on-card interconnect ----------+
                              |
                         PCIe to host PC
                  (token ids in, tokens out)
```

<img src=".docs/research/llm-chip-internals.svg" width="100%" alt="Chip internals: MAC array with SRAM A and B double buffering fed from DRAM">

*The chip: a MAC array fed from two SRAM buffers (A/B) that swap while DRAM streams the next weights.*

**Worked example** (estimate, bandwidth-only ceiling): 20 channels × 50 GB/s = 1 TB/s. A 1T-parameter MoE reads about 16 GB per token, so 1 TB/s ÷ 16 GB ≈ 60 tokens/s. Real designs lose some of this to routing, KV cache reads and chip-to-chip exchange.

## Research scope (Master's)

The full card is a long-term target (1–3T-parameter models at about 20 tokens/s, estimate). The Master's research builds and measures the smallest piece that tests the idea:

- **FPGA prototype of one compute/memory unit**, running a 30B-parameter MoE model such as Qwen3-30B-A3B (~1.5 GB read per token) from one DDR4 channel (~20 GB/s). Target: about 10 tokens/s (estimate).
- **Expert distribution research**: how to place experts across channels so all channels stay busy.
- **Tools to measure expert usage**: log which experts real models pick per token ([`tools/routing/`](tools/routing/)).
- **Drivers that place weights** in the right channels.
- **Energy per token**, measured on the prototype.

Scale-up path: one unit on FPGA → several units and the full PCIe card → ASIC.

## Status

Architecture and design research. Nothing is built yet. All performance figures are estimates from the models in [`tools/perf/`](tools/perf/), not measurements.

## Key documents

- [Visual explainer](index.html): AI side and hardware side from scratch. Clone the repo and open it in a browser (GitHub shows it as source).
- [Specification](.docs/SPEC.md): the current design as short bullets.
- [Roadmap](.docs/research/llm-card-roadmap.md): phases 0–8 with go/no-go gates.
- [Architecture](.docs/research/llm-card-architecture.md)
- [Performance model](.docs/research/compute-at-long-context.md) and [bytes per token](.docs/research/quantization.md)
- [Card variants](.docs/research/card-variants.md)
- [Measuring expert routing](.docs/research/measure-expert-routing.md)
- [Design decisions](.docs/decisions/): D-0001 to D-0017, options weighed and why one won.

## Author

**Hassan Khan**, CTO, Cipherox.

This repository accompanies his research plan for the Waseda University IPS programme.

## AI transparency

AI assistants (Claude) were used for literature search, calculations and checks, and for drafting and organising the research notes in `.docs/`. The project idea, the architecture direction and the design decisions are Hassan Khan's. Every figure is meant to be checked against the cited sources; numbers marked **estimate** or **unverified** in the docs are not confirmed.

## Licence

All rights reserved. Published for reading and academic review only; see [LICENSE](LICENSE).
