# Prior art: what exists or is announced (December 2026)

Question: what competes with, or teaches something to, a PCIe card that holds a 1–3T-parameter MoE model in 768 GB–1.5 TB of LPDDR5X and decodes at ~20 tokens/s for one user?

Terms (first use):
- **MoE**: mixture of experts. Only a few "experts" run per token, so active parameters are far fewer than total.
- **Decode / batch 1**: generating one token at a time for one user. Memory-bandwidth bound.
- **tok/s**: tokens per second.
- **LPDDR5X**: low-power DRAM used in phones and laptops. Cheap per GB, narrow buses (32-bit per package channel).
- **HBM**: high-bandwidth memory. Stacked DRAM next to the chip. Very fast, small, expensive.
- **SRAM**: memory on the compute chip. Fastest, tiny (hundreds of MB).
- **GDDR**: graphics DRAM, between LPDDR and HBM in speed and cost.

Rules for this file: every number is either linked to a source or marked **estimate** or **unverified**. "Vendor claim" means the seller published it and nobody independent checked it.

## Our card (reference row)

- Source: `.docs/SPEC.md`, `.docs/research/pricing-2026-12.md`. All **estimates**.
- Baseline: 768 GB LPDDR5X, ~550 GB/s, ~90 W, ~$21.7k at 1k units (about $28/GB).
- Aspirational: 1.5 TB, ~1.1 TB/s (32 buses), ~40 tok/s ceiling.
- Target: ~20 tok/s on a 1T-parameter MoE at 4-bit, batch 1.
- Bandwidth per GB of capacity: 550 / 768 = 0.72 GB/s per GB. This ratio is the key design number; compare below.

## Comparison table

How to read it:
- "tok/s" is decode at batch 1 on a large MoE, only where published. "n/p" = not published.
- $/GB = price ÷ capacity, computed here. Price of a whole computer includes CPU, storage, case.
- Rows marked (v) are vendor claims. Rows marked (u) are unverified or conflict between sources.

### Local and desktop

| Product | Memory | Bandwidth | Power | Price | Measured tok/s (large MoE, batch 1) | Availability |
|---|---|---|---|---|---|---|
| **Our card** (estimate) | 768 GB–1.5 TB LPDDR5X | ~550 GB/s–1.1 TB/s | ~90 W | ~$21.7k card only; ~$28/GB | target ~20 on 1T | not built |
| Mac Studio M3 Ultra 512 GB | 512 GB unified LPDDR5 | ~800 GB/s ([source](https://dev.to/someoddcodeguy/m3-ultra-mac-studio-512gb-prompt-and-write-speeds-for-deepseek-v3-0-671b-gguf-q4km-for-those-47hi) cites 800) | ~400 W peak (u) ([source](https://hardware-corner.net/studio-m3-ultra-running-deepseek-v3)) | $22,299 incl. computer; ~$44/GB ([pricing note](pricing-2026-12.md)) | DeepSeek V3-0324 4-bit, MLX: 21.1 at 69-token prompt, 17.8 at 1.1K, 5.8 at 15.8K context ([source](https://hardware-corner.net/studio-m3-ultra-running-deepseek-v3)). llama.cpp Q4_K_M: ~6.2 ([source](https://dev.to/someoddcodeguy/m3-ultra-mac-studio-512gb-prompt-and-write-speeds-for-deepseek-v3-0-671b-gguf-q4km-for-those-47hi)) | on sale |
| Mac Studio M5 Ultra 512 GB (announced 2026-08-25) | 96/256/512 GB unified | 1.2 TB/s ([source](https://pinggy.io/blog/self_hosting_llms_on_512gb_m5_ultra_mac_studio/)) | n/p | 96 GB $5,499; 512 GB config from $22,299 ([TechRepublic](https://www.techrepublic.com/article/news-apple-mac-studio-512gb-ram-price-specs/)); first 512 GB units reported around Dec 3 (u) ([TweakTown](https://www.tweaktown.com/news/114370/apple-wants-dollars15500-for-512gb-of-ram-in-the-m5-ultra-mac-studio-a-maxed-out-unit-costs-dollars29799/index.html)) | none measured. Scaled guess ~25 (R1), ~29 (V3): **estimate**, from the 1.46x bandwidth ratio ([source](https://pinggy.io/blog/self_hosting_llms_on_512gb_m5_ultra_mac_studio/)) | orderable since Oct 28 (u) |
| AMD Ryzen AI Max+ 395 (Strix Halo) 128 GB, incl. Ryzen AI Halo box | 128 GB LPDDR5X | 256 GB/s ([source](https://wccftech.com/forget-nvidia-dgx-spark-amd-strix-halo-mini-pc-delivers-the-same-power-for-half-the-price/)) | n/p | Halo box $3,999 ([Tom's Hardware](https://www.tomshardware.com/desktops/mini-pcs/amd-challenges-nvidias-dgx-spark-with-usd3-999-ryzen-ai-halo-with-windows-11-support-strix-halo-desktop-undercuts-nvidia-by-usd700-packs-128gb-of-unified-memory)); mini PCs ~$3.4k; ~$27–31/GB | too small for DeepSeek/Kimi. gpt-oss-120b (MoE, 117B): ~34 ([source](https://www.mindstudio.ai/blog/128gb-ai-desktop-comparison/), u) | on sale. Successor ("Medusa Halo") not announced; only forum speculation |
| NVIDIA DGX Spark (GB10) 128 GB | 128 GB LPDDR5X | 273 GB/s ([source](https://wccftech.com/forget-nvidia-dgx-spark-amd-strix-halo-mini-pc-delivers-the-same-power-for-half-the-price/)) | n/p | $6,950 now (was $3,999 at launch); 64 GB model $4,999 ([HWBusters](https://hwbusters.com/news/nvidia-dgx-spark-64gb-arrives-at-4999-as-the-128gb-model-jumps-to-6950/)); ~$54/GB | gpt-oss-120b: ~39–59 (range across tests, u) ([source](https://www.mindstudio.ai/blog/128gb-ai-desktop-comparison/)). Too small for 671B+ | on sale |
| NVIDIA DGX Station (GB300) | 496 GB LPDDR5X (396 GB/s) + 252 GB HBM3e (7.1 TB/s) = 748 GB ([NVIDIA docs via search](https://docs.nvidia.com/dgx/dgx-station-development-guide/latest/overview.html)) | 396 GB/s CPU side; 7.1 TB/s GPU side | n/p | ~$91k–$100k, vendor-listed ([Pi3g](https://pi3g.com/?p=31780), [TechRadar](https://techradar.com/pro/nvidia-gb300-dgx-station-desktop-pc-goes-on-sale-for-almost-usd91-100-7x-costlier-than-a-256gb-ram-mac-studio-m5-ultra-but-with-748gb-ram)); ~$120–135/GB | n/p | orderable, shipping reported Q4 2026 (u) |
| RTX PRO 6000 Blackwell 96 GB | 96 GB GDDR7 | ~1.8 TB/s (**unverified**, from memory of public spec) | ~600 W (**unverified**) | $16,000 ([TechPowerUp](https://www.techpowerup.com/351549/nvidia-rtx-pro-6000-blackwell-96-gb-gpu-now-costs-usd-16-000)); ~$167/GB | n/p alone; holds attention and shared layers in hybrid rigs (see EPYC row) | on sale |
| RTX 5090 32 GB | 32 GB GDDR7 | ~1.8 TB/s (**unverified**) | ~575 W (**unverified**) | ~$4.5k; ~$141/GB ([pricing note](pricing-2026-12.md)) | n/p. 1T MoE needs ~20 cards to hold weights at 4-bit (**estimate**) | on sale |
| EPYC 9005, 12-channel DDR5-6400 + 1 GPU (llama.cpp / ik_llama / KTransformers) | 768 GB DDR5 in the tested build | 614 GB/s theoretical ([AMD](https://docs.amd.com/api/khub/documents/Yj_89l4QRPN9Oq91d2a5tQ/content)) | n/p | n/p; DRAM alone at $8–21/GB contract LPDDR-class pricing implies $6k–16k for 768 GB (**estimate**) | Kimi K2.5 (1T) Q4_K_S, CPU only, EPYC 9175F: 12.9 at 8K, 10.3 at 16K; Q4_K_M at 32K: ~2.1–2.4 (confounded by quant change). With GPU doing attention (ik_llama hybrid, RTX PRO 6000): ~19.6 ([source](https://website-7t7.pages.dev/en/docs/tech/llm-research/kimi-k2-5-1t-cpu-inference-and-long-context)). Older: DeepSeek V3/R1, 1 GPU + 2 Xeons: 4.7 (paper) to 14 peak (project post) ([KTransformers](https://kvcache-ai.github.io/ktransformers/en/DeepseekR1_V3_tutorial.html)) | commodity |

### Accelerator products and startups

| Product | Memory | Bandwidth | Power | Price | Published large-model speed | Availability |
|---|---|---|---|---|---|---|
| **Qualcomm Cloud AI 100 Ultra** (card) | 128 GB LPDDR4x ECC, 576 MB SRAM | 548 GB/s | 150 W | not public | no large-MoE number. Llama-2-70B 11.2 tok/s on a throughput-matched multi-card setup, not a single-card figure ([paper](https://arxiv.org/html/2507.00418v3)) | shipping since 2024 |
| **Qualcomm AI200** (rack) | 768 GB LPDDR per card, 43 TB per 56-card rack | per card not published. Rack footnote "0.414 PB/s" would be ~7.4 TB/s per card: **unverified, implausible for LPDDR, do not use** | per card n/p; rack 140 kW (Qualcomm) or 160 kW (press) | n/p | none | announced for 2026, page says "contact sales" (u) |
| Qualcomm AI250 | n/p. Claims "near-memory computing" and >10x effective bandwidth vs prior generation (v) | n/p | n/p | n/p | none | announced for 2027 |
| Positron Asimov | LPDDR5X on package, 864 GB per chip, 2.3 TB with CXL (The Register). Other outlets say 288 GB–2.3 TB (u) | ~3 TB/s peak; 2.76 TB/s "realizable" (v) | ~400 W per chip | n/p | none | announced; shipping 2027 (u) |
| Positron Atlas | HBM, FPGA-based | n/p | n/p | n/p | none | deployed on a cloud provider (JPR) |
| Groq (LPU, then NVIDIA "Groq 3 LPU") | SRAM only. ~230 MB per original chip (**unverified**). Newer rack: 256 LPUs = 128 GB SRAM, ~500 MB/chip, derived (u) | SRAM-class (very high) | n/p | n/p | Llama-2-70B 241 tok/s (old). No DeepSeek/Kimi number found | NVIDIA licensing deal Dec 2025; shipments planned Q3 2026 (u) |
| Cerebras CS-3 | wafer-scale SRAM; weights spread over many systems | SRAM-class | n/p | n/p | Kimi K2.6 (1T): 981 tok/s per user, independently measured by Artificial Analysis; ~20 CS-3 systems (u) ([VentureBeat](https://venturebeat.com/technology/cerebras-says-its-chips-run-a-trillion-parameter-ai-model-nearly-7-times-faster-than-gpu-clouds)) | cloud service |
| SambaNova SN40L / SN50 | per chip: ~520 MiB SRAM + 64 GiB HBM + up to 1.5 TiB DDR ([paper](https://arxiv.org/html/2405.07518v2)) | HBM ~1.8 TB/s, DDR ~200 GB/s (both **unverified**) | n/p | n/p | DeepSeek-R1 671B: 198 tok/s per user on 16 chips (v), ~195 measured by Artificial Analysis ([BusinessWire](https://www.businesswire.com/news/home/20250213759244/en/SambaNova-Launches-the-Fastest-DeepSeek-R1-671B-with-the-Highest-Efficiency)) | SN40L cloud; SN50 announced Feb 2026, H2 2026 (u) |
| Tenstorrent Galaxy Blackhole | 32 chips x 32 GB GDDR6 = ~1 TB per Galaxy | 16 TB/s per Galaxy | n/p | $110k (The Register) or $160k (Tenstorrent site): conflict; $110–160/GB | DeepSeek V3: up to 300 tok/s per user, batch 8–64, node count not stated (v) ([The Register](https://theregister.com/2026/04/28/tenstorrent_galaxy_blackhole_ai_servers_ga)) | generally available since 2026-04-28 |
| Tenstorrent QuietBox 2 | 4 chips, 128 GB GDDR6 | n/p | n/p | $9,999 expected; ~$78/GB ([IEEE Spectrum](https://spectrum.ieee.org/ai-workstation-looks-like-pcs)) | Llama 3.1 70B 476 tok/s (not an MoE) | announced |
| d-Matrix Corsair | 2 GB on-chip + up to 256 GB off-chip per card | n/p off-chip; "150 TB/s" on-chip (v) | n/p | n/p | Llama3-8B only | early access (2025) |
| d-Matrix Raptor (3D DRAM) | 32 GB per stack | >100 TB/s (v) | n/p | n/p | projection only | pre-production, test silicon ([Tom's Hardware](https://www.tomshardware.com/tech-industry/semiconductors/d-matrix-stacks-its-ai-accelerator-directly-on-custom-dram-for-100-tbs-per-card)) |
| Furiosa RNGD | 48 GB HBM3, 256 MB SRAM | 1.5 TB/s | 180 W | n/p | none for 671B | shipping ([Furiosa](https://furiosa.ai/rngd)). Server: 8 cards, 384 GB, 3 kW |
| Rebellions REBEL-Quad | 144 GB HBM3E | ~4.8 TB/s (u) | 300 W or 600 W (sources conflict) | n/p | Llama 3.3 70B demo only | production timing unverified ([STH](https://www.servethehome.com/rebellions-rebel-quad-ucie-and-144gb-hbm3e-accelerator-at-hot-chips-2025/)) |
| Etched Sohu | n/p | n/p | n/p | n/p | vendor claims only | not shipping in volume per most sources (u) |
| Hailo-10H | 4–8 GB LPDDR4/4X | n/p | edge, few W | n/p | small models only | in production ([Microchip](https://www.microchip.com/en-us/product/hailo-10h)) |
| EnCharge EN100 | n/p (no 128 GB LPDDR confirmation found) | n/p | n/p | n/p | none published | early access |

## Where our card sits

### $/GB
- Ours: ~$28/GB (estimate). Floor is set by LPDDR5X contract price ($8–21/GB, [source](https://wccftech.com/mobile-dram-prices-expected-to-increase-by-100-quarter-over-quarter-as-long-term-agreements-now-getting-signed-at-prices-as-high-as-21-gb/)) because DRAM is ~70% of our cost.
- Beats: Mac Studio ~$44/GB, DGX Spark ~$54, QuietBox 2 ~$78, Galaxy ~$110+, DGX Station ~$120+, RTX PRO 6000 ~$167.
- Ties: Strix Halo ~$27–31/GB, but only 128 GB.
- Caveat: our price is a card only. A Mac price includes the whole computer.
- Caveat: Mac prices are real list prices. Ours is a 1k-unit estimate before any silicon exists.

### GB/s
- Ours ~550 GB/s (baseline), ~1.1 TB/s if 32 buses route.
- Loses to: M5 Ultra 1.2 TB/s, M3 Ultra ~800 GB/s, every HBM/GDDR part.
- Beats: DGX Spark 273, Strix Halo 256, DGX Station CPU side 396, and Qualcomm AI 100 Ultra 548 (equal at baseline).
- Capacity-per-bandwidth: Qualcomm AI 100 Ultra has 4.3 GB/s per GB (548/128). We have 0.72 (550/768). Positron Asimov has ~3.2 (2.76 TB/s / 864 GB, estimate). Our design trades bandwidth per GB for cheap capacity. That works only for MoE, where each token touches a small slice of the weights.

### tok/s
- Rule of thumb: tok/s ≈ bandwidth ÷ bytes of active weights read per token.
- Check against Mac: DeepSeek V3 has ~37B active parameters (**unverified here, public model card**), ~18.5 GB per token at 4-bit. 800 GB/s ÷ 18.5 GB = ~43 tok/s ceiling. Measured 21 at short context. That is ~48% efficiency (estimate).
- Our target: 550 GB/s ÷ ~16 GB per token (SPEC worked example) = ~34 ceiling, target 20 = ~58% of ceiling. Assumes more efficiency than the best Mac measurement. Treat as a risk.
- Long context hurts everyone: Mac falls from 21 to 5.8 tok/s at 15.8K context. EPYC falls from ~13 to ~2 at 32K. This matches our own finding that attention compute and KV-cache reads dominate past ~40K (see `compute-at-long-context.md`).
- 1T-class models do not fit a 512 GB Mac at 4-bit (Kimi K2.7-Code needs ~641 GB, per [source](https://pinggy.io/blog/self_hosting_llms_on_512gb_m5_ultra_mac_studio/)). Our niche is "1–3T on one box". The M5 Ultra covers 671B-class at similar money with likely higher tok/s.

## Closest analogs

### Qualcomm Cloud AI 100 Ultra and AI200 (closest)

What it is:
- PCIe card, 4 SoCs, 128 GB LPDDR4x, 548 GB/s, 150 W, PCIe Gen4 x16, 7 nm, ECC DRAM ([Qualcomm](https://www.qualcomm.com/artificial-intelligence/data-center/cloud-ai-100-ultra)).
- Each SoC has 4 LPDDR4x channels, 64-bit wide, ~2.1 GHz. That is 32 GB and ~137 GB/s per SoC; the Pro card (1 SoC, 32 GB, 137 GB/s, 75 W) is the same building block.
- 576 MB SRAM on the card. Peak 870 TOPS INT8 (v).
- Qualcomm says one card holds a ~100B-parameter model; larger models use several cards (2023 launch claim, v).
- Shipping since 2024. Real products, so the LPDDR-card concept is proven.

What it did not do:
- No published speed on any large MoE. Public evidence is 70B-class dense models.
- Bandwidth per GB is high (4.3), so large dense models fit but 100B+ MoE capacity is capped at 128 GB per card.

AI200 (announced for 2026) and AI250 (2027):
- AI200: 768 GB LPDDR per card, 56 cards per rack, 43 TB per rack, PCIe 6.0 scale-up, Ethernet (RoCE) scale-out, liquid cooling, models up to 10T parameters, 128K context claimed ([Qualcomm](https://www.qualcomm.com/data-center/products/qualcomm-dragonfly-ai200)).
- Per-card bandwidth and power are not published. A trade-press author guesses ~250 W per card and LPDDR5 vs LPDDR6X for AI250: both **guesses** ([The Next Platform](https://www.nextplatform.com/ai/2025/10/28/how-qualcomm-can-compete-with-nvidia-for-datacenter-ai-inference/1655516)).
- AI250: "near-memory computing", >10x effective bandwidth (v, baseline unspecified).
- Meaning: a major vendor reached the same capacity (768 GB per card) on LPDDR. It validates our baseline capacity. It is rack-scale, liquid-cooled, not a home card, and it is the direct data-center sibling of our idea.

Takeaways:
- Copy: many narrow LPDDR channels per SoC, ECC, PCIe host link, "model sized to card, scale by cards" story.
- Copy: publish bandwidth and tok/s on a named MoE. Qualcomm did not, and it leaves buyers guessing.
- Avoid: LPDDR4x. We use LPDDR5X (up to 10.7 Gbps per pin, [Samsung](https://wccftech.com/samsung-lpddr5x-10-7-gbps-fastest-on-market-32-gb-capacities-per-package/)).
- Avoid: rack-only delivery. Home use needs air cooling and ~90 W.

### Positron Asimov

- LPDDR5X on package, 864 GB per chip, expandable to 2.3 TB via CXL (a memory-expansion bus over PCIe); CXL adds only ~256 GB/s (32 PCIe 3.0 lanes) ([The Register](https://tollbit.theregister.com/2026/02/04/positron_hbm_no_need/)).
- ~3 TB/s peak, claims ~90% realized vs ~30% for GPUs (v). ~400 W. Shipping 2027 (u).
- 512x512 systolic array at 2 GHz. Chip-to-chip 16 Tbps, mesh. 4 chips = one "Titan" system.
- Same bet as ours: LPDDR instead of HBM for capacity and cost. They run it at 400 W, data-center scale, and target many users. We target one user at 90 W.
- Lesson: the realized-bandwidth claim (90%) is the number to beat. Our model assumes ~58%. Their claim is unverified.
- Lesson: expansion over a narrow bus (CXL at 256 GB/s) is a second tier, not the main tier. This matches our rule "flash/host tier is install-only".

### SRAM-first designs (Groq, Cerebras, d-Matrix)

- They win tok/s by orders of magnitude (Cerebras Kimi K2.6: 981 tok/s per user; Tenstorrent 300) by spreading weights over many chips.
- Cost: ~20 CS-3 systems for 1T parameters; 256 Groq LPUs hold only 128 GB. Not a one-user home product (**derived**, from the figures above).
- Lesson: they show that more bandwidth per GB gives more tok/s, but the cost per GB is far above ours. We stay on LPDDR for cost per GB and accept ~20 tok/s.

### Three-tier memory (SambaNova SN40L)

- SRAM, 64 GB HBM, up to 1.5 TB DDR per chip. DDR holds many models; HBM holds the active one; models load DDR to HBM above 1 TB/s per node ([paper](https://arxiv.org/html/2405.07518v2)).
- Lesson: a small fast tier plus a big slow tier works when the slow tier only streams. For us, SRAM A/B double-buffering plays that role (SPEC, Tier 0).
- Lesson: they reach ~198 tok/s on 671B only by spending 16 chips. Capacity-per-chip is not their strength.

### GDDR rigs (Tenstorrent)

- 32 GB GDDR6 per chip, 1 TB per Galaxy, $110k–160k.
- Open software stack; reviews describe the software as the weak point ([The Register review](https://www.theregister.com/2025/11/27/tenstorrent_quietbox_review/)).
- Lesson: hardware is not enough; budget for the software stack early (our FPGA-first ladder in D-0005 already does).

### HBM cards (Furiosa, Rebellions)

- HBM cards cap at 48–144 GB per card at 180–600 W. They win on speed per card but cannot hold a 1T model on one card at any sane price.
- HBM3E costs $13–18/GB contract, ~$58/GB spot ([pricing note](pricing-2026-12.md)), about 1–3x our LPDDR price per GB while giving higher bandwidth per GB. The trade is clear and we sit on the capacity side.

### Edge chips (Hailo-10H, EnCharge EN100)

- 4–8 GB LPDDR, few watts. Too small to matter for this question. No lessons on memory scale.

## Design choices: copy or avoid

Copy:
- LPDDR as the main tier (Qualcomm, Positron). Proven in shipping or announced silicon.
- Many independent narrow channels, each owned by one compute block (Qualcomm 4x64-bit per SoC; our pod = 1x32-bit bus).
- ECC on DRAM (Qualcomm). Needed for 1 TB of weights over years of use.
- Small fast on-chip tier, double-buffered (SambaNova, our SRAM A/B).
- Publish measured tok/s per named model at batch 1 and at long context (the Mac and EPYC numbers show context collapse; hiding it would be a mistake).
- Attention on a dedicated compute path (EPYC + GPU hybrid reached ~19.6 tok/s vs ~13 CPU-only, [source](https://website-7t7.pages.dev/en/docs/tech/llm-research/kimi-k2-5-1t-cpu-inference-and-long-context)). This matches our MAC array sized for 128K.
- Open, standard host path (PCIe) and a thin API; Qualcomm and Tenstorrent both fight their software stacks.

Avoid:
- LPDDR4x or any bandwidth class below ~8.5 Gbps per pin.
- Expansion tiers on a narrow bus for the hot path (CXL at 256 GB/s).
- Selling only at rack scale with liquid cooling.
- Promising "realized bandwidth" figures (90%) before a measured trace (our open question: expert-cache hit rate and real MAC utilisation).
- Unified-memory CPU+GPU designs where weights compete with the OS for the same pool (Mac, Spark). Our card owns its DRAM.

## Open points for later

- No independent tok/s exists for AI200, Asimov, M5 Ultra on 1T-class models as of 2026-12. Re-check in 2027.
- The AI200 rack footnote bandwidth (0.414 PB/s) needs a primary-source check before anyone cites it.
- Verify DGX Station price when NVIDIA publishes one; current numbers are reseller listings.
- Verify RTX 5090 / PRO 6000 bandwidth and power against vendor spec sheets (not fetched here).
- Verify DeepSeek V3 active-parameter count (37B) and Kimi K2 count (32B) against model cards.
