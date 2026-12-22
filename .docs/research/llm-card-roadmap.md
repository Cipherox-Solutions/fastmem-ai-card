# LLM PCIe card — roadmap from idea to silicon

Each phase ends with a go/no-go gate. A phase only starts when the previous gate passes. Architecture: [llm-card-architecture.md](llm-card-architecture.md).

The hardware fixes what is possible (bit widths, buffer sizes, channel count, DMA engines). Software and firmware decide how it is used (KV placement, expert caching, prefetch). So the hardware stays flexible and policies live in software.

## Phase 0 — Targets and analytical model

- Fix the targets: model class (start with ~0.5T; Kimi K3 class is the stretch goal), tokens/s, context length, power, card cost.
- Build a Python calculator: model size, active parameters, bits per weight, channels, bandwidth, hit rate → tokens/s, capacity, power, memory cost.
- **Gate:** a configuration exists that meets the targets on paper.

## Phase 1 — Measure expert routing on real models

- Run small open MoE models on a PC (e.g. OLMoE-1B-7B, Qwen3-30B-A3B, DeepSeek-V2-Lite) with Hugging Face transformers or llama.cpp.
- Log the router's expert choices per layer and per token over realistic chats, code and long documents.
- Compute:
  - Expert reuse between consecutive tokens.
  - Cache hit rate vs. cache size for LRU, LFU and frequency-pinned policies.
  - Prefetch accuracy: how well the current hidden state predicts the next layer's experts.
  - Load balance across chips when experts are striped.
- Repeat on one large model (DeepSeek or Kimi class) on rented GPUs to check the numbers scale.
- Tools: `tools/routing/`. How to rent the GPU server and what it costs: [rent-gpu.md](rent-gpu.md).
- **Gate:** the hit rate decides the design. A high hit rate allows the cheaper flash + DRAM-cache card; a low one needs the whole model in DRAM.

## Phase 2 — Number formats and accuracy

- Measure quality loss (perplexity, standard benchmarks) for 4-bit and ~2-bit or ternary weights, and 8-bit or 4-bit KV cache.
- Pick the formats the hardware supports natively, including the group size for scales.
- **Gate:** the chosen formats lose less than an agreed quality threshold.

## Phase 3 — Trace-driven system simulation

- Feed the Phase 1 routing traces into a simulator of the whole card:
  - Python event model first: chips, channels, SRAM double buffer, interconnect.
  - DRAM timing: Ramulator 2 or DRAMsim3.
  - Flash tier: MQSim.
  - Compute array: SCALE-Sim or Timeloop, with Accelergy for energy.
  - Multi-chip and multi-card traffic: ASTRA-sim.
  - LLMCompass for a cross-check of whole-model estimates.
- Sweep: chip count, channels per chip, SRAM size, DRAM size vs. flash cache, interconnect bandwidth, 1 vs. 2 cards.
- **Gate:** the simulated tokens/s meets the target with margin. This fixes the architecture spec.

## Phase 4 — RTL design and verification

- Write the chip in SystemVerilog (or gatescript for the parts it covers): PE, MAC array, dequantizer, vector unit, SRAM buffers, DMA, sequencer and router.
- Write a bit-exact Python golden model of one transformer layer.
- Verify with Verilator + cocotb against the golden model: one layer, then a full small model.
- Use formal checks (Yosys / SymbiYosys) on the control logic: FIFOs, arbiters, DMA handshakes.
- **Gate:** the RTL produces the golden model's tokens on a small model.

## Phase 5 — FPGA prototype

- Put a scaled-down card on an FPGA board with real memory and PCIe:
  - Small budget: a board with DDR4 runs a tiny MoE (OLMoE class) at low speed.
  - Real test: an HBM board (e.g. AMD Alveo U55C, ~460 GB/s, 16 GB) runs a small MoE at speed.
- Build the PCIe driver and host runtime, and run real prompts end to end.
- Measure tokens/s, bandwidth use, hit rate and power, then calibrate the Phase 3 simulator against them.
- **Gate:** the measured numbers fall within ~20% of the simulator's, so its predictions for the full card can be trusted.

## Phase 6 — Software stack

- Model compiler: weight layout, expert striping across chips and channels, quantization.
- Runtime: scheduler, expert cache and prefetch policies, KV cache manager.
- Integration: a backend for llama.cpp or a similar runtime, so existing apps work unchanged.
- **Gate:** a standard open model loads and runs on the card with no hand tuning.

## Phase 7 — Board and system design

- Card form factor, power delivery (12 V from the slot and auxiliary connectors down to the core and memory voltages), thermals, DRAM layout, clock distribution, chip-to-chip links, multi-card support.
- Signal and power integrity simulation before fabrication.
- **Gate:** the board design passes power, thermal and signal-integrity checks. The hardware description language in [hardware-description-language-concept.md](hardware-description-language-concept.md) could take its first real use here.

## Phase 8 — ASIC path

- Test chip on an open process (SkyWater SKY130 or GF180, OpenLane/OpenROAD) for the PE array and SRAM blocks.
- Multi-project-wafer shuttle on a commercial node (via a broker such as Europractice or MOSIS) for a near-real compute chip.
- Full tape-out only after the test chip, the FPGA card and the simulator all agree.
- **Gate:** silicon measurements match the simulator.

## Main risks

- Expert hit rate too low → the full model must sit in DRAM → card cost.
- DRAM cost at 1–1.5 TB.
- KV reads at long context eat into bandwidth.
- The software stack is as much work as the chip.
- New models change the architecture (expert count, attention type) during the project.
