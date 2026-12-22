# Host software and links

How people would use the card (part A), and what the PCIe link and the chip-to-chip links must do (part B).

Conventions:
- Every number is either followed by a source link, or marked **estimate** (our own arithmetic or judgement) or **unverified** (from memory or a weak source; check before relying on it).
- Terms are defined where first used.
- Project numbers (594 GB per pass, 61 layers, 14 KB hidden vector, 70 KB KV per token) come from `.docs/SPEC.md`, `llm-card-architecture.md` and `compute-at-long-context.md`.

## Summary

- Decode traffic over PCIe is tiny (bytes per token). PCIe speed only matters for model install and for the optional host-GPU prefill path.
- Prototype software: a small host runtime library plus our own OpenAI-compatible server. No framework backend yet.
- Product software: the same runtime library, then thin adapters: a vLLM platform plugin first, a llama.cpp (ggml) backend second. Ollama and LM Studio follow from llama.cpp only if the backend is merged upstream (unverified).
- Chip-to-chip links need very little bandwidth (~0.1 GB/s per chip). What matters is latency of each exchange, and who sequences it. Keep it in hardware, not host software.
- Latency budget: ~20 µs per exchange keeps exchanges under 5% of a 50 ms token (estimate, derived below).

---

# Part A: host software stack

## A1. What the host has to do

The card runs the whole model. The host is a thin client:

1. Tokenize text into token ids (host CPU; tokenizer comes with the model).
2. Apply the chat template (host).
3. Send token ids to the card (bytes).
4. Receive the next token id (or top-k logits, see below).
5. Detokenize and stream text to the client over HTTP.
6. Manage sessions: KV cache save/restore (prefix cache, D-0012), model load, status.

Sampling choice:
- Sampling on the card: host receives 4 bytes per token. Simple. No grammar-constrained output, no logit bias.
- Logits to the host: a 160K-token vocabulary at 2 bytes is ~320 KB per token, ~6.4 MB/s at 20 tok/s (**estimate**, vocabulary size is an assumption). Trivial for PCIe. Lets the host run any sampler (grammar, JSON schema, penalties).
- Recommendation: card returns top-k (for example 64) logits by default plus an on-card greedy/temperature sampler for the fast path. Design the command format for both from the start.

## A2. Inference frameworks: how hard is a backend?

### llama.cpp / ggml

- ggml is the tensor library under llama.cpp. A backend plugs in through four interface layers in [`ggml-backend-impl.h`](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/ggml/src/ggml-backend-impl.h) (read on 2026-12-15):
  - **Registry** (`ggml_backend_reg_i`): name, device count, get device.
  - **Device** (`ggml_backend_device_i`): name, description, memory, type, properties, `init_backend`, `get_buffer_type`, `supports_op`, `supports_buft`. Optional: host buffer type, `buffer_from_host_ptr`, `offload_op`, events.
  - **Buffer type and buffer**: allocate a buffer on the device; `set_tensor`, `get_tensor`, `get_base`, `clear` (plus optional copy, memset, init).
  - **Backend** (`ggml_backend_i`): `get_name`, `free`, `graph_compute` required. Async copy, `synchronize` and events are optional.
- The device and registry interfaces came from [llama.cpp PR 9707](https://huggingface.co/spaces/natasa365/whisper.cpp/commit/1bdb50a02435f97942ee485668ea6e6de8dfd0cb) (mirror; search result description only). The API changes over time; always read the current header.
- How the scheduler uses it: llama.cpp builds a compute graph (`ggml_cgraph`) per batch. The scheduler asks each device `supports_op` for every node and splits the graph into pieces per backend. Unsupported ops fall back to the CPU backend.
- How existing backends are shaped:
  - CUDA, Vulkan, SYCL, CANN (Huawei Ascend NPU): implement many individual ops as kernels. Large effort, because each op needs a kernel. Source for the list: [search results on the NPU backends](https://github.com/ggml-org/llama.cpp/commits) (weak); see also the [OpenVINO backend write-up](https://medium.com/openvino-toolkit/openvino-lands-in-llama-cpp-run-gguf-models-on-intel-cpu-gpu-and-npu-d6fca1d633e8) and the [Hexagon NPU backend PR 16547](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/16547/overview).
  - OpenVINO and Hexagon: translate the ggml graph into the vendor runtime's own graph or kernels. These are the closest models for a "whole-graph" accelerator.
  - RPC backend ([README](https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md)): a local backend that forwards tensors and graphs over TCP (optionally RDMA) to `ggml-rpc-server`. The README calls it a proof of concept, "fragile and insecure". Useful as a template for a "backend that talks to a separate runtime", not as a product path.
- Fit to our card:
  - Our card does not execute ggml ops one by one. It runs a fixed, pre-compiled model program with weights resident in card DRAM. The ggml per-op model (`set_tensor` of activations, `graph_compute` per split) is a poor match.
  - Workable design: one device whose buffer type holds only the KV/activation staging; `supports_op` returns true only for the whole-model "decode step" pattern; `graph_compute` recognises the graph and calls our runtime `decode(token)`. This is fragile when llama.cpp changes graph building.
  - Cleaner design: a new "model architecture" path in llama.cpp that bypasses graph building and calls the runtime. Needs upstream agreement; unverified that maintainers would accept it.
  - **Effort (estimate):** weeks for a prototype that runs one model; months to keep it merged. Hardest part is maintenance, not the first version.
- Slides on building a new ggml backend for a novel accelerator exist ([FOSDEM 2025 talk](https://fosdem.org/2025/events/attachments/fosdem-2025-5122-building-a-new-ggml-backend-how-challenges-and-opportunities-with-novel-accelerators/slides/237630/fosdem-20_7glU3AG.pdf)). I could not open the PDF. A search summary lists the steps: register backend, scan for supported ops, accept tensors, execute ops, return results. **Unverified: read the slides.**

### Ollama and LM Studio

- Ollama runs inference on ggml. It has a llama.cpp runner and a newer Go engine, both sending graphs to a shared ggml backend ([Ollama blog](https://ollama.com/blog/multimodal-models); third-party analyses, [architecture write-up](https://jonathanding.github.io/llm-learning/en/articles/ollama-architecture)). It also added an MLX engine for Apple silicon in 2026 ([write-up](https://lilting.ch/en/articles/ollama-mlx-apple-silicon-preview)); this shows Ollama can add a non-ggml engine, but it was done by the Ollama team for a platform with many users.
- Consequence: Ollama gets our card only if the ggml backend is in the ggml version Ollama bundles, or Ollama adds an engine for us. **Unverified**: how Ollama discovers third-party backends; assume it does not.
- LM Studio: closed-source app using llama.cpp-based "runtimes". **Unverified** whether third parties can ship a runtime.
- Practical route: our server speaks the OpenAI API, and Ollama/LM Studio-style UIs that accept an OpenAI-compatible endpoint (many do) work without a backend. Check each UI before promising.

### vLLM

- vLLM has a supported **platform plugin** route for out-of-tree hardware ([plugin docs](https://docs.vllm.ai/en/latest/design/plugin_system/), [hardware plugin blog](https://vllm.ai/blog/2025-05-12-hardware-plugin)):
  - Discovery: Python entry point group `vllm.platform_plugins`; the function returns the platform class name, or `None` if the card is absent.
  - Platform class: `_enum` (usually `OOT`), `device_type`, `device_name`, `check_and_update_config` (must set `worker_cls`), `get_attn_backend_cls`, `get_device_communicator_cls`.
  - Worker class (`WorkerBase`): `init_device`, `initialize_cache`, `load_model`, `get_kv_cache_layer_configs`, `determine_available_memory`, `initialize_from_config`, `execute_model`.
  - Attention backend class. Triton ops are not supported in custom plugins.
  - Plugin authors must track vLLM releases; interfaces change (deprecations listed in the docs).
- A Tenstorrent plugin ([vLLM blog, 2026-09](https://vllm.ai/blog/2026-09-07-vllm-tt-plugin)) is the closest template:
  - Plugin carries no model code; the runtime (their TT-Metal) supplies the model implementations.
  - It swaps in its own worker and scheduler through config fields; nothing device-specific lives in vLLM core.
  - Prefill and decode never share a step; no speculative decoding, LoRA or multi-host at launch.
  - It requires a from-source vLLM build against one vLLM version (0.26.0 at that date).
- Fit to our card: good. Our `execute_model` forwards token ids to the runtime and returns tokens. We ignore vLLM's paged KV blocks (the card manages KV). One user, so no batching benefit; vLLM brings the OpenAI server, tokenizer, chat templates, tool-call parsing, structured output.
- **Effort (estimate):** 2–4 weeks for a working plugin once the runtime library exists; ongoing cost to track vLLM versions. Risk: vLLM code paths that assume torch tensors on the device (sampling, logits processors). The TT plugin shows these can be replaced.

### SGLang

- SGLang has a platform plugin system for out-of-tree hardware: entry point group `sglang.srt.platforms`, selected with `SGLANG_PLATFORM` ([SGLang plugin docs](https://docs.sglang.io/docs/hardware-platforms/plugin)). I read only the search summary, not the page. **Unverified details.**
- Same shape as vLLM; lower priority. SGLang's strengths (prefix-tree cache, structured output) overlap with what the card's own prefix cache does.

### OpenAI-compatible API server

- Needed in every path. Minimum surface: `/v1/chat/completions` (streaming via server-sent events), `/v1/completions`, `/v1/models`.
- Cheapest first: a small Python server (FastAPI-style) over our runtime library, with the model's chat template and tokenizer from Hugging Face files. Estimate: days.
- Later: reuse vLLM's server through the plugin (tool calls, reasoning-content parsing for thinking models).

## A3. Driver

### Linux

Options:
- **VFIO user-space driver** (`vfio-pci` binds the device; a user program maps BARs and sets up DMA buffers through the IOMMU): no kernel code, fast to bring up, safe (IOMMU confines DMA). Best for the FPGA prototype. (From general knowledge; **unverified** here, no source fetched.)
- **UIO**: older, simpler, no IOMMU protection. Skip.
- **Kernel driver**: needed for the product (interrupts, power management, error recovery, multi-process isolation). Two shapes:
  - Out-of-tree module shipped with DKMS (automatic rebuild per kernel). Tenstorrent's [tt-kmd](https://github.com/tenstorrent/tt-kmd) is this shape: GPL, DKMS packages, device nodes `/dev/tenstorrent/N`, BAR0 exposed as write-combining and uncached mappings to a user-space driver layer ([ttkmd-if source](https://docs.rs/ttkmd-if/0.2.3/src/ttkmd_if/lib.rs.html), third-party).
  - In the mainline kernel under the **accel subsystem** ([intro](https://docs.kernel.org/accel/introduction.html)): device nodes `/dev/accel/accel*` (major 261), part of DRM, driver sets `DRIVER_COMPUTE_ACCEL`; vendors ship their own runtime in user space. Upstream accel drivers include Qualcomm's `qaic` ([docs](https://docs.kernel.org/accel/qaic/index.html)) and AMD's `amdxdna` ([docs](https://docs.kernel.org/accel/amdxdna/index.html)); the docs exist for kernel 6.14, so it landed by then (inferred, not confirmed). `habanalabs` (Intel Gaudi) is also in `drivers/accel` (**unverified**, from memory). Mainline needs maintainers' acceptance and, as with DRM, an open user-space (**unverified** here). Not a prototype concern.
- **FPGA prototype driver**: AMD's DMA IP has a mainline kernel driver at `drivers/dma/xilinx/xdma.c` ([source](https://sources.debian.org/src/linux/6.18.9-1/drivers/dma/xilinx/xdma.c)) and a vendor driver exposing `/dev/xdma/cardN/` ([overview](https://deepwiki.com/Xilinx/dma_ip_drivers/3-xdma-driver-overview)). On AWS F2, the shell presents two PCIe functions to the instance and the developer writes a driver for the app function or uses the SDK reference driver. Sources disagree on whether the integrated DMA controller of the F2 shell is available: [shell specification](https://awsdocs-fpga-f2.readthedocs-hosted.com/latest/hdk/docs/AWS-Shell-Interface-Specification.html) says not supported at this time; an [AWS blog](https://aws.amazon.com/blogs/hpc/how-to-migrate-a-verifire-emulator-design-from-f1-to-to-f2-instances) says it is in the works. **Check the current F2 docs before planning the prototype's DMA path.**

What the open accelerators do (useful template for our register and queue design). Source for all of it: [qaic AIC100 hardware page](https://docs.kernel.org/accel/qaic/aic100.html):
- BAR0: 4 KB, management interface (MHI, Modem Host Interface). BAR1: 2 MB, DMA bridge doorbell registers, 4 KB per channel. BAR2: 64 KB, unused. All 64-bit BARs.
- MSI, not MSI-X: up to 17 vectors (1 management, 16 DMA channels), fallback to 1. No function-level reset.
- 16 DMA channels, one per active workload. Each has a request FIFO and a response FIFO **in host memory**, with head/tail registers on the card. The card raises an interrupt only when the response FIFO goes from empty to non-empty.
- Workload data moves over DMA; everything else (control, firmware, telemetry) uses the management channel.
- Flashless boot: the host sends boot and runtime firmware to the card over PCIe. Firmware is not stored on the card.
- Up to 32 GB of on-card DDR and PCIe Gen4 x8 on that card.

Design takeaways for us:
- Small BAR0 (control registers, doorbells) is enough. Weights never cross the BAR, so no need for a large BAR.
- Command and response rings in host memory (like the qaic FIFOs) fit our traffic: one command per token.
- A large BAR (resizable) is only needed if the card or a GPU writes directly into the other's memory (peer-to-peer, see B1).
- Host-supplied firmware (flashless) simplifies updates. With our on-card NAND we can store firmware there instead; keep the option to override from the host.

### Windows

- Consumer PCs mostly run Windows, so a Windows path matters for the product.
- Windows has no VFIO equivalent (**unverified**, general knowledge). A custom PCIe accelerator needs a kernel-mode driver: KMDF (Kernel-Mode Driver Framework). KMDF supports scatter/gather DMA and common buffers: the driver creates a DMA enabler, and the framework builds the scatter/gather list and handles map registers and cache flushes ([Microsoft: DMA in WDF](https://learn.microsoft.com/en-us/windows-hardware/drivers/wdf/introduction-to-dma-in-windows-driver-framework)). The driver callback that programs the hardware runs at `DISPATCH_LEVEL` (same page).
- User-mode driver framework (UMDF) and WinUSB are not suitable for DMA-heavy PCIe devices (**unverified**, general knowledge).
- Production Windows drivers need Microsoft signing (**unverified**, general knowledge).
- Plan: Linux first. For Windows, reuse the same command-ring design so the KMDF driver is a thin port, and expose it through DeviceIoControl to the same runtime library. Estimate: months, mostly signing, testing and sleep/hibernate handling.

## A4. Model loading and conversion

### Sizes and times

- A 1T-class model at 4-bit is ~500–600 GB. Reference point: a 4-bit native Kimi K2 Thinking is [594 GB on Hugging Face](https://simonwillison.net/b/9138) (blog post; the model card says it uses quantization-aware 4-bit training, [vLLM recipe](https://recipes.vllm.ai/moonshotai/Kimi-K2-Thinking)).
- Install from host SSD (**estimates**: size ÷ rate):

| Source | Rate | 550 GB | 594 GB |
|---|---|---|---|
| Gen4 NVMe SSD | ~7 GB/s | ~79 s | ~85 s |
| Gen5 NVMe SSD | ~14 GB/s | ~39 s | ~42 s |
| Gen4 x16 PCIe link ceiling | ~27 GB/s (see B1) | ~20 s | ~22 s |

- In practice the SSD is the limit, and these are best cases: they need sequential reads at the rated speed. Expect 2–5 minutes. **Unverified**: real-world SSD sustained reads depend on file system, queue depth and thermal throttling.
- The card's write speed into NAND may be the real limit. Writing ~550 GB into 1–4 TB of NAND at the rates above needs sustained 7–14 GB/s of NAND program bandwidth across many channels. **Unverified**: depends on NAND type and channel count. Write endurance is not a concern for installs (a few per year).

### Keeping the model across reboots

- Tier 2 NAND holds a full copy of the model (SPEC memory tiers). After power-up the controller copies NAND to DRAM.
- At the SPEC's NAND rates of ~50–200 GB/s (**estimate**, SPEC number): 550 GB takes ~11 s at 50 GB/s and ~2.8 s at 200 GB/s.
- The host must not wait on this in the BIOS path. The PCIe spec has timing limits for a device to answer enumeration after reset (**unverified**, from memory: about 100 ms). So the card enumerates first with a status register `model_state = loading`, the driver waits until `ready`.
- Prefix-cache KV saved to NAND (D-0012) uses the same path: 9 GB at 128K context, ~0.2 s at 50 GB/s (from compute-at-long-context.md).
- FPGA prototype: no NAND; the model loads from the host on every start. The F2 FPGA has 16 GiB HBM plus 64 GiB DDR4 (from the [AWS F2 post](https://aws.amazon.com/jp/blogs/aws/now-available-second-generation-fpga-powered-amazon-ec2-instances-f2/) via search; **unverified** details), so test models are small (SmolLM2-135M, DeepSeek-V2-Lite per D-0005).

### Format conversion

- Source formats: safetensors (Hugging Face; files of tensors plus `config.json`) and GGUF (llama.cpp's single-file format with block-quantized tensors).
- Our layout (D-0002): every expert sliced across all pods, 4-bit values plus scales, tiled for the MAC array and the DMA burst size. It cannot be a copy of either format.
- A host tool `card-convert` does the re-layout:
  1. Read safetensors shards by memory-mapping, one tensor at a time.
  2. Slice, pack and tile each tensor per pod.
  3. Stream the result straight to the card (and to NAND). No intermediate file, so no need for 600 GB of free scratch disk.
  4. Write a small manifest (model config, tensor map, checksum) to the card.
- Prefer converting from the original 4-bit weights when the model ships 4-bit natively. Converting a GGUF re-quantizes between block formats and loses quality (**estimate**; the size of the loss is unmeasured). GGUF import is a convenience for models that exist only as GGUF.
- Models released in FP8 or BF16 need a quantization step with calibration data. Out of scope for the converter; do it with existing tools first.
- Conversion time (**estimate**): bounded by reading ~600 GB from SSD and the card install rate, so about the same as the install times above plus CPU re-layout. CPU cost is small (bit packing); run it multi-threaded.
- The tokenizer, chat template and generation config stay on the host and are not part of the card layout.

## A5. Recommended software path

### FPGA prototype (phases up to the first board)

1. **Runtime library** (C++ or Rust, with a thin Python binding): `open()`, `load_model(path)`, `new_session()`, `prefill(tokens)`, `decode(token) -> top-k logits | token`, `save_kv()/restore_kv()`, `status()`.
2. **Driver**: VFIO user-space or the vendor DMA driver. Command ring and response ring in pinned host memory (qaic-style), plus a few control registers in BAR0.
3. **Simulator backend** behind the same API (a software model of the card). All upper layers are tested against it first. This also gives the golden output to compare the FPGA against.
4. **Own tiny OpenAI-compatible server** on the runtime library, tokenizer and chat template from the model files.
5. **No framework backend yet.** Frameworks need the runtime to be stable first.

### Product

1. Same runtime library; ring protocol versioned.
2. Linux kernel driver (DKMS first, mainline later if wanted). Then a Windows KMDF driver.
3. **vLLM platform plugin** first: biggest ecosystem for OpenAI server features. Estimate 2–4 weeks.
4. **llama.cpp ggml backend** second, for the llama.cpp, Ollama and LM Studio audience. Estimate weeks to prototype, ongoing maintenance.
5. Optional: host-GPU prefill kernel (reads our 4-bit format, runs on the GPU). Needs a CUDA/ROCm/Vulkan kernel per vendor. Do after the card works alone.

Open questions:
- Which ggml graph pattern to hook, or whether to add a bypass path. Read the backend sources and the FOSDEM slides first.
- Whether Ollama and LM Studio accept an external backend at all.
- Whether the F2 shell gives us a usable DMA path (see A3).

---

# Part B: links

## B1. PCIe

### Throughput by generation (x16, per direction)

Raw rates are from the PCIe specification: Gen4 16 GT/s, Gen5 32 GT/s, Gen6 64 GT/s per lane. Gen6 uses PAM4 signalling, forward error correction and fixed-size units called FLITs ([PCI-SIG summary via Tom's Hardware](https://www.tomshardware.com/news/pcie-gen6-finalized), [search summary of the Gen6 specification](https://semiengineering.com/advancing-signaling-rates-to-64-gt-s-with-pci-express-6-0)).

| Generation | Raw per direction | Practical DMA (**estimate**, ~85–90% of raw) |
|---|---|---|
| Gen4 x16 | 31.5 GB/s (16 GT/s × 16 × 128/130) | ~27 GB/s |
| Gen5 x16 | 63 GB/s ([TechPowerUp scaling review gives the same figure](https://techpowerup.com/review/nvidia-geforce-rtx-5090-pci-express-scaling)) | ~55 GB/s |
| Gen6 x16 | ~121 GB/s (64 GT/s × 16 × 242/256 FLIT payload, my arithmetic; the rounded headline is 128 GB/s per direction, 256 GB/s both ways) | ~105 GB/s |

- Practical efficiency: TLP headers, flow control and the root complex take 10–15%. One vendor says real-world numbers are about 15% lower ([search result](https://www.supermicro.com/en/glossary/pcie-5-0)). The ~55 GB/s figure matches the project's earlier assumption. **Unverified** by measurement on our platform. A pinned-memory host-to-device copy test on a Gen5 GPU will confirm it.
- One report measures about 25 GB/s host-to-device on an unnamed platform ([NVIDIA forum thread](https://forums.developer.nvidia.com/t/question-about-pci-e-transfer-throughput/328759)); it shows that a Gen4 x16 platform lands near the Gen4 line above.
- Latency: a round trip across PCIe is about 1 µs in software-visible terms ([arXiv study of programmed I/O](https://arxiv.org/html/2409.08141v2)). A protocol-analyzer measurement shows ~137 ns for the link round trip alone ([arXiv paper](https://arxiv.org/pdf/2002.02563)). Gen6 targets under 10 ns added by FLIT and FEC on top of Gen5 (search summary of the specification; **unverified**).
- Platform limits to check: consumer boards often split CPU lanes into x8/x8 when two x16 slots are used. A card and a GPU may then each get x8. Also confirm the negotiated link with `lspci -vv` (LnkSta).

### What our traffic needs

| Traffic | Size | Needed rate | Gen4 x16 | Gen5 x16 |
|---|---|---|---|---|
| Token ids in, token out (decode) | ~8 bytes per token (**estimate**) | ~160 B/s at 20 tok/s | trivial | trivial |
| Top-k logits out (optional) | ~64 × 6 B ≈ 0.4 KB per token (**estimate**) | ~8 KB/s | trivial | trivial |
| Full logits out (optional) | ~320 KB per token (**estimate**) | ~6.4 MB/s | trivial | trivial |
| Command ring writes and response reads | bytes to KB | latency matters only per token (50 ms) | fine | fine |
| Model install | 550–594 GB | SSD-limited, 7–14 GB/s | enough | enough |
| KV save/restore to host | 9 GB at 128K (MLA); 70 KB per token | 9 GB ÷ 27 = ~0.3 s | ~0.3 s | ~0.2 s |
| Host-GPU prefill: stream weights card → GPU | 594 GB per pass | as fast as possible | ~22 s per pass | ~11 s per pass |
| Host-GPU prefill: KV back to card | 70 KB per prompt token; 32K chunk = ~2.3 GB | small | ~0.1 s | ~0.05 s |

- Pass times are 594 GB ÷ practical rate (**estimate**). The project's earlier "~12 s" matches Gen5. Gen4 doubles it. Gen6 would give ~6 s.
- 🔴 Host-GPU prefill is the only traffic that needs Gen5 or faster, and it is an optional path.
- Decode needs almost no PCIe at all. A Gen4 x4 link would do for decode alone (estimate).

Peer-to-peer problems for the host-GPU path (**unverified**, general platform knowledge; test early):
- The best path is card → GPU peer-to-peer DMA with no copy through host RAM. It needs the platform to route peer-to-peer between the two slots (same root complex or a PCIe switch; ACS and IOMMU settings can block it) and a GPU BAR window large enough to receive a layer (~10 GB). GPUs expose full VRAM through a large BAR only with resizable BAR enabled. Consumer GPU drivers may not support peer-to-peer from third-party devices.
- Fallback: card → pinned host RAM → GPU. This puts ~55 GB/s of writes and ~55 GB/s of reads on host memory at once, about 110 GB/s of DRAM traffic (**estimate**). A dual-channel DDR5 desktop peaks at roughly 90–100 GB/s (**unverified** figure, depends on speed grade), so the bounce path would cap near half rate. This pushes the host-GPU prefill time up toward ~20 s per pass.
- Both the card and the GPU need full x16 (or the pass time grows). Two-x16-slot boards that drop to x8/x8 halve it again.

### Does the card need Gen5?

- Decode: no. Gen4 (even x8) is enough.
- Install: no. The host SSD is the limit (≤14 GB/s).
- Host-GPU prefill: yes for the quoted ~12 s per pass. With Gen4, ~22 s per pass. Card-only prefill with a 64×64 array takes 23 s at 10K tokens and 102 s at 32K (compute-at-long-context.md). Break-even (**estimate**, assuming card time scales roughly with prompt length): ~5K tokens on Gen5, ~10K tokens on Gen4. Above that the host GPU wins on either generation, so Gen4 still helps long prompts, with half the gain.
- Cost side: Gen5 x16 PHY and board layout cost more than Gen4, and the FPGA prototype may not offer Gen5 (**unverified**; check F2 and VP1902 board specs).
- Recommendation: design the card endpoint for **Gen5 x16** (matches current consumer boards and the host-GPU path), but do not make any feature depend on it. The FPGA prototype runs at whatever the FPGA board provides. Revisit Gen6 only if the host-GPU path becomes a main selling point.

## B2. Chip-to-chip links on the board

### What the traffic needs

Per-token exchanges (from the SPEC and compute-at-long-context.md):
- 2 exchanges per layer × 61 layers = 122 exchanges per token. Each is a sum or gather of the ~14 KB hidden vector parts (7,168 values at 2 bytes ≈ 14 KB; the hidden size is an assumption from Kimi-class models, **unverified**).
- Hidden-vector traffic per chip: 122 × 14 KB ≈ 1.7 MB per token ≈ 34 MB/s at 20 tok/s (**estimate**).
- KV merge traffic: ~4 MB per token per chip, ~80 MB/s (from compute-at-long-context.md).
- Total on the order of 0.1 GB/s per chip. That fits in a single Gen1 PCIe lane or a 1 Gb/s link. (Note the project note says 70–80 MB/s; the sum is ~115 MB/s with the hidden-vector part included.)
- Prefill on the card moves more (hidden vectors for every prompt token). For a 32K-token prompt in about 100 s on 64×64 arrays: 458 MB per exchange × 122 ≈ 56 GB per chip over ~100 s ≈ 0.56 GB/s per chip (**estimate**, assumes the same exchange pattern). Still small.
- Conclusion: bandwidth is not the constraint. Latency and synchronization are.

### Latency budget

- Token time at 20 tok/s: 50 ms. 5% of that: **2.5 ms** (estimate, arithmetic).
- 122 exchanges per token: 2.5 ms ÷ 122 ≈ **20 µs per exchange**.
- If an exchange is a reduce-then-broadcast through a hub chip (2 hops): ~10 µs per hop. If chips send directly to all peers (1 hop plus a wait for the slowest): ~20 µs.
- At the stretch target of 40 tok/s (25 ms): half of each, ~10 µs per exchange.
- Pieces of one hop (**estimates**):
  - Serialization of 14 KB: 3.6 µs at 4 GB/s, 0.9 µs at 16 GB/s, 0.3 µs at 50 GB/s. So a link of 4–16 GB/s keeps this under ~4 µs.
  - Wire, PHY and protocol logic: tens to ~200 ns. A PCIe switch hop is about 115 ns cut-through for x16 to x16 ([Broadcom PEX89000 product brief](https://www.broadcom.com/products/pcie-switches-retimers/expressfabric/gen5/pex89024); [search summary](https://www.mouser.com/datasheet/2/678/PEX89000_PB102-3394994.pdf)). Microchip's Switchtec is estimated at 100–120 ns port to port ([third-party article](https://www.nextplatform.com/connect/2021/02/04/pci-express-50-the-unintended-but-formidable-datacenter-interconnect/1645672); not a vendor figure).
  - Sequencer and DMA setup in hardware: under 1 µs if the sequencer (not a CPU) starts the transfer. If a CPU core on a chip handles each exchange with interrupts, expect several µs to tens of µs (**unverified**).
- Reference points from GPUs: an all-reduce across 8 H100 GPUs on NVLink took about 23% of decode time in one measured model ([NVIDIA blog](https://developer.nvidia.com/blog/optimizing-for-low-latency-communication-in-inference-workloads-with-jax-and-xla)), and a course page gives ~20–50 µs per all-reduce at 2-way tensor parallel (**unverified**, [source](https://hungchun0201.github.io/agentic-ai-survey/ai-infra-basics/hands-on/week-13.html)). GPU collectives are not tuned for tiny messages. Our target (≤20 µs per exchange) is the same range as a good GPU all-reduce, and a dedicated hardware path should do better.
- Overlap helps: compute of the next sub-step can start on partial data. The 5% number is a ceiling for the unhidden part. One layer takes ~820 µs at 61 layers in 50 ms (estimate), so 20 µs per exchange is ~2.4% per exchange pair.
- Rule: wire latency is a non-issue; budget the sequencing. Exchanges must be started and completed by hardware state machines. Never route them through host software.

### Options

| Option | What it is | Bandwidth and latency (sources) | Energy per bit | Fit |
|---|---|---|---|---|
| Custom SerDes link (our own light protocol on licensed 56G/112G or PCIe-class PHY) | Point-to-point serial lanes between chips, framing and credit flow control written by us | Lane rates up to 112 Gb/s; hop latency tens of ns plus our logic | 112G Ethernet PHY under 5 pJ/bit in silicon on 5 nm ([vendor article](https://www.synopsys.com/articles/best-112g-serdes-ip-performance.html)); XSR/USR short-reach 0.5–2 pJ/bit ([OCP slides](https://www.opencompute.org/wp-content/uploads/2026/07/d4e58f6cb60f7c94123126171df5228c227cffd8.pdf); table alignment ambiguous) | Best latency and control. We write and verify the protocol. On FPGA, vendor transceivers with a light protocol IP can emulate it (unverified). |
| PCIe switch between chips | Each chip is a PCIe endpoint; a switch chip routes peer-to-peer | ~115 ns per switch hop (Broadcom, above); Gen5 x4 ≈ 16 GB/s raw (estimate, 63 ÷ 4) | PCIe Gen5 SerDes roughly 6 pJ/bit (**estimate**: NVIDIA says its 1.3 pJ/bit chip-to-chip link is about 5× more efficient than PCIe Gen5, [NVIDIA statement](https://blogs.nvidia.com/blog/grace-hopper-nvswitch-hot-chips); a vendor marketing ratio, not a measurement) | Standard, off-the-shelf, easy to debug with standard tools. Adds a switch chip, board area and cost (**unverified**: cost and power of the switch). Software-visible semantics (doorbells, DMA) need a hardware sequencer anyway. |
| CXL | Coherent protocol on the PCIe PHY (shared memory semantics) | Memory access ~200–300 ns on ASIC devices, mostly in the controller; PHY and retimer add roughly 10–30 ns ([study](https://arxiv.org/pdf/2306.11227); [article summary](https://www.nextplatform.com/store/2022/12/05/just-how-bad-is-cxl-memory-latency/1653612)) | PCIe-class | Not needed. We never share memory (each chip owns its DRAM, D-0002). Adds protocol cost for nothing. |
| Ethernet-style (RoCE-like or plain 100G/400G MAC) | Chips talk with Ethernet frames over SerDes, possibly through a small switch | 112G lane; frames add header and MAC overhead; switch hop in the hundreds of ns (**unverified**) | Under 5 pJ/bit PHY (above) | Overkill for 0.1 GB/s; protocol stack costs area and latency. Good only if we later scale across cards or boxes. |
| UCIe (Universal Chiplet Interconnect Express) | Die-to-die link between chiplets **inside one package** | 32 GT/s per pin in 1.0; later versions add 48 and 64 GT/s ([overview](https://en.wikipedia.org/wiki/UCIe)); very low latency (**unverified**, no figure found) | About 0.3–0.5 pJ/bit ([article](https://semiengineering.com/ucie-for-1-6t-interconnects-in-next-gen-i-o-chiplets-for-ai-data-centers/), [overview](https://en.wikipedia.org/wiki/UCIe)) | Not for a board. It reaches only millimetres to a few centimetres across a package substrate or interposer; the low energy comes from those short paths (from the overview). It does not leave the package. Becomes relevant only if a later ASIC puts the controller and compute dies in one package. |

Notes on the table:
- UCIe in one line: a parallel, very short, very energy-efficient link between dies in the same package. A board trace between chips is 10–100× longer, so it needs a SerDes.
- PCIe's energy per bit is not a problem at our rate. Energy per bit × bits per second: 0.1 GB/s is ~1 Gb/s; even at 5 pJ/bit that is ~5 mW of data-dependent power (**estimate**).
- Idle power dominates: a SerDes lane burns power whether or not data flows. A 112 Gb/s lane at an upper bound of 5 pJ/bit is ~0.56 W per lane (**estimate**, arithmetic on a vendor upper bound). So use few, slow lanes: 1–4 lanes per chip pair is plenty. This argues against high-rate Ethernet-style links.
- A power-saving feature to require: lane idle or low-power states with fast wake. Wake time counts against the 20 µs budget if a link sleeps between tokens (**unverified**).

### Topology

- 4 compute chips plus a controller. Two sums per layer need all chips' contributions.
- Options: star through the controller (hub) or full mesh among the 4 compute chips (6 links).
- Star: 2 hops per exchange, controller adds the parts (its partial sums are tiny). Fewer links (4).
- Mesh: each chip adds the others' parts itself, 1 hop, 3 links per chip. More lanes, less latency, no hub bottleneck.
- At 16 pods in 4 chips either fits. Decide by the latency budget and pin count when the board is routed. With 8 compute chips, a mesh needs 7 links per chip; a ring or a hub is easier.

### Recommendation

- **FPGA prototype:** the "chips" live in one FPGA (F2) at first, so use an on-chip streaming interface (AXI-Stream) behind a link-shaped interface, with a configurable latency and bandwidth model. Run the exchange schedule against the 20 µs budget in simulation. For the VP1902 board, use FPGA transceivers with a light framing protocol (**unverified**: the exact IP name and the lane rates available).
- **Product board:** point-to-point SerDes links with our own light protocol (hardware sequencer, credit flow control, CRC with retry), using the same licensed PHY IP as the host PCIe interface to limit the number of PHYs we need to qualify. Fall back to a PCIe switch if time or risk forces it. The switch costs ~115 ns per hop (small) but adds a chip, area and cost.
- Skip CXL and UCIe at board level. Revisit UCIe if the ASIC becomes a multi-die package.
- Measure first: the 5% budget is 20 µs per exchange. Put a measurement of the real per-exchange latency (including the sequencer) into the FPGA phase and track it against the budget.

---

## Unverified list (check before relying)

- ggml backend details were read from the interface header (one file, 2026-12-15) and search summaries; the FOSDEM slides were not opened. The "hook the whole graph" plan has not been tried.
- vLLM and SGLang plugin APIs change between versions; the SGLang page was read through a search summary only.
- Ollama and LM Studio: whether either accepts third-party backends.
- Practical PCIe efficiency (~85–90%), peer-to-peer card → GPU support on consumer platforms, and the DRAM bounce cost: no measurement; test on target hardware.
- Gen6 added latency (<10 ns) and any Gen6 consumer platform availability.
- Windows driver details (UMDF unsuitable, signing rules, no VFIO equivalent): from general knowledge.
- Upstream `habanalabs` status, mainline accel open-userspace rule: from memory.
- PCIe switch cost and power; Ethernet-style switch latency; UCIe latency; idle lane power.
- Hidden size (7,168) and vocabulary size (160K) used for traffic sizes are model assumptions.
- AWS F2 shell DMA availability (sources disagree) and PCIe generation of F2 and VP1902 boards.
- Real NAND write bandwidth and NAND → DRAM copy rate on the card.
