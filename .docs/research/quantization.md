# Quantization: how few bits per weight, and which format the dequantizer supports

Date: 2026-12. Scope: frontier MoE (mixture-of-experts) LLMs of 1-3T parameters on the card.

Legend: **[src]** = number comes from a linked source. **[est]** = our own arithmetic or judgement, unverified. **[unv]** = reported by a source we could not check against the primary document.

## 1. Why bits per weight matter here

- Decode speed is memory-bandwidth bound: tokens/s = bandwidth / bytes read per token.
- Bytes per token = active parameters x bits per weight / 8.
- DRAM capacity = total parameters x bits per weight / 8.
- DRAM is ~70% of card cost (SPEC.md). So bits per weight set speed, capacity and cost together.
- A quantizer shrinks weights offline. The dequantizer is the hardware block that expands them back to the compute format (BF16) on the fly, per weight.
- Terms used below:
  - **bpw**: bits per weight, counting scales and metadata (the real storage cost).
  - **Group / block scale**: one scale shared by a group of weights (for example 32). Costs scale bits / group size extra bpw.
  - **PTQ**: post-training quantization (convert a finished model). **QAT**: quantization-aware training (the model is trained to tolerate the format).
  - **Perplexity (PPL)**: how surprised the model is by test text. Lower is better. A relative rise is a rough damage measure, not a task score.

## 2. Kimi K2 Thinking: native INT4

Verified from the model's [config.json](https://huggingface.co/moonshotai/Kimi-K2-Thinking/raw/main/config.json) and [model card](https://huggingface.co/moonshotai/Kimi-K2-Thinking):

- Method: INT4 weight-only, QAT applied in the post-training stage **[src]**. The card says it gives a ~2x generation speed-up and that all reported benchmarks are at INT4 **[src]**.
- Checkpoint format: `compressed-tensors`, `pack-quantized` **[src]**.
- Per config: 4 bits, `type: int`, `symmetric: true`, `strategy: group`, `group_size: 32`, observer `minmax` **[src]**.
- Symmetric means no zero-point: weight = scale x signed int4 (-8..7). The dequantizer needs no zero-point add.
- Only routed expert linear layers are INT4. Ignored (stay BF16): `lm_head`, all `self_attn`, `shared_experts`, and the dense-layer MLP projections **[src]**.
- Architecture **[src]**: 61 layers, hidden 7168, 384 routed experts + 1 shared, 8 experts per token, expert intermediate size 2048, MLA with KV LoRA rank 512 + RoPE dim 64, vocab 163,840, 256K max positions.
- Scale dtype: **not stated** in config or card. Hugging Face metadata lists only F32 (23,040 values), I32 and BF16 tensor groups ([API](https://huggingface.co/api/models/moonshotai/Kimi-K2-Thinking?expand[]=safetensors)). **[unv]**
  - Our estimate: scales are 16-bit. Check: 1.016T expert weights x 4 bit = 508 GB, plus 1.016T/32 x 2 B = 63 GB of scales, plus ~23 GB BF16 = ~594 GB, near the ~590 GB we expect for the checkpoint. **[est]**
  - Effective expert cost with 16-bit scales: 4 + 16/32 = **4.5 bpw** **[est]**. This matches the 4.5 bpw that [Unsloth lists for Q4_K_XL](https://unsloth.ai/docs/models/tutorials/kimi-k2-thinking-how-to-run-locally) (588 GB for Kimi K2 Instruct) **[src]**.
- Reported INT4 quality: HLE 23.9 (text, no tools), SWE-bench Verified 71.3 (with tools), AIME25 94.5, GPQA 84.5, LiveCodeBench v6 83.1 **[src]**. No BF16 comparison table is published, so "lossless" is the vendor's claim. **[unv]**
- Consequence for the card: the non-expert weights are BF16 in the official checkpoint. See section 8: they dominate bytes per token unless we re-quantize them.

## 3. Format survey

Bits per weight below are storage incl. scales. Block-scale formats cost data bits + scale bits / block size.

| Format | Element | Scale | Block | bpw | Source |
|---|---|---|---|---|---|
| INT4 group (Kimi, GPTQ/AWQ) | int4 | 16-bit float [est] | 32 (Kimi), 128 (GPTQ/AWQ typical) | 4.5 at g32, 4.125 at g128 [est] | section 2 |
| MXFP4 (gpt-oss) | FP4 E2M1 | E8M0 (power of 2) | 32 | 4.25 | [NVIDIA NIM doc](https://docs.api.nvidia.com/nim/reference/openai-gpt-oss-120b) says MoE weights are MXFP4; 4.25 bpw is from [SemiAnalysis InferenceX](https://inferencex.semianalysis.com/model/gptoss-120b) [unv] |
| NVFP4 | FP4 E2M1 | FP8 E4M3 + FP32 per tensor | 16 | ~4.5 | [NVIDIA blog](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference) |
| llama.cpp Q4_K_M | 4-bit + 6-bit sub-scales | 2-level | 256 super-block | 4.89 (measured on Llama-3.1-8B) | [llama.cpp quantize README](https://sources.debian.org/src/llama.cpp/7965%2Bdfsg-1/tools/quantize/README.md) |
| Q3_K_M | 3-bit | 2-level | 256 | 4.00 (measured, mixes higher-bit tensors) | same README |
| Q2_K | 2-bit | 2-level | 256 | 3.16 (measured) | same README |
| IQ2_XXS | codebook (lattice) | per block | 256 | 2.38 measured, 2.06 nominal | same README + [man page](https://dyn.manpages.debian.org/testing/llama.cpp-tools/llama-quantize.1) |
| IQ1_S | codebook | per block | 256 | 2.00 measured, 1.56 nominal | same |
| TQ1_0 / BitNet-style ternary | {-1,0,+1} | per block | 256 | ~1.69 | [Unsloth Kimi table](https://unsloth.ai/docs/models/tutorials/kimi-k2-thinking-how-to-run-locally) (UD-TQ1_0 = 1.66 on MoE mix) |
| AQLM | additive codebooks (vector quant) | in codebook | 8-weight groups | ~2 | [paper](https://arxiv.org/html/2401.06118v4) |
| QTIP / EXL3 | trellis code | none (procedural) | 256-dim vector | any, e.g. 2-4 | [QTIP paper](https://arxiv.org/html/2406.11235v4) |

Notes per format:

- **INT4 group (GPTQ, AWQ, Kimi QAT).** Plain integer times a scale. GPTQ and AWQ are PTQ methods that choose the int4 values and scales smartly. Kimi trained for it (QAT), so it is the only one with vendor-reported "no loss" on a frontier MoE.
- **MXFP4.** The OpenAI gpt-oss models ship experts in MXFP4: the 120B fits one 80 GB GPU **[src]** ([model card via NVIDIA](https://docs.api.nvidia.com/nim/reference/openai-gpt-oss-120b)). Attention and other layers stay BF16.
- **NVFP4.** Smaller block and a fractional scale. NVIDIA reports PTQ of DeepSeek-R1-0528 from FP8 to NVFP4 loses about 1 point or less (MMLU-Pro 85 to 84, GPQA 81 to 80, LiveCodeBench 77 to 76, AIME24 89 to 91) **[src, vendor]**. In a pretraining comparison MXFP4 needed 36% more tokens than NVFP4 for equal loss **[src, vendor]** ([NVIDIA research](https://research.nvidia.com/labs/eai/blogs/pushing-intelligence-to-4-bit/)). A paper claims software fixes shrink the MXFP4 vs NVFP4 gap from ~10% to under 1% ([arXiv 2603.08713](https://arxiv.org/html/2603.08713v1)) **[unv]**.
- **k-quants and i-quants (llama.cpp).** Software-friendly, super-block formats. I-quants (IQ*) use lookup codebooks and need an importance matrix (imatrix) built from calibration text. Perplexity cost on Llama-3-8B vs FP16: Q4_K_M +0.18, Q3_K_M +0.66, Q2_K +3.5 **[src]** ([man page](https://dyn.manpages.debian.org/testing/llama.cpp-tools/llama-quantize.1)).
- **Ternary / BitNet.** BitNet b1.58 matches FP16 quality from about 3B parameters but only when **trained** ternary from scratch ([2B4T report](https://arxiv.org/html/2504.12285v1)) **[src]**. Converting an existing 1T model to ternary after training is not an option we found evidence for. Ternary weights also need no multiplier (add/subtract), but that does not matter when the card is memory bound.
- **Vector quantization (AQLM).** Llama-2-70B at 2 bits: WikiText-2 PPL 3.96 at 18.8 GB ([model card](https://huggingface.co/ISTA-DASLab/Llama-2-70b-AQLM-2Bit-1x16-hf/raw/4ae602a5e678fb7e417140fa42b7c82a7ed9c7a1/README.md)) **[src]**. Needs slow, calibration-heavy quantization (days of GPU per model **[est]**) and a large codebook lookup per group. Not demonstrated on a 1T MoE.
- **Trellis (QTIP) and EXL3.** QTIP says 2-bit models beat theoretically optimal 4-bit models in scaling terms, with decode in ~2 instructions per weight ([paper](https://arxiv.org/pdf/2406.11235)) **[src]**. EXL3 is a QTIP variant **[src]** ([docs](https://raw.githubusercontent.com/turboderp-org/exllamav3/master/doc/exl3.md)). ik_llama.cpp has trellis types such as IQ1_KT (used in the Kimi table below) **[src]**.

## 4. Quality at 4, 3, 2 and ~1.6 bits on large MoE models

### 4.1 Kimi K2 Thinking: perplexity by quant

From the [community Kimi-K2-Thinking-GGUF page](https://huggingface.co/ubergarm/Kimi-K2-Thinking-GGUF). Their own test text, ik_llama.cpp, sizes in GiB. All non-expert tensors are Q8_0 except token embedding/output (IQ4_K/IQ6_K). **[src]**. Relative rise vs the 4.55 bpw reference is our arithmetic **[est]**.

| Quant | Routed-expert type | Size GiB | bpw (whole file) | PPL | Rise vs Q4_X |
|---|---|---|---|---|---|
| Q4_X (INT4 re-packed as Q4_0) | Q4_0 | 543.6 | 4.549 | 2.0818 | reference |
| smol-IQ4_KSS | IQ4_KSS | 485.0 | 4.059 | 2.1343 | +2.5% |
| IQ3_K | IQ3_K up/gate, Q4_0 down | 459.4 | 3.845 | 2.1456 | +3.1% |
| smol-IQ3_KS | IQ3_KS | 388.3 | 3.249 | 2.2363 | +7.4% |
| IQ2_KL | IQ3_KS down, IQ2_KL up/gate | 348.9 | 2.920 | 2.3735 | +14.0% |
| smol-IQ2_KL | IQ2_KL | 329.2 | 2.755 | 2.4550 | +17.9% |
| smol-IQ2_KS | IQ2_KS | 270.1 | 2.261 | 2.9361 | +41% |
| smol-IQ1_KT | IQ1_KT (trellis) | 218.9 | 1.832 | 3.5931 | +73% |

- Reading: down to ~3.2 bpw the loss is small. At ~2.8 bpw it is visible. Below ~2.3 bpw it is large.
- The ik_llama types are not available in mainline llama.cpp **[src]**, so these are the best known low-bit results, not a typical user's.
- PPL does not equal task quality. Section 4.2 gives task numbers.

### 4.2 Task benchmarks on 671B-class MoE (DeepSeek)

[Quantitative Analysis of Performance Drop in DeepSeek Model Quantization (arXiv 2505.02390)](https://arxiv.org/html/2505.02390v1), llama.cpp quants vs the FP8 official API **[src]**:

| DeepSeek-R1 | Size | Avg bpw | Weighted avg score | AIME24 | GPQA | LiveCodeBench |
|---|---|---|---|---|---|---|
| FP8 | ~670 GB | 8 | 85.82 | 77.53 | 69.58 | 64.16 |
| Q4_K_M | 377 GB | 4.82 | 85.24 | 75.43 | 69.95 | 62.41 |
| DQ3_K_M (mixed 3-bit) | 281 GB | 3.59 | 85.53 | 75.41 | 68.95 | 63.15 |
| Q3_K_M | 298 GB | 3.81 | 84.28 | 72.50 | 65.80 | 61.95 |
| UD-Q2_K_XL (Unsloth) | n/a | ~2.7 | 85.02 | n/a | n/a | n/a |

| DeepSeek-V3-0324 | Weighted avg | AIME24 | LiveCodeBench |
|---|---|---|---|
| FP8 | 75.45 | 38.34 | 36.21 |
| Q4_K_M | 75.79 | 41.66 | 37.40 |
| DQ3_K_M | 75.73 | 39.16 | 36.76 |
| Q2_K_L (2.91 bpw) | 68.73 | 15.41 | 29.14 |

- Takeaways **[src]**: 4-bit and mixed ~3.6-bit are within about 0.3-1.0 points of FP8 on R1 and V3. Plain 2.9-bit Q2_K_L collapses on reasoning and code (AIME24 38.3 to 15.4) while MMLU holds (88.1 to 84.3).
- Reasoning tasks (AIME, code) degrade first. Knowledge (MMLU) degrades last. This matters for an agentic or thinking model.
- Single report, one set of seeds; treat small differences (under ~1 point) as noise. **[est]**

Unsloth dynamic GGUFs, DeepSeek-V3.1, Aider Polyglot (a coding benchmark), vendor-run ([page](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/unsloth-dynamic-ggufs-on-aider-polyglot)) **[src]**:

- Full precision (671 GB): 76.1 thinking, 71.6 non-thinking.
- 3-bit: 75.6 thinking, 68.4 non-thinking (Q3_K_XL, 300 GB).
- 2-bit: 66.7 thinking, 65.8 non-thinking (Q2_K_XL, 255 GB).
- 1-bit: 57.8 thinking, 55.7 non-thinking (IQ1_M, 206 GB). Smaller TQ1_0 (170 GB): 50.7 non-thinking.
- 4-bit: 69.7 non-thinking (Q4_K_XL 387 GB). 5-bit: 70.7 (Q5_K_XL 484 GB).
- Same-size community quants were worse (for example IQ2_XXS 164 GB: 43.6 vs Unsloth 225 GB: 61.2). So the recipe (which tensors get more bits, imatrix) matters as much as the bit count.

Unsloth R1 "dynamic 1.58-bit" (older, Pygame-snake test, scores out of 10, three seeds) ([page](https://unsloth.ai/docs/basics/deepseek-r1-dynamic-1.58-bit)) **[src]**:

- IQ1_S 131 GB: 6.92 dynamic vs 0 for a plain quant of similar size (133 GB).
- IQ1_M 158 GB: 9.08. IQ2_XXS 183 GB: 9.17 (plain: 6.17).
- Small, informal test. Shows 1.6-bit "works" only with the dynamic recipe.

Unsloth Kimi K2 (Instruct) GGUF sizes, MoE bits and disk **[src]** ([page](https://unsloth.ai/docs/models/tutorials/kimi-k2-thinking-how-to-run-locally)):

| Quant | MoE bits | Disk GB |
|---|---|---|
| UD-TQ1_0 | 1.66 | 245 |
| UD-IQ1_S | 1.78 | 281 |
| UD-IQ2_XXS | 2.42 | 343 |
| UD-Q2_K_XL | 2.71 | 381 |
| UD-IQ3_XXS | 3.12 | 417 |
| UD-Q3_K_XL | 3.5 | 452 |
| UD-Q4_K_XL | 4.5 | 588 |

- We found no published task-benchmark scores for the Kimi 1.8-bit quants. Unsloth says its dynamic 1-2 bit quants were tested on Aider Polyglot and 5-shot MMLU, but we did not find the Kimi scores. **[unv]**
- Unsloth itself advises 4/5-bit for Kimi K2 Thinking because it was released at INT4 **[src]**.

### 4.3 Mixed precision: experts tolerate fewer bits

- QuantMoE-Bench finds attention needs more bits than FFN, shared experts more than routed experts (4-bit vs 2-bit in the example), and early MoE layers more than late ones ([arXiv 2406.08155](https://arxiv.org/html/2406.08155v2)) **[src]**.
- MxMoE and MoPEQ assign 2/3/4 bits per expert or per linear block from activation frequency and Hessian sensitivity ([MxMoE](https://arxiv.org/html/2505.05799v1), [MoPEQ](https://arxiv.org/abs/2509.02512)) **[src]**. MoPEQ is tested on vision-language MoEs, not on 1T models.
- All shipped recipes above do the same: routed experts at the lowest bits, everything else higher. Examples:
  - DQ3_K_M: experts 3-bit (with 4/6-bit in some down-projection layers), attention and shared experts 4/6-bit **[src]**.
  - community Kimi quants: experts at the table bits, attention, dense layer and shared experts Q8_0 **[src]**.
- Routed experts are ~99% of Kimi K2's parameters (1.016T of 1.026T, computed from the config) **[est]**. So the size is set by the expert bits. Keeping the other ~1% at 8-bit costs ~12 GB **[est]**.
- Active-weight view: experts are 21 of ~32 billion active parameters per token, so keeping everything else at high precision makes it a large share of bytes read per token. See section 8.

## 5. KV cache quantization

- Context: KV cache is the stored attention state per token. In MLA (the compressed attention used by Kimi and DeepSeek) it is a small latent vector (512) plus a RoPE part (64), per layer.
- General (non-MLA) results:
  - 4-bit KV causes almost no loss on Qwen3-8B and LLaMA3-8B; 2-bit loses a lot ([arXiv 2604.19157](https://arxiv.org/pdf/2604.19157.pdf)) **[src, unverified in detail]**.
  - Naive 4-bit methods can drop up to ~8.5 average points with sharp falls on long-context retrieval (RULER, MRCR) **[src]** ([arXiv 2512.01953](https://arxiv.org/pdf/2512.01953v1)); rotation before quantization recovers most of it ([SAW-INT4](https://arxiv.org/pdf/2604.19157.pdf)) **[src]**.
  - NVIDIA reports NVFP4 KV cache under 1% loss on code, knowledge and long-context benchmarks, and +5% over MXFP4 KV on Llama 3.3 70B ([blog](https://developer.nvidia.com/blog/?p=109878)) **[src, vendor]**.
- MLA-specific:
  - FlashMLA stores the cache in FP8 with fine-grained scales (656 B per token for DeepSeek-V3.2) and dequantizes to BF16 before attention ([FlashMLA docs](https://docsearch.algolia.com/mcp/docs/repo/deepseek-ai/flashmla)) **[src]**.
  - SnapMLA keeps the RoPE part in high precision and quantizes the latent to FP8, reporting negligible long-context loss ([arXiv 2602.10718](https://arxiv.org/html/2602.10718)) **[src]**.
  - We found no published long-context benchmark of 4-bit MLA latent cache. **[unv]**
- Size check, our arithmetic for Kimi K2 (61 layers x 576 values per token): BF16 ~70 KB/token, FP8 ~35 KB/token, so 128K context = ~9 GB BF16 or ~4.5 GB FP8 **[est]**. The KV cache is small next to the weights, so the saving from 4-bit KV is a few GB. The reason to quantize KV is bandwidth at long context (see `compute-at-long-context.md`), not capacity.
- Recommendation: FP8 KV (latent in FP8, RoPE part kept BF16 or FP8 with its own scale) as baseline. 4-bit KV only as a later option after the card runs real long-context evals.

## 6. Dequantizer hardware cost (high level, all **[est]**)

The dequantizer sits between DRAM and the MAC array. It must keep up with the DRAM stream: ~34 GB/s per pod is ~68 G 4-bit weights/s per pod, so the unit is small per pod.

| Format | Per-weight work | Per-group work | Logic cost |
|---|---|---|---|
| INT4 symmetric, group 32 | sign-extend 4 bits, convert int to BF16 | one 16-bit scale multiply per 32 weights | Smallest. Fixed-point to float convert plus multiplier. Can fold the scale into the accumulate stage so the MAC array does int x BF16 once per group |
| MXFP4 | 16-entry lookup (E2M1 to BF16) or tiny bit-twiddle | add scale exponent (E8M0 is just an exponent add) | Very small. No real multiplier needed for the scale |
| NVFP4 | same 16-entry lookup | FP8 E4M3 multiply per 16 weights plus per-tensor FP32 multiply | Small. One small multiplier per group, double the scale traffic of MXFP4 |
| k-quants (Q4_K, Q3_K, Q2_K) | unpack 2-4 bits | two-level scales: 6-bit sub-scale x fp16 super-scale per 256 | Medium. More metadata paths, irregular bit packing |
| i-quants (IQ2_XXS, IQ1_S) | index into a codebook of 256-2048 entries per group of 8, plus sign bits | block scale | Medium-large. Needs a codebook ROM or SRAM near each unit, many read ports for full rate |
| Trellis (QTIP, EXL3) | a hash/state-machine step per weight (a few integer ops) | Hadamard-style rotation of activations (incoherence processing) | Medium. No big table, but sequential state per weight and an extra transform on activations |
| AQLM vector quant | gather and add 1-2 codewords of 8 values | scales | Large. Codebook 2^16 entries x 8 values, random reads |
| Ternary | 2-bit decode to {-1,0,1} | scale | Smallest of all, but needs trained-ternary models |

- Key point: logic for any of these is tiny against DRAM cost. The real constraints are (a) keeping pace with DRAM bandwidth with no stalls, and (b) the on-chip SRAM needed for codebooks.
- An int4 or FP4 element decoder is a handful of gates per weight lane. A group-scale multiplier is one per group, shared across lanes.

## 7. Recommendation: what the dequantizer supports

Must support (tier 1, build from day one):

- **INT4 symmetric, group size 32, 16-bit scale (Kimi K2 native layout).** Reason: it is the only format shipped by a frontier 1T MoE with QAT. Also cover group size 64/128 as a configuration (GPTQ/AWQ-style checkpoints), and 8-bit integer with group scale for attention and shared experts.
- **FP4 E2M1 with block scale, configurable block size (32, E8M0 scale; 16, E4M3 scale).** One 16-entry lookup serves both MXFP4 and NVFP4 for ~nothing. Covers gpt-oss and NVFP4 releases (NVIDIA publishes NVFP4 checkpoints of DeepSeek and others **[unv]**).
- **FP8 (E4M3/E5M2) and BF16 pass-through** for attention, shared experts, embeddings and FP8 KV.
- Design the dequantizer as a pipeline of "unpack, optional lookup, scale multiply" with a per-tensor descriptor, so these are one datapath with different settings **[est]**.

Optional (tier 2, decide after the first quantization experiments):

- **Low-bit codebook path (2-3 bpw).** Two candidates: GGUF-style i-quant lookup (IQ2/IQ3) or a trellis decode. Choose by measured quality on a real Kimi/DeepSeek checkpoint at equal bpw. Do not freeze it before phase-gate experiments. The Kimi table shows trellis IQ1_KT is the best known at ~1.8 bpw, but it needs a non-mainline fork **[src]**.

Do not build (for now):

- AQLM (large codebooks, heavy offline cost, no 1T MoE results).
- Ternary-only hardware (no trained frontier ternary MoE exists that we found).

Why not just the k-quant family: it is a convenient file format for CPU/GPU software, not a hardware-friendly layout. We can convert any GGUF offline to our own packing as long as the element format (int4, FP4 LUT, 2-3 bit codebook) is supported.

## 8. Capacity and speed for a 1T model (Kimi K2 class)

Assumptions, all **[est]** unless stated:

- Total 1.026T parameters **[src]** (HF metadata); routed experts 1.016T, non-expert ~11.7B (incl. embeddings ~1.2B and lm_head ~1.2B).
- Active per token ~32B **[src]**: routed experts 8 x 60 MoE layers x 3 matrices x 7168 x 2048 = ~21.1B; the rest (attention, shared expert, dense layer, lm_head) ~10.5B.
- Speed = bandwidth / bytes per token. Bandwidth: 550 GB/s (baseline 16-pod card) and 1.1 TB/s (32-bus aim), from SPEC.md. Real efficiency will be below 100%; these are ceilings.

| Scheme | Expert bpw | Non-expert | Capacity (GB) | Bytes/token (GB) | tok/s @ 550 GB/s | tok/s @ 1.1 TB/s |
|---|---|---|---|---|---|---|
| Official Kimi checkpoint | 4.5 | BF16 | ~594 | ~33 | ~17 | ~33 |
| A: 4-bit baseline | 4.5 (INT4 g32) | 8-bit | ~583 | ~22 | ~25 | ~49 |
| A2: 4-bit, all 4-bit | 4.5 | ~4.5-bit | ~575 | ~18 | ~31 | ~62 |
| B: mixed 3-bit | ~3.25 | 8-bit | ~425 | ~18 | ~31 | ~61 |
| C: mixed ~2.5-bit | ~2.5 | 8-bit | ~330 | ~17 | ~32 | ~65 |
| D: ~1.8-bit | ~1.8 | 8-bit | ~240 | ~15 | ~37 | ~73 |

- Reading the table:
  - Leaving attention and shared layers at BF16 (as shipped) costs ~21 GB of the ~33 GB read per token. Re-quantizing them to 8-bit (about 12 GB total, and quality-safe per every recipe in section 4) lifts decode from ~17 to ~25 tok/s at 550 GB/s with no change to the experts.
  - Going from 4.5 to 2.5 bpw experts saves 252 GB of DRAM (~43%) and adds only ~25% speed (25 to 32 tok/s), because the non-expert weights then dominate bytes per token. Capacity (cost) is the main gain, not speed.
  - Bytes per token here ignore KV cache traffic. At 128K context, KV reads add (est. ~9 GB BF16, ~4.5 GB FP8 read per token at full context, before any attention sparsity) and compute becomes the limit past ~40K (see `compute-at-long-context.md`).
- Check against the 20 tok/s target: scheme A reaches ~25 tok/s at 550 GB/s on paper, before KV traffic and efficiency losses. Plan on roughly 70-80% of ceiling **[est]**, so A is right at the target and the 32-bus design gives margin.
- Capacity fit: 768 GB baseline card holds A (583 GB) plus ~9 GB KV and activations. The ~5T stretch goal on two cards (2.5 TB per SPEC.md at 4-bit) corresponds to ~4.5-bit incl. scales; at 2.5 bpw experts it would need ~1.6 TB **[est]**.

### Recommended plan

1. **Plan DRAM capacity around 4.5 bpw experts** (INT4 g32 with 16-bit scales), non-expert layers at 8-bit, FP8 KV: ~590 GB for a 1T model. That is the only configuration with a frontier model released and evaluated natively (Kimi K2 Thinking), so no quality risk beyond the 8-bit re-quantization of ~1% of the weights.
   - Budget 4.5 bpw, not 4.0: the scale bits are real capacity. SPEC.md's "500 GB at 4-bit" is ~13% low for g32 scales (571 GB experts alone) **[est]**.
2. **Keep a ~2.5-3.25 bpw mixed option as an upside, not the plan.** It cuts the 1T model to ~330-425 GB, which would allow a cheaper 384 or 512 GB card. Evidence supports ~3.25-3.6 bpw as near-lossless (DQ3_K_M: -0.3 points on R1; IQ3_KS on Kimi: +7% PPL) and ~2.7-2.9 bpw as visibly degraded (+14-18% PPL; Unsloth 2-bit V3.1 Aider 66.7 vs 76.1). The 2.9-bit plain Q2_K_L drop on reasoning (AIME24 38 to 15) is the warning case.
3. **Do not plan around ~1.6-1.8 bpw.** PPL +73% on Kimi IQ1_KT and Aider 57.8 vs 76.1 on V3.1. Fine for a demo, not for agentic use.
4. Before freezing the low-bit path, run our own eval on Kimi K2 Thinking: quantize the INT4 weights (or the BF16 original if available) to the candidate 2.5-3.25 bpw formats and compare task scores (not only PPL) on reasoning, coding and long-context retrieval.

## 9. Unverified or open

- Kimi K2 Thinking scale dtype (16-bit assumed) and exact checkpoint size.
- 4.25 bpw for MXFP4 (reported by a third party; matches 4 + 8/32 arithmetically).
- NVFP4 and NVIDIA KV-cache results are vendor-reported.
- No task benchmarks found for Kimi K2 at 1.8-2.7 bits; only PPL (community) and size tables (Unsloth).
- No published long-context quality for a 4-bit MLA latent cache.
- Unsloth and DeepSeek results are for DeepSeek, not Kimi; transfer to Kimi (384 experts, different routing) is assumed. **[est]**
- Dequantizer logic costs in section 6 are qualitative, not synthesized; confirm with RTL area numbers in the target process.
- Speed numbers are ceilings (bandwidth only); they ignore KV traffic, expert-load imbalance, DRAM efficiency and compute limits.
