# Speculative decoding and multi-token prediction on a 1T MoE at batch size 1

Question: does speculative decoding speed up one-user decode on our bandwidth-bound card?

Short answer (estimates, unverified on our hardware):

- 🔴 On this card the gain is small: about **1.1–1.5×** with a good draft, and it can be a **loss** (below 1×) with a weak draft or a long draft chain.
- The reason: verifying k draft tokens reads the union of their experts, so bytes per pass grow with k. Dense models do not have this problem.
- 🟡 Published GPU speedups for Kimi-class models (about 1.7–2.0×) do not transfer. Their causes are GPU effects our card does not have (see "Published measurements").
- Recommendation: do not size the card around speculation. Keep it as an optional software feature (k = 1–2, one small draft). Details at the end.

## Terms

- **Speculative decoding**: a cheap *draft* proposes k next tokens. The big model checks all k in one *verification pass*. Tokens that match what the big model would have produced are *accepted*. One pass emits 1 to k+1 tokens.
- **MTP** (multi-token prediction): the model is trained with an extra small head that predicts the token after next. Used as the draft.
- **EAGLE / EAGLE-3**: a small separate draft network that reads the big model's hidden states and proposes tokens (often a tree of candidates).
- **Acceptance rate α**: chance a draft token is accepted given the previous draft tokens were. **Acceptance length**: average tokens emitted per verification pass.
- **Union of experts**: the set of distinct experts that at least one of the verified tokens routes to. Each expert in the union is read once per pass.
- **Net speedup**: tokens per pass ÷ (bytes read per pass ÷ bytes read for one plain token). Valid when decode is bandwidth-bound, as on our card.

## Why a MoE changes the maths

- Dense model: one weight read serves all k+1 tokens. Pass cost ≈ cost of 1 token. Speedup ≈ acceptance length.
- MoE: each token picks its own 8 of 384 routed experts per layer. A pass over T = k+1 tokens reads the union of T routing choices.
- Kimi K2 shape (from its `config.json`, [Kimi-K2-Thinking](https://huggingface.co/moonshotai/Kimi-K2-Thinking/raw/main/config.json)): 61 layers, 384 routed experts, 8 active per token, 1 shared expert, `moe_intermediate_size` 2048, `hidden_size` 7168, `num_nextn_predict_layers` 0.
- Per routed expert: 3 × 7168 × 2048 = 44.0 M parameters = 22.0 MB at 4-bit.
- Plain token, everything at 4-bit: routed 60 layers × 8 × 22.0 MB = 10.6 GB, plus always-read weights (attention, shared expert, first dense layer, lm_head) ~10.4 B parameters ≈ 5.2 GB. Total ≈ 15.8 GB (**estimate**, matches the project's ~16 GB).
- The always-read part is read once per pass however many tokens are verified. Only the routed part grows.
- The KV cache is also read once per pass, but attention math grows with T (see "Long context").

### Expected union size

- Independent routing (upper bound on cost): each token picks 8 of 384 uniformly. Expected distinct experts per layer for T tokens = 384 × (1 − (1 − 8/384)^T).
- Real routing is **not** independent. Adjacent tokens share experts.
- Measured on Kimi-K2.5 (8 of 384): 4 tokens (K=3) activate **23.3** distinct experts per layer, versus 30.2 under independence and 31.0 under uniform. Adjacent-token overlap is 29.6%, versus 4.0% under independence. Source: [arXiv 2610.38981](https://arxiv.org/abs/2610.38981), Tables 2 and 3 (read from the HTML version).
- Other measured points, same source: Qwen3-30B (8 of 128) 19.5 vs 26.9 independent; Qwen2-57B (8 of 64) 24.6 vs 26.0.
- Same paper: temporal overlap removes a further 21–34% of unique experts beyond the independence baseline in highly sparse models.
- Cross-check, other source ([arXiv 2610.34440](https://arxiv.org/abs/2610.34440)): next-token expert reuse of 0.36 (OLMoE), 0.48 (Qwen3-30B), 0.49 (gpt-oss-20b). Models with 64–128 experts, not 384.
- Only one Kimi point exists (T = 4). The script fits one parameter to it: every token after the first counts as 0.658 of an independent token. Extrapolating to T = 2..9 is an **estimate**. Real overlap falls with distance: mean overlap across eight models drops from 35.1% (step 1) to 26.4% (step 3) in the same paper, so the fit is likely optimistic at large k.
- Data is for text routing under their prompts. Our workload (long reasoning, code) may differ. **Unverified for our traces.** Collecting routing traces is already on the roadmap.

## Script and output

`tools/perf/spec_decode_moe.py` (stdlib only). Run: `python tools/perf/spec_decode_moe.py`.

Model:

- T = k + 1 tokens per pass (k drafts + the last accepted token).
- Union size from the independent formula, or from the locality fit above.
- Tokens per pass = (1 − α^(k+1)) / (1 − α). Constant α for every draft position: **optimistic**, real acceptance falls with depth.
- Draft cost: extra GB read per draft token. 0.3 GB for an MTP-style head (**estimate**: one layer ≈ 0.5 B parameters at 4-bit, see below); 1.0 GB for a 1–2 B dense draft at 4-bit.
- Tree drafts (EAGLE-style, more than k+1 tokens verified) cost more than shown.
- Case A is the project assumption (everything 4-bit). Case B keeps attention, shared experts, the dense layer and lm_head in 16-bit, as the official Kimi-K2-Thinking checkpoint appears to (see "Side finding").

```
## Case A: everything 4-bit (project assumption)

plain token: 15.8 GB (routed 10.6 + fixed 5.2)

| k | tokens in pass | unique experts/layer, independent | unique, locality fit | bytes vs 1 token, independent | bytes vs 1 token, locality |
|---|---|---|---|---|---|
| 1 | 2 | 15.8 | 13.2 | 1.66x | 1.43x |
| 2 | 3 | 23.5 | 18.3 | 2.30x | 1.86x |
| 3 | 4 | 31.0 | 23.3 | 2.93x | 2.28x |
| 4 | 5 | 38.4 | 28.3 | 3.54x | 2.70x |
| 5 | 6 | 45.6 | 33.2 | 4.15x | 3.11x |
| 6 | 7 | 52.6 | 38.0 | 4.74x | 3.51x |
| 7 | 8 | 59.5 | 42.7 | 5.32x | 3.91x |
| 8 | 9 | 66.3 | 47.4 | 5.88x | 4.30x |

Net speedup, MTP head, 0.3 GB per draft token

| k | a=0.6 indep | a=0.6 local | a=0.8 indep | a=0.8 local | a=0.9 indep | a=0.9 local |
|---|---|---|---|---|---|---|
| 1 | 0.96x | 1.10x | 1.07x | 1.24x | 1.13x | 1.31x |
| 2 | 0.84x | 1.03x | 1.04x | 1.28x | 1.16x | 1.43x |
| 3 | 0.73x | 0.93x | 0.99x | 1.26x | 1.15x | 1.47x |
| 4 | 0.64x | 0.83x | 0.93x | 1.21x | 1.13x | 1.48x |
| 5 | 0.56x | 0.74x | 0.87x | 1.15x | 1.10x | 1.46x |
| 6 | 0.50x | 0.67x | 0.81x | 1.09x | 1.08x | 1.44x |
| 7 | 0.45x | 0.61x | 0.76x | 1.03x | 1.05x | 1.41x |
| 8 | 0.41x | 0.56x | 0.72x | 0.97x | 1.02x | 1.37x |

Net speedup, 1-2B dense draft at 4-bit, 1.0 GB per draft token

| k | a=0.6 indep | a=0.6 local | a=0.8 indep | a=0.8 local | a=0.9 indep | a=0.9 local |
|---|---|---|---|---|---|---|
| 1 | 0.93x | 1.07x | 1.05x | 1.20x | 1.10x | 1.27x |
| 2 | 0.81x | 0.99x | 1.01x | 1.23x | 1.12x | 1.36x |
| 3 | 0.70x | 0.88x | 0.95x | 1.19x | 1.10x | 1.39x |
| 4 | 0.61x | 0.78x | 0.89x | 1.14x | 1.08x | 1.39x |
| 5 | 0.53x | 0.70x | 0.83x | 1.08x | 1.05x | 1.37x |
| 6 | 0.47x | 0.62x | 0.77x | 1.02x | 1.02x | 1.34x |
| 7 | 0.43x | 0.56x | 0.72x | 0.96x | 0.99x | 1.31x |
| 8 | 0.39x | 0.51x | 0.68x | 0.90x | 0.96x | 1.27x |

Tokens per pass (a = acceptance of each draft token given the previous)

| k | a=0.6 | a=0.8 | a=0.9 |
|---|---|---|---|
| 1 | 1.60 | 1.80 | 1.90 |
| 2 | 1.96 | 2.44 | 2.71 |
| 3 | 2.18 | 2.95 | 3.44 |
| 4 | 2.31 | 3.36 | 4.10 |
| 5 | 2.38 | 3.69 | 4.69 |
| 6 | 2.43 | 3.95 | 5.22 |
| 7 | 2.46 | 4.16 | 5.70 |
| 8 | 2.47 | 4.33 | 6.13 |

## Case B: always-read weights (attention, shared experts, dense layer, lm_head) in 16-bit

plain token: 31.4 GB (routed 10.6 + fixed 20.8)

| k | tokens in pass | unique experts/layer, independent | unique, locality fit | bytes vs 1 token, independent | bytes vs 1 token, locality |
|---|---|---|---|---|---|
| 1 | 2 | 15.8 | 13.2 | 1.33x | 1.22x |
| 2 | 3 | 23.5 | 18.3 | 1.65x | 1.43x |
| 3 | 4 | 31.0 | 23.3 | 1.97x | 1.64x |
| 4 | 5 | 38.4 | 28.3 | 2.28x | 1.85x |
| 5 | 6 | 45.6 | 33.2 | 2.58x | 2.06x |
| 6 | 7 | 52.6 | 38.0 | 2.88x | 2.26x |
| 7 | 8 | 59.5 | 42.7 | 3.17x | 2.46x |
| 8 | 9 | 66.3 | 47.4 | 3.45x | 2.66x |

Net speedup, MTP head, 0.3 GB per draft token

| k | a=0.6 indep | a=0.6 local | a=0.8 indep | a=0.8 local | a=0.9 indep | a=0.9 local |
|---|---|---|---|---|---|---|
| 1 | 1.19x | 1.30x | 1.34x | 1.47x | 1.42x | 1.55x |
| 2 | 1.17x | 1.35x | 1.46x | 1.68x | 1.62x | 1.87x |
| 3 | 1.09x | 1.30x | 1.48x | 1.76x | 1.72x | 2.06x |
| 4 | 0.99x | 1.22x | 1.45x | 1.78x | 1.77x | 2.16x |
| 5 | 0.91x | 1.13x | 1.40x | 1.75x | 1.78x | 2.22x |
| 6 | 0.83x | 1.05x | 1.35x | 1.70x | 1.78x | 2.25x |
| 7 | 0.76x | 0.97x | 1.29x | 1.64x | 1.76x | 2.25x |
| 8 | 0.70x | 0.90x | 1.23x | 1.58x | 1.73x | 2.24x |

Net speedup, 1-2B dense draft at 4-bit, 1.0 GB per draft token

| k | a=0.6 indep | a=0.6 local | a=0.8 indep | a=0.8 local | a=0.9 indep | a=0.9 local |
|---|---|---|---|---|---|---|
| 1 | 1.17x | 1.28x | 1.32x | 1.44x | 1.40x | 1.52x |
| 2 | 1.14x | 1.31x | 1.42x | 1.63x | 1.58x | 1.81x |
| 3 | 1.05x | 1.25x | 1.43x | 1.70x | 1.67x | 1.98x |
| 4 | 0.96x | 1.16x | 1.40x | 1.70x | 1.70x | 2.07x |
| 5 | 0.87x | 1.07x | 1.35x | 1.66x | 1.71x | 2.11x |
| 6 | 0.79x | 0.99x | 1.29x | 1.61x | 1.70x | 2.13x |
| 7 | 0.72x | 0.91x | 1.23x | 1.55x | 1.68x | 2.12x |
| 8 | 0.67x | 0.85x | 1.17x | 1.48x | 1.65x | 2.10x |

Tokens per pass (a = acceptance of each draft token given the previous)

| k | a=0.6 | a=0.8 | a=0.9 |
|---|---|---|---|
| 1 | 1.60 | 1.80 | 1.90 |
| 2 | 1.96 | 2.44 | 2.71 |
| 3 | 2.18 | 2.95 | 3.44 |
| 4 | 2.31 | 3.36 | 4.10 |
| 5 | 2.38 | 3.69 | 4.69 |
| 6 | 2.43 | 3.95 | 5.22 |
| 7 | 2.46 | 4.16 | 5.70 |
| 8 | 2.47 | 4.33 | 6.13 |
```

How to read it:

- Case A, independent routing: speculation is a loss at α = 0.6, break-even at α = 0.8, +10–16% at α = 0.9.
- Case A, locality fit: best cell ≈ 1.5× (α = 0.9, k = 3–4, MTP-sized draft). At α = 0.8 the peak is 1.28× at k = 2. Beyond k ≈ 4 it falls.
- Case B (16-bit always-read weights): the fixed part is bigger and is amortised, so gains are larger: 1.3–1.8× at α = 0.8. This is the case to check first.
- The best k is small (1–4) in every case. Long drafts lose because the union grows faster than accepted tokens.

## Published measurements

### DeepSeek V3 MTP

- Second-token acceptance rate 85–90% across topics; "1.8 times TPS". Source: DeepSeek-V3 report, section 5.4.3, [arXiv 2412.19437](https://arxiv.org/abs/2412.19437).
- The report does not say the batch size or hardware for the 1.8× figure. Treat as a serving figure, not a bandwidth-bound batch-1 figure.
- SGLang on AMD MI300X: 1.25–2.11× with MTP, falling as concurrency rises ([AMD ROCm notebook](https://rocm.docs.amd.com/projects/ai-developer-hub/en/v16.0/notebooks/inference/mtp.html), [LMSYS blog](https://www.lmsys.org/blog/2025-07-17-mtp)). Concurrency-1 value not isolated in what I read.
- DeepSeek V3 has 256 routed experts, 8 per token. Same sparsity class as K2.

### Kimi K2 family

- Kimi K2 and K2-Thinking: `num_nextn_predict_layers` = 0 in `config.json`. **No MTP head ships.** I found no official or community draft for original K2 or K2-Thinking. NVIDIA has a [`Kimi-K2.5-Thinking-Eagle3`](https://huggingface.co/nvidia/Kimi-K2.5-Thinking-Eagle3) card, but that is K2.5. Absence is from searches only: **unverified**.
- Drafts exist for later versions:
  - K2.5: [lightseekorg/kimi-k2.5-eagle3-mla](https://huggingface.co/lightseekorg/kimi-k2.5-eagle3-mla). EAGLE-3 with MLA, **3 B parameters BF16**, 3 draft steps, 4 draft tokens. Acceptance length 2.60–3.14 (MTBench 2.94, GSM8K 3.02, HumanEval 2.97, MATH500 3.05, AIME 3.14, MMStar 2.60). Trained on regenerated data from K2.5.
  - K2.5 on AMD MI355X: 1.69–1.90× (BF16 draft) and 2.00× (FP8 draft) throughput at concurrency ≥ 4 ([AMD blog](https://rocm.blogs.amd.com/artificial-intelligence/eagle3-speculative-decoding/README.html), [ATOM docs](https://rocm.docs.amd.com/projects/atom/en/latest/eagle3_speculative_decoding.html) quote 3.04 tokens per pass).
  - K2.6: EAGLE 3.1 draft `lightseekorg/kimi-k2.6-eagle3.1-mla`; vLLM reports **2.03×** per-user throughput at concurrency 1 (1.71× at 4, 1.66× at 16), 3 speculative tokens, GB200 TP=4, NVFP4, coding data ([vLLM blog, 2026-05-26](https://vllm.ai/blog/2026-05-26-eagle-3-1)).
  - Also K2.6/K2.7/K3 drafts from community authors on Hugging Face.
- Implied α: acceptance length ≈ 3.0 with 3 drafts gives α ≈ 0.81 per position (my calculation, uses the constant-α model). That is the α = 0.8 column.

### Papers on speculation for MoE

| Paper | Finding | Link |
|---|---|---|
| Utility-Driven Speculative Decoding for MoE ("Cascade", 2025) | Static speculation slows 18 of 35 model-task pairs, up to 1.5× slower. Mixtral K=3 on math: −54%. Verification up to ~3× the data. Cascade picks K at run time: slowdown capped at 5%, +7–14% over static K. Models up to 64 experts; n-gram drafts (EAGLE on Mixtral only). | [2506.20675](https://arxiv.org/abs/2506.20675) |
| MoE-Spec: Expert Budgeting for Efficient Speculative Decoding (2026) | OLMoE: a 127-token tree activates 54 of 64 experts per layer. Capping experts per layer in verification (lossy) gives +10–30% over EAGLE-3 on OLMoE, Qwen3-30B-A3B, Mixtral. | [2602.16052](https://arxiv.org/abs/2602.16052) |
| Why Speculative Decoding Works Better Than Predicted on Sparse MoE Models (2026) | 10 MoEs, 30B–1T, 8–512 experts. Fine-grained models peak at batch size 1 on H100, not at medium batch. Causes: routing overlap across draft tokens, MoE kernels using bandwidth better than attention, L2 cache absorbing repeated reads. Measured target efficiency at batch 1: Kimi-K2.5 INT4 TP8 0.752, DeepSeek-V3 FP8 TP8 0.785 (1.0 = verification as cheap as one token). | [2610.38981](https://arxiv.org/abs/2610.38981) |
| Speculative Decoding for MoE Models: Expert Bytes, Kernel Bandwidth and the Best Draft Length (2026) | Step time ≈ requested bytes ÷ effective bandwidth + fixed time. A deduplicating kernel (reads each expert once) was slower than a per-slot kernel on three engines, so dedup wins only above 5–8 tokens per pass, or never. Best draft length is a staircase in α. OLMoE: unique-byte share 0.82 at 2 tokens, 0.50 at 8. Tested on Apple M4 Max and RTX 4070 Ti SUPER. | [2610.34440](https://arxiv.org/abs/2610.34440) |
| MoESD (2025) | Moderate batch sizes: all experts already active, so extra draft tokens are cheap. Up to 2.29× on Qwen2-57B-A14B. Not batch 1. | [2505.19645](https://arxiv.org/abs/2505.19645) |
| MoE-SpeQ (2025) | Quantized (INT4) draft predicts the experts the full model will use, to prefetch from host memory (offloading). Up to 2.34× over an offloading baseline on Phi-MoE. Solves a problem we do not have: our full model is in DRAM. | [2511.14102](https://arxiv.org/abs/2511.14102) |
| SP-MoE, S2-MoE, SPICE, Prefetch-Steered Routing | Offloading and prefetch variants. One reports at k = 16 on OLMoE about 40 of 64 experts per layer needed. Not read in detail. | [2510.10302](https://arxiv.org/abs/2510.10302), [2608.15018](https://arxiv.org/abs/2608.15018), [2608.21240](https://arxiv.org/abs/2608.21240), [2610.34721](https://arxiv.org/abs/2610.34721) |

Why GPU numbers do not carry over:

- A GPU at batch 1 on a 1T MoE (TP4 or TP8) is not purely bandwidth-bound. Part of the step is launch, communication and low-utilisation kernels, which a verification pass amortises. [2610.38981](https://arxiv.org/abs/2610.38981) names kernel bandwidth utilisation and L2 reuse.
- Our card reads weights as a pure stream. Time ≈ bytes ÷ bandwidth. The model in this note is therefore the right first-order model for us, and it is stricter.
- The two sources agree on direction: more unique experts, more bytes, lower gain. They differ on how much locality saves.

## Draft placement on our card

Sizes are **estimates** from stated parameter counts.

| Draft | Weights | Read per draft token | Share of a 15.8 GB token |
|---|---|---|---|
| MTP-style head, one MoE layer like K2's | ~0.5 B params, 0.25 GB at 4-bit | ~0.3 GB incl. embeddings if not shared | ~2% |
| EAGLE-3 draft for K2.5 as published | 3 B params, 6 GB BF16 | 6 GB (1.5 GB at 4-bit) | 38% (10% at 4-bit) |
| 1–3 B dense draft, 4-bit | 0.5–1.5 GB | 0.5–1.5 GB | 3–10% |
| n-gram / prompt lookup | no weights | 0 | 0 |

- Capacity is not a problem: 0.5–6 GB of 768 GB.
- On-chip SRAM is not enough: 100–500 MB total across the card. A 0.5–1.5 GB draft lives in DRAM, so every draft token costs DRAM reads.
- Placement follows D-0002: slice the draft across all pods like any other weights, so draft reads use all ~550 GB/s. Bandwidth, not capacity, is what a draft costs.
- A draft step is a serial chain: k drafts take k extra passes of the draft, each one small but latency-bound by per-layer syncs. Not modelled here.
- Only a draft under ~200 M parameters (≈100 MB at 4-bit) would fit in SRAM and read at SRAM speed. No such draft exists for K2. **Unverified** that one would reach useful acceptance.
- The published K2.5 draft has an embedding table and lm_head that are likely tied to the target vocabulary (163,840 × 7,168 = 1.17 B parameters each). If shared with the target, the real draft cost is lower. Unknown.
- The draft must be trained on the target model's outputs. A draft for K2.5 will not work well on K2 (acceptance depends on the match). Training one needs outputs from the target, which a home user cannot generate easily.

## Long context

- Past ~40K tokens decode is limited by the MAC array, not bandwidth ([compute-at-long-context.md](compute-at-long-context.md)).
- Verification of T tokens does T times the attention MACs. The KV read is shared, the math is not.
- At long context speculation moves work to the resource that is already the bottleneck. **Estimate**: it helps little or hurts beyond ~40K on the 32×32 baseline array. Not simulated.

## Side finding

- 🔴 The Kimi-K2-Thinking `config.json` quantization `ignore` list keeps `lm_head`, all `self_attn` modules, `shared_experts` and the dense MLP out of 4-bit (group size 32, symmetric int4 for the rest). So the official checkpoint reads far more than 16 GB per token if those weights stay 16-bit: ~10.4 B × 2 B = 20.8 GB, plus 10.6 GB routed ≈ **31 GB** (Case B above, **estimate**; the actual dtype of the ignored modules is not in the config).
- At 550 GB/s that is ~17.5 tok/s instead of ~35. Quantizing attention and shared weights ourselves (8-bit or 4-bit) is a quality question to test.
- This is outside the question asked but changes every bytes-per-token figure in the repo.

## Recommendation

1. 🔴 Do not design the card around speculative decoding. The card reaches ~35 tok/s at short context from bandwidth alone (550 ÷ 15.8, **estimate**), above the 20 tok/s goal. Speculation adds at most ~1.3–1.5× in Case A, and is a loss with a weak draft.
2. Support it in the sequencer as a cheap option: a verification pass over T = 2–4 tokens (needs the expert router to build a union and fetch each expert once per layer, and the MAC array to handle T vectors, which it can since it works on vectors anyway). Cost: small.
3. If used, pick k = 1–2 (MTP-style) or k ≤ 3. Past k = 4 (Case A) or k = 4–6 (Case B) the gain is flat or falls in every case in the table.
4. Start with n-gram / prompt-lookup drafts: zero weights, zero draft bytes, good on code and repetitive text. Cascade's results show they also win or lose by task, so enable by measured utility (tokens gained ÷ bytes added), as Cascade does, not always on.
5. Use an MTP head or EAGLE-3 draft only if the user's model ships one (K2.5 and later have community EAGLE-3 drafts; original K2 has none). Budget 0.3–1.5 GB of DRAM reads per draft token; the 3 B BF16 K2.5 draft (6 GB) is too heavy unless quantized to 4-bit.
6. Re-run this model with routing traces from the project's own workload. The locality fit rests on one Kimi data point at T = 4. The two numbers to measure: unique experts for T = 2..8 and acceptance per position for our draft.
7. Decide the precision of attention and shared weights first (see "Side finding"): it changes both the baseline speed and the value of speculation.

## Not verified

- Union size beyond T = 4 for Kimi: extrapolated.
- Acceptance per draft position: a constant α is assumed.
- DeepSeek V3's 1.8× setting (batch size, hardware).
- Whether any draft or MTP head exists for original K2 / K2-Thinking: searches only.
- Real draft sizes: layer counts and tied embeddings of the K2.5 draft not published on the card.
- dtype of the `ignore`d modules in the K2-Thinking checkpoint.
- 2610.34721 (k = 16 on OLMoE, 40 of 64 experts): from a search summary, paper body not read. 2610.34440 and 2610.38981 PDFs were read through their HTML pages; the arXiv IDs in the 26xx range are as returned by search and fetch.
- Numbers on MoE-SpeQ, SP-MoE, S2-MoE, SPICE: search summaries only.
