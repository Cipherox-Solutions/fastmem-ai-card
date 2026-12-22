# Measuring expert reuse and prediction (roadmap phase 1)

The flash-cached card (`expert-offload.md`) depends on numbers nobody has published for 384-expert models. This is how we get them.

## What to measure

- Reuse: how often a token's experts were used by the tokens just before it.
- Hit rate for 10–90% of experts cached, under LRU and smarter cache rules.
- Prediction accuracy: how often layer N's data picks layer N+1's experts right.
- Experts touched by a real prompt (first-word wait).
- Expert load balance across pods.

## How

1. Logger: vLLM with `--enable-return-routed-experts` returns, per token, the expert IDs each MoE layer picked (shape tokens × MoE layers × top-k). A client script sends prompts and saves the arrays. Built for routing replay in RL training; needs prefix caching on and the Python API server ([docs](https://docs.vllm.ai/en/latest/training/routed_experts/)).
2. Next-layer guessing needs hidden states, which vLLM does not return:
   - small models: a forward hook on each router in Hugging Face transformers;
   - big models: estimate from the picks alone (layer N's picks predict layer N+1's).
3. Small models first: OLMoE, DeepSeek-V2-Lite, Qwen3-30B-A3B on one rented GPU (~$1–3/h) or a free Kaggle/Colab GPU (smallest only).
4. Kimi K2 class (~600 GB at INT4): a rented 8× H200 server (RunPod, Lambda, Vast.ai; **estimate** ~$37–42/h, 2026-12). Most of ~4 hours is downloading and loading weights: ~$150 per model. Steps: [rent-gpu.md](rent-gpu.md).
5. Prompts: a few hundred real chats, code tasks and long documents.
6. Analysis: replay the log through a cache simulator. The results replace the estimated reuse presets in the `index.html` offload calculator.

## Tools

- `tools/routing/` holds the scripts; its README has the commands for a rented GPU server.
  - `log_vllm.py`: big models through vLLM's routed-experts output.
  - `log_hf.py`: any transformers 5.x MoE model (including DeepSeek-V3 / Kimi K2 routing), with next-layer guesses from hidden states.
  - `analyze.py`: LRU and static (pinned hot experts) hit rates for 10–90% cached, reuse, the calculator's locality value, guess accuracy, prompt touch.
  - `compare_traces.py`: checks both loggers agree on the same model before the expensive run.
- Tested on tiny random Mixtral, Qwen3-MoE, OLMoE and DeepSeek-V3 models in Docker (CPU); the LRU numbers match a direct simulation exactly. Not yet run on a real model or real vLLM.
- First real step: a ~$2 single-GPU cross-check (Qwen3-30B-A3B, both loggers), then the 8× H200 run.

## Why not an AI API

- OpenRouter and other APIs return text (and at most token probabilities), never router picks. Measuring needs our own copy of the weights on a machine we control.

## Existing work

- No public per-token routing traces for Kimi K2 or DeepSeek-V3 were found.
- SGLang's expert distribution recorder (`--expert-distribution-recorder-mode`) counts expert use per forward pass for load balancing. It does not keep per-token order.
- Megatron-Core router tracing writes per-layer top-k picks to JSONL; it is tied to Megatron models.
- Papers on smaller models:
  - Eliseev & Mazur 2023 (arXiv 2312.17238): Mixtral offloading with an LRU cache and next-layer guessing.
  - SpecMD (arXiv 2602.03921): reports 88–92% hit rates with a "least-stale" rule; LRU/LFU fit expert access poorly.
  - ExpertFlow (arXiv 2410.17954): up to ~92% hit ratio.
  - MoE-Beyond (arXiv 2508.17137): logged DeepSeek-V2-Lite routing on ~7,000 prompts to train a predictor.
- These models have 8–64 experts per layer, so their hit rates may not carry over to 384.
