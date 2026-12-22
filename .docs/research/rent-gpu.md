# Renting a GPU server for routing measurements

How to run `tools/routing/` on a rented Linux GPU machine. AI APIs (OpenRouter and similar) return only text, so they cannot show which experts a model picks (D-0010).

Prices are **estimates from public pricing pages, 2026-12-15**. Check the live price before you start.

## Which machine

| Step | Model | Weights on disk | Machine | Price (estimate) |
|---|---|---|---|---|
| 1. Cross-check both loggers | Qwen/Qwen3-30B-A3B | 61 GB | 1× A100 80 GB or 1× H100 80 GB | ~$2–3/h (RunPod A100 80 GB $2.09–2.19, H100 PCIe $2.89); Vast.ai A100 often under $1/h |
| 2. Small models, real prompts | OLMoE-1B-7B, DeepSeek-V2-Lite | 14–32 GB | same | same |
| 3. Kimi K2 class | moonshotai/Kimi-K2-Thinking | 594 GB | 8× H200 (or 8× H100 with care for memory) | ~$37–42/h (RunPod H200 $5.29/GPU-h; Lambda 8× H100 SXM $4.59/GPU-h) |

- Free tiers (Kaggle 2× T4 16 GB, Colab 1× T4) are too small for step 1 in bf16. They fit only a 4-bit model, which changes routing slightly. Not used.
- Step 3 time is mostly the download: plan ~3–4 h, ~$150 at 8× H200 (estimate).
- Run step 1 first. It proves `log_vllm.py` works for a few dollars before the expensive run.

## Providers

- **RunPod**: per-second billing, SSH with your own key, network volumes. Good default.
- **Lambda**: on-demand 8-GPU nodes, simple; fewer GPU types.
- **Vast.ai**: cheapest, a marketplace of hosts. Pick a "verified" host; others can be slow or stop.

## Steps (RunPod; others are similar)

The account and the payment method are yours: create them in the provider's own site.

1. Add your SSH public key in the account settings (RunPod: Settings → SSH public keys).
2. For step 3 only: create a network volume of ~700 GB in the same region as the GPUs, so a restarted pod need not download again. For steps 1–2 the pod's own disk (~150 GB) is enough.
3. Deploy a pod: pick the GPU and count, a PyTorch or vLLM template, attach the volume, set the container disk.
4. Copy the scripts to it from your PC. Copy only this folder:

   ```sh
   scp -P <port> -r tools/routing root@<pod-ip>:/workspace/
   ```

   🔴 The repo is private. Do not clone it on the rented machine, and do not put a GitHub token, SSH private key or other secret on it. It is someone else's computer.
5. On the pod, follow `tools/routing/README.md`: install the requirements, run the loggers, run `compare_traces.py` for step 1.
6. Copy the traces back:

   ```sh
   scp -P <port> -r root@<pod-ip>:/workspace/routing/traces ./tools/routing/traces
   ```

7. 🔴 Stop paying: **terminate** the pod (stopping it still bills its disk), then **delete** the network volume. A network volume bills every hour until it is deleted, even with no pod.
8. Run `analyze.py` on your PC (numpy only) and record the results.

## After the run

- Put the summary numbers in `.docs/research/expert-offload.md` and the calculator's locality presets.
- Traces stay out of git (`tools/routing/traces/` is ignored); keep them in `.local/` or object storage.
