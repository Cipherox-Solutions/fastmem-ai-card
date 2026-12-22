# Routing tools

Measure how a mixture-of-experts model picks experts per token: reuse, cache hit rates, next-layer guessing.
These numbers decide whether a cheaper card with part of the experts in DRAM and the rest in flash can work
(see `.docs/research/measure-expert-routing.md` and decision D-0010).

| File | What |
|---|---|
| `log_vllm.py` | Big models (Kimi K2 class) on a rented GPU server: vLLM returns each token's expert picks. |
| `log_hf.py` | Small models: hooks on each router in Hugging Face transformers; also logs next-layer guesses. |
| `analyze.py` | Turns traces into LRU/static hit rates, reuse, locality, guess accuracy and prompt touch. |
| `routing_trace.py` | The trace file format (`.npz`) shared by all three. |
| `prompts.example.jsonl` | Prompt file format: `{"messages": [...]}` or `{"prompt": "..."}` per line. |

## Run on a rented GPU server

AI APIs such as OpenRouter return only text, so they cannot show router picks. Rent a Linux GPU machine
(RunPod, Lambda, Vast.ai) and copy this folder to it.
Step by step, with prices: `.docs/research/rent-gpu.md`.

🔴 Run step 1 before renting the 8-GPU server. The scripts are tested only on tiny random models, and
`log_vllm.py` has not run on real vLLM yet; a failure here costs ~$2, not ~$150.

1. Cross-check on one ~$1–3/h GPU: run both loggers on the same model and prompts at temperature 0.
   Prompt-token picks should match apart from a few near-ties from bf16 rounding. Pin the vLLM version that passes.

```sh
pip install -r requirements-hf.txt -r requirements-vllm.txt
python log_hf.py --model Qwen/Qwen3-30B-A3B --prompts prompts.example.jsonl --out traces/hf.npz
python log_vllm.py --model Qwen/Qwen3-30B-A3B --temperature 0 --prompts prompts.example.jsonl --out traces/vllm.npz
python compare_traces.py traces/hf.npz traces/vllm.npz
```

2. Small model, real prompts:

```sh
pip install -r requirements-hf.txt
python log_hf.py --model allenai/OLMoE-1B-7B-0924-Instruct --prompts prompts.jsonl --out traces/olmoe.npz
```

3. Kimi K2 class, 8× H200 (~600 GB of weights at INT4; most of the time is the download):

```sh
pip install -r requirements-vllm.txt
python log_vllm.py --model moonshotai/Kimi-K2-Thinking --tp 8 --trust-remote-code \
    --prompts prompts.jsonl --out traces/kimi-k2.npz
```

Copy `traces/` back, then analyse anywhere (numpy only):

```sh
python analyze.py traces/*.npz --json traces/results.json
```

## Tests

CPU only, in Docker, on tiny randomly initialised models (no downloads of model weights):

```sh
docker build -t routing-tools-test . && docker run --rm routing-tools-test && docker rmi routing-tools-test
```

## Notes

- `log_hf.py` reads the picks the router itself returns (transformers 5.x routers return their top-k indices,
  including DeepSeek-V3 / Kimi K2 grouped, bias-corrected routing). If a router returns only logits and routes with
  a bias or groups elsewhere, it stops with an error rather than guess.
- `log_hf.py` on Kimi K2 itself (remote code, INT4 weights) is untested; use `log_vllm.py` there (D-0010).
- vLLM writes zero rows for dense layers; `log_vllm.py` drops them, keeping MoE layers only.
- The LRU cache in `analyze.py` persists across documents, like a card serving one user's chats in a row.
