"""Log per-token expert picks of a big MoE model with vLLM's routed-experts output.

Runs on a rented GPU server. Example (Kimi K2 class on 8 GPUs):
    python log_vllm.py --model moonshotai/Kimi-K2-Thinking --tp 8 --trust-remote-code \
        --prompts prompts.jsonl --out traces/kimi-k2.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from transformers import AutoConfig
from vllm import LLM, SamplingParams

from routing_trace import Trace, doc_rows, load_prompts, moe_shape


def to_text(item: dict, tokenizer) -> str:
    if "prompt" in item:
        return str(item["prompt"])
    return tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True, tokenize=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tp", type=int, default=1, help="tensor-parallel GPUs")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-model-len", type=int, default=16384)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    num_experts, top_k = moe_shape(AutoConfig.from_pretrained(args.model, trust_remote_code=args.trust_remote_code))
    if top_k < 2:
        raise ValueError("top_k must be at least 2 to tell dense layers (all-zero rows) from MoE layers")

    llm = LLM(
        args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        trust_remote_code=args.trust_remote_code,
        enable_return_routed_experts=True,
    )
    tokenizer = llm.get_tokenizer()
    texts = [to_text(item, tokenizer) for item in load_prompts(args.prompts)]
    outputs = llm.generate(texts, SamplingParams(max_tokens=args.max_new_tokens, temperature=args.temperature))

    experts, docs, generated = [], [], []
    for index, output in enumerate(outputs):
        completion = output.outputs[0]
        routed = completion.routed_experts
        if routed is None:
            raise RuntimeError(f"document {index}: no routed_experts; is this vLLM version too old?")
        doc, gen = doc_rows(index, len(output.prompt_token_ids), len(completion.token_ids))
        if routed.shape[0] != doc.shape[0] or routed.shape[2] != top_k:
            raise RuntimeError(f"document {index}: routed_experts shape {routed.shape}, expected ({doc.shape[0]}, *, {top_k})")
        experts.append(routed.astype(np.int16))
        docs.append(doc)
        generated.append(gen)

    all_experts = np.concatenate(experts)
    # vLLM fills dense (non-MoE) layers with zeros; an MoE row has top_k distinct IDs, so it is never all zero.
    moe_layers = np.flatnonzero(np.any(all_experts != 0, axis=(0, 2)))
    trace = Trace(
        model=args.model,
        num_experts=num_experts,
        top_k=top_k,
        experts=all_experts[:, moe_layers],
        doc=np.concatenate(docs),
        generated=np.concatenate(generated),
        meta={"logger": "vllm", "moe_layer_visits": moe_layers.tolist(), "temperature": args.temperature},
    )
    trace.save(args.out)
    print(f"saved {args.out}: {trace.experts.shape[0]} tokens, {trace.layers} MoE layers, {len(outputs)} documents")


if __name__ == "__main__":
    main()
