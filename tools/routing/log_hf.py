"""Log per-token expert picks of a small MoE model with Hugging Face transformers, plus next-layer guesses.

The guess for layer N+1 feeds layer N's router input into layer N+1's router (as in Mixtral offloading,
Eliseev & Mazur 2023). vLLM cannot do this, so big models use log_vllm.py and guess from picks only.

    python log_hf.py --model allenai/OLMoE-1B-7B-0924-Instruct --prompts prompts.jsonl --out traces/olmoe.npz
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from routing_trace import NO_GUESS, Trace, doc_rows, load_prompts, moe_shape

ROUTER_NAME = re.compile(r"layers\.(\d+)\.(?:mlp|block_sparse_moe)\.(?:gate|router)$")


def find_routers(model: nn.Module) -> list[nn.Module]:
    found = sorted(
        ((int(match.group(1)), module) for name, module in model.named_modules() if (match := ROUTER_NAME.search(name))),
        key=lambda item: item[0],
    )
    if not found:
        raise RuntimeError("no MoE routers found (expected modules named layers.N.mlp.gate or .router)")
    return [module for _, module in found]


def picks_from_output(output: Any, router: nn.Module, num_experts: int, top_k: int) -> torch.Tensor:
    """Expert IDs (tokens, top_k) from a router's output: its own indices if it returns them, else top-k of its logits."""
    parts = output if isinstance(output, (tuple, list)) else (output,)
    tensors = [part for part in parts if isinstance(part, torch.Tensor)]
    for tensor in tensors:
        if not tensor.is_floating_point() and tensor.shape[-1] == top_k:
            return tensor.reshape(-1, top_k)
    if any(hasattr(router, name) for name in ("e_score_correction_bias", "n_group")):
        raise RuntimeError(
            f"{type(router).__name__} routes with bias or expert groups outside the router, so top-k of its logits "
            "is not what the model picks. Use log_vllm.py for this model."
        )
    for tensor in tensors:
        if tensor.is_floating_point() and tensor.shape[-1] == num_experts:
            return tensor.reshape(-1, num_experts).topk(top_k, dim=-1).indices
    raise RuntimeError(f"cannot read expert picks from {type(router).__name__} output")


class RoutingRecorder:
    """Forward hooks on every router: records picks and the next layer's guess for each forward pass."""

    def __init__(self, routers: list[nn.Module], num_experts: int, top_k: int) -> None:
        self.routers, self.num_experts, self.top_k = routers, num_experts, top_k
        self.picks: dict[int, list[torch.Tensor]] = defaultdict(list)
        self.guesses: dict[int, list[torch.Tensor]] = defaultdict(list)
        self.guessing = False
        self.handles = [router.register_forward_hook(self.hook_for(layer)) for layer, router in enumerate(routers)]

    def hook_for(self, layer: int):
        def hook(router: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            if self.guessing:
                return
            picks = picks_from_output(output, router, self.num_experts, self.top_k)
            self.picks[layer].append(picks.cpu())
            if layer + 1 < len(self.routers):
                following = self.routers[layer + 1]
                device = next(following.parameters()).device
                self.guessing = True
                try:
                    guess_output = following(inputs[0].to(device))
                finally:
                    self.guessing = False
                self.guesses[layer + 1].append(picks_from_output(guess_output, following, self.num_experts, self.top_k).cpu())

        return hook

    def take(self) -> tuple[np.ndarray, np.ndarray]:
        """(picks, guesses) as (tokens, layers, top_k) arrays for everything recorded since the last call."""
        layers = len(self.routers)
        picks = torch.stack([torch.cat(self.picks[layer]) for layer in range(layers)], dim=1).numpy()
        guesses = np.full_like(picks, NO_GUESS)
        for layer in range(1, layers):
            guesses[:, layer] = torch.cat(self.guesses[layer]).numpy()
        self.picks.clear()
        self.guesses.clear()
        return picks, guesses

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


@torch.inference_mode()
def record(model: nn.Module, prompts: list[torch.Tensor], max_new_tokens: int, model_name: str) -> Trace:
    """Greedy generation for each prompt (token IDs, shape (1, n)) with the routers recorded."""
    num_experts, top_k = moe_shape(model.config)
    recorder = RoutingRecorder(find_routers(model), num_experts, top_k)
    experts, guesses, docs, generated = [], [], [], []
    try:
        for index, prompt in enumerate(prompts):
            output = model.generate(prompt, max_new_tokens=max_new_tokens, min_new_tokens=1, do_sample=False)
            picks, guess = recorder.take()
            doc, gen = doc_rows(index, prompt.shape[1], output.shape[1] - prompt.shape[1])
            if picks.shape[0] != doc.shape[0]:
                raise RuntimeError(f"document {index}: recorded {picks.shape[0]} rows, expected {doc.shape[0]}")
            experts.append(picks)
            guesses.append(guess)
            docs.append(doc)
            generated.append(gen)
    finally:
        recorder.close()
    return Trace(
        model=model_name,
        num_experts=num_experts,
        top_k=top_k,
        experts=np.concatenate(experts),
        doc=np.concatenate(docs),
        generated=np.concatenate(generated),
        guess=np.concatenate(guesses),
        meta={"logger": "transformers", "decoding": "greedy"},
    )


def main() -> None:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), device_map="auto", trust_remote_code=args.trust_remote_code
    )
    prompts = []
    for item in load_prompts(args.prompts):
        if "prompt" in item:
            prompts.append(tokenizer(item["prompt"], return_tensors="pt").input_ids)
        else:
            encoded = tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True, return_tensors="pt")
            prompts.append(encoded if isinstance(encoded, torch.Tensor) else encoded["input_ids"])
    device = next(model.parameters()).device
    trace = record(model, [prompt.to(device) for prompt in prompts], args.max_new_tokens, args.model)
    trace.save(args.out)
    print(f"saved {args.out}: {trace.experts.shape[0]} tokens, {trace.layers} MoE layers, {len(prompts)} documents")


if __name__ == "__main__":
    main()
