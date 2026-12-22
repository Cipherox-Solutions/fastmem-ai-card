"""Turn routing traces into the numbers the flash-offload card needs.

    python analyze.py traces/kimi-k2.npz [more.npz ...] [--json results.json]

Per trace, for generated tokens (prompt tokens only warm the cache):
- LRU hit rate: each layer keeps the C most recently used experts in DRAM; C = cached share x experts.
- Static hit rate: each layer pins its C most used experts and never swaps (measured on the same data, so optimistic).
- Reuse within w tokens: share of picks the same layer used in the previous w tokens of the same document.
- Locality: the `L` of the calculator's model hit = L + (1 - L) x cached share, solved from the LRU hit rate.
- Guess from picks: layer N's picks predict layer N+1's (co-occurrence table trained on the first half of documents).
- Guess from hidden: layer N's router input fed to layer N+1's router (only in traces from log_hf.py).
- Prompt touch: share of each layer's experts a prompt uses; these all load before the first output word.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from routing_trace import NO_GUESS, Trace

CACHED_SHARES = (0.1, 0.25, 0.5, 0.75, 0.9)
REUSE_WINDOWS = (1, 8, 32)
CHUNK_ROWS = 2048


def cache_size(share: float, num_experts: int) -> int:
    return max(1, round(share * num_experts))


def lru_pass(trace: Trace) -> tuple[np.ndarray, np.ndarray]:
    """LRU stack distance and age (tokens since the same layer last used the expert in this document) per generated pick.

    Stack distance = how many other experts the layer used since this one; LRU with C slots hits when it is below C.
    Never-used experts get distance = num_experts; age is a large number when unused in this document.
    """
    tokens, layers, top_k = trace.experts.shape
    experts = trace.experts.astype(np.int64)
    # Each pick gets its own stamp (row * top_k + slot), so a token's picks are ordered as they load, not tied.
    slot_stamps = np.arange(top_k)[None, :]
    layer_index = np.arange(layers)[:, None]
    last_use = np.full((layers, trace.num_experts), -1, dtype=np.int64)
    doc_start = np.zeros(tokens, dtype=np.int64)
    starts = np.flatnonzero(np.r_[True, trace.doc[1:] != trace.doc[:-1]])
    doc_start[starts] = starts
    doc_start = np.maximum.accumulate(doc_start)

    distances, ages = [], []
    for row in range(tokens):
        picks = experts[row]
        previous = last_use[layer_index, picks]
        if trace.generated[row]:
            distance = (last_use[:, None, :] > previous[:, :, None]).sum(axis=2)
            distance[previous < 0] = trace.num_experts
            age = row - previous // top_k
            age[previous < doc_start[row] * top_k] = np.iinfo(np.int32).max
            distances.append(distance.astype(np.int32))
            ages.append(age.astype(np.int32))
        last_use[layer_index, picks] = row * top_k + slot_stamps
    if not distances:
        raise ValueError(f"{trace.model}: trace has no generated tokens")
    return np.stack(distances), np.stack(ages)


def static_hits(trace: Trace, share: float) -> float:
    layers, num_experts = trace.layers, trace.num_experts
    counts = np.zeros((layers, num_experts), dtype=np.int64)
    for layer in range(layers):
        counts[layer] = np.bincount(trace.experts[:, layer].ravel(), minlength=num_experts)
    rank = np.empty_like(counts)
    rank[np.arange(layers)[:, None], np.argsort(-counts, axis=1, kind="stable")] = np.arange(num_experts)
    generated = trace.experts[trace.generated].astype(np.int64)
    picked_rank = rank[np.arange(layers)[None, :, None], generated]
    return float(np.mean(picked_rank < cache_size(share, num_experts)))


def overlap(guess: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Share of each row's actual picks that the guess contains. Both (rows, k)."""
    return (guess[:, :, None] == actual[:, None, :]).any(axis=1).mean(axis=1)


def guess_from_picks(trace: Trace) -> float | None:
    docs = np.unique(trace.doc)
    if docs.size >= 2:
        train = trace.doc <= docs[docs.size // 2 - 1]
    else:
        train = np.arange(trace.doc.size) < trace.doc.size // 2
    test = ~train & trace.generated
    if trace.layers < 2 or not test.any():
        return None
    num_experts, top_k = trace.num_experts, trace.top_k
    experts = trace.experts.astype(np.int64)
    scores = []
    for layer in range(trace.layers - 1):
        source, target = experts[train, layer], experts[train, layer + 1]
        pairs = (source[:, :, None] * num_experts + target[:, None, :]).ravel()
        table = np.bincount(pairs, minlength=num_experts * num_experts).reshape(num_experts, num_experts)
        test_source, test_target = experts[test, layer], experts[test, layer + 1]
        for start in range(0, test_source.shape[0], CHUNK_ROWS):
            score = table[test_source[start : start + CHUNK_ROWS]].sum(axis=1)
            guess = np.argpartition(-score, top_k - 1, axis=1)[:, :top_k]
            scores.append(overlap(guess, test_target[start : start + CHUNK_ROWS]))
    return float(np.concatenate(scores).mean())


def guess_from_hidden(trace: Trace) -> float | None:
    if trace.guess is None:
        return None
    guess = trace.guess[trace.generated][:, 1:].reshape(-1, trace.top_k)
    actual = trace.experts[trace.generated][:, 1:].reshape(-1, trace.top_k)
    valid = (guess != NO_GUESS).all(axis=1)
    return float(overlap(guess[valid], actual[valid]).mean()) if valid.any() else None


def prompt_touch(trace: Trace) -> tuple[float, float]:
    """Mean share of experts a prompt touches per layer, and mean prompt length in tokens."""
    shares, lengths = [], []
    for doc in np.unique(trace.doc):
        prompt = trace.experts[(trace.doc == doc) & ~trace.generated].astype(np.int64)
        touched = np.zeros((trace.layers, trace.num_experts), dtype=bool)
        touched[np.arange(trace.layers)[None, :, None], prompt] = True
        shares.append(touched.mean())
        lengths.append(prompt.shape[0])
    return float(np.mean(shares)), float(np.mean(lengths))


def analyze(trace: Trace) -> dict[str, Any]:
    distances, ages = lru_pass(trace)
    lru = {share: float(np.mean(distances < cache_size(share, trace.num_experts))) for share in CACHED_SHARES}
    touch, prompt_len = prompt_touch(trace)
    return {
        "model": trace.model,
        "num_experts": trace.num_experts,
        "top_k": trace.top_k,
        "moe_layers": trace.layers,
        "documents": int(np.unique(trace.doc).size),
        "generated_tokens": int(trace.generated.sum()),
        "mean_prompt_tokens": prompt_len,
        "prompt_touch": touch,
        "lru_hit": {str(share): hit for share, hit in lru.items()},
        "static_hit": {str(share): static_hits(trace, share) for share in CACHED_SHARES},
        "locality": {str(share): (lru[share] - share) / (1 - share) for share in (0.25, 0.5)},
        "reuse": {str(window): float(np.mean(ages <= window)) for window in REUSE_WINDOWS},
        "guess_from_picks": guess_from_picks(trace),
        "guess_from_hidden": guess_from_hidden(trace),
    }


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def report(result: dict[str, Any]) -> str:
    lines = [
        f"## {result['model']}",
        "",
        f"{result['documents']} documents, {result['generated_tokens']} generated tokens, "
        f"{result['moe_layers']} MoE layers x {result['num_experts']} experts, top-{result['top_k']}.",
        "",
        "| Experts in DRAM | LRU hit | Static hit |",
        "|---|---|---|",
    ]
    for share in CACHED_SHARES:
        lines.append(f"| {percent(share)} | {percent(result['lru_hit'][str(share)])} | {percent(result['static_hit'][str(share)])} |")
    reuse = ", ".join(f"{window} tok {percent(result['reuse'][str(window)])}" for window in REUSE_WINDOWS)
    locality = ", ".join(f"at {percent(float(share))} cached {percent(value)}" for share, value in result["locality"].items())
    lines += [
        "",
        f"- Reuse within: {reuse}",
        f"- Locality for the calculator: {locality}",
        f"- Next-layer guess from picks: {percent(result['guess_from_picks'])}; from hidden state: {percent(result['guess_from_hidden'])}",
        f"- A prompt of ~{result['mean_prompt_tokens']:.0f} tokens touches {percent(result['prompt_touch'])} of experts",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--json", type=Path, help="also write all results to this file")
    args = parser.parse_args()
    results = [analyze(Trace.load(path)) for path in args.traces]
    print("\n".join(report(result) for result in results))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
