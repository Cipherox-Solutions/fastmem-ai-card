"""Check two loggers agree: share of prompt-token picks that match between two traces of the same prompts.

    python compare_traces.py traces/hf.npz traces/vllm.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from routing_trace import Trace


def prompt_agreement(first: Trace, second: Trace) -> float:
    if (first.num_experts, first.top_k, first.layers) != (second.num_experts, second.top_k, second.layers):
        raise ValueError("traces differ in experts, top-k or MoE layers")
    shares = []
    for doc in np.unique(first.doc):
        a = first.experts[(first.doc == doc) & ~first.generated]
        b = second.experts[(second.doc == doc) & ~second.generated]
        if a.shape != b.shape:
            raise ValueError(f"document {doc}: prompt rows differ ({a.shape[0]} vs {b.shape[0]}); same tokenizer and template?")
        shares.append((np.sort(a, axis=2) == np.sort(b, axis=2)).mean())
    return float(np.mean(shares))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    agreement = prompt_agreement(Trace.load(args.first), Trace.load(args.second))
    print(f"prompt-token picks agree: {100 * agreement:.1f}%")
    if agreement < 0.95:
        raise SystemExit("below 95%: the loggers disagree; do not trust either trace yet")


if __name__ == "__main__":
    main()
