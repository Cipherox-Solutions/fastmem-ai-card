"""Routing trace: which experts each token picked in each MoE layer.

One `.npz` file per model run. Rows are token positions of all documents, in order.
Row i of a document is position i of prompt + output; the last sampled token has no row.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NO_GUESS = -1


@dataclass(frozen=True)
class Trace:
    model: str
    num_experts: int
    top_k: int
    experts: np.ndarray  # (tokens, moe_layers, top_k) int16
    doc: np.ndarray  # (tokens,) int32, document index
    generated: np.ndarray  # (tokens,) bool, True for rows of generated tokens
    guess: np.ndarray | None = None  # like `experts`; layer l guessed from layer l-1's input, NO_GUESS if none
    meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.experts.ndim != 3 or self.experts.shape[2] != self.top_k:
            raise ValueError(f"experts must be (tokens, layers, {self.top_k}), got {self.experts.shape}")
        tokens = self.experts.shape[0]
        if self.doc.shape != (tokens,) or self.generated.shape != (tokens,):
            raise ValueError("doc and generated must have one entry per token row")
        if tokens and (self.experts.min() < 0 or self.experts.max() >= self.num_experts):
            raise ValueError(f"expert IDs must be in [0, {self.num_experts})")
        if tokens and np.any(np.diff(self.doc) < 0):
            raise ValueError("rows must be grouped by document in order")
        if self.guess is not None and self.guess.shape != self.experts.shape:
            raise ValueError("guess must have the same shape as experts")

    @property
    def layers(self) -> int:
        return int(self.experts.shape[1])

    def save(self, path: Path) -> None:
        arrays: dict[str, np.ndarray] = {
            "experts": self.experts.astype(np.int16),
            "doc": self.doc.astype(np.int32),
            "generated": self.generated.astype(bool),
            "header": np.array(
                json.dumps(
                    {"model": self.model, "num_experts": self.num_experts, "top_k": self.top_k, "meta": self.meta or {}}
                )
            ),
        }
        if self.guess is not None:
            arrays["guess"] = self.guess.astype(np.int16)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @staticmethod
    def load(path: Path) -> Trace:
        with np.load(path, allow_pickle=False) as data:
            header = json.loads(str(data["header"]))
            return Trace(
                model=header["model"],
                num_experts=int(header["num_experts"]),
                top_k=int(header["top_k"]),
                experts=data["experts"],
                doc=data["doc"],
                generated=data["generated"],
                guess=data["guess"] if "guess" in data.files else None,
                meta=header["meta"],
            )


def doc_rows(doc_index: int, prompt_len: int, output_len: int) -> tuple[np.ndarray, np.ndarray]:
    """`doc` and `generated` columns for one document: prompt rows, then output rows (minus the last token)."""
    rows = prompt_len + output_len - 1
    if prompt_len < 1 or output_len < 1:
        raise ValueError(f"document {doc_index}: needs at least one prompt and one output token")
    generated = np.zeros(rows, dtype=bool)
    generated[prompt_len:] = True
    return np.full(rows, doc_index, dtype=np.int32), generated


def moe_shape(config: Any) -> tuple[int, int]:
    """(num_experts, top_k) from a Hugging Face model config of any common MoE family."""
    config = getattr(config, "text_config", None) or config
    for key in ("n_routed_experts", "num_experts", "num_local_experts"):
        experts = getattr(config, key, None)
        if experts:
            top_k = getattr(config, "num_experts_per_tok", None)
            if not top_k:
                raise ValueError("config has experts but no num_experts_per_tok")
            return int(experts), int(top_k)
    raise ValueError("not an MoE config: no n_routed_experts / num_experts / num_local_experts")


def load_prompts(path: Path) -> list[dict[str, Any]]:
    """JSONL, one document per line: {"messages": [...]} (chat) or {"prompt": "..."} (raw text)."""
    prompts = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if "messages" not in item and "prompt" not in item:
            raise ValueError(f"{path}:{number}: needs 'messages' or 'prompt'")
        prompts.append(item)
    if not prompts:
        raise ValueError(f"{path}: no prompts")
    return prompts
