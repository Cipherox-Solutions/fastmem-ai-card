"""Compute-time estimates for prompt processing (prefill) and long-context decode.

Usage: python tools/perf/compute_time.py
Every number is an estimate and a lower bound: it assumes the MAC array runs at
100% utilisation, so real times are longer. Model shape is Kimi K2 (config.json on Hugging Face).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class MlaModel:
    name: str
    layers: int
    heads: int
    kv_lora_rank: int
    rope_dim: int
    nope_dim: int
    v_dim: int
    active_params: float  # parameters read per token (MoE active set)
    weight_bytes_per_token: float  # 4-bit weights read per generated token

    def linear_macs_per_token(self) -> float:
        return self.active_params

    def attn_macs_absorbed(self) -> float:
        """Per (query, past token) pair, latent form; used in decode so the cache stays small."""
        return self.layers * self.heads * (2 * self.kv_lora_rank + self.rope_dim)

    def attn_macs_expanded(self) -> float:
        """Per pair, full-head form; used in prefill, where the expansion cost is shared by many queries."""
        return self.layers * self.heads * (self.nope_dim + self.rope_dim + self.v_dim)

    def kv_bytes_per_token(self) -> float:
        return self.layers * (self.kv_lora_rank + self.rope_dim) * 1  # FP8 cache (D-0013)


KIMI_K2 = MlaModel("Kimi K2", layers=61, heads=64, kv_lora_rank=512, rope_dim=64,
                   nope_dim=128, v_dim=128, active_params=32e9,
                   # routed experts 21.1B at 4.5 bits (INT4 + group-32 scales) + 10.4B other weights at 8 bits (D-0013)
                   weight_bytes_per_token=21.1e9 * 4.5 / 8 + 10.4e9)

CARD_BANDWIDTH = 550e9  # bytes/s, baseline 16 pods
TARGET_TOKENS_PER_S = 20
MODEL_BYTES = 594e9  # Kimi K2 Thinking checkpoint, 4-bit experts
PCIE_BYTES_PER_S = 50e9  # PCIe 5 x16 in practice (estimate)
GPU_MACS_PER_S = 100e12  # consumer GPU, dense 16-bit (unverified)
GPU_CHUNK_TOKENS = 32_000  # prompt tokens per weight pass, limited by GPU memory for activations


def prefill_seconds(model: MlaModel, prompt_tokens: int, card_macs_per_s: float) -> float:
    pairs = prompt_tokens * (prompt_tokens + 1) / 2  # causal: token i attends to i tokens
    macs = prompt_tokens * model.linear_macs_per_token() + pairs * model.attn_macs_expanded()
    return macs / card_macs_per_s


def append_seconds(model: MlaModel, new_tokens: int, history: int, card_macs_per_s: float) -> float:
    """Prefill of a new turn when the history's KV cache is kept (prefix cache)."""
    total = prefill_seconds(model, history + new_tokens, card_macs_per_s)
    return total - prefill_seconds(model, history, card_macs_per_s)


def host_gpu_prefill_seconds(model: MlaModel, prompt_tokens: int) -> float:
    """The GPU holds no weights: every chunk streams the whole model from the card over PCIe."""
    passes = -(-prompt_tokens // GPU_CHUNK_TOKENS)
    stream = passes * MODEL_BYTES / PCIE_BYTES_PER_S
    kv_back = prompt_tokens * model.kv_bytes_per_token() / PCIE_BYTES_PER_S
    return max(prefill_seconds(model, prompt_tokens, GPU_MACS_PER_S), stream) + kv_back


def decode_tokens_per_s(model: MlaModel, context: int, card_macs_per_s: float) -> float:
    """Memory and compute overlap, so the slower of the two sets the pace."""
    bytes_read = model.weight_bytes_per_token + context * model.kv_bytes_per_token()
    macs = model.linear_macs_per_token() + context * model.attn_macs_absorbed()
    return 1 / max(bytes_read / CARD_BANDWIDTH, macs / card_macs_per_s)


def card_macs_for_decode(model: MlaModel, context: int) -> float:
    return TARGET_TOKENS_PER_S * (model.linear_macs_per_token() + context * model.attn_macs_absorbed())


def main() -> None:
    m = KIMI_K2
    print(f"{m.name}: KV {m.kv_bytes_per_token() / 1e3:.0f} KB/token, "
          f"attention {m.attn_macs_absorbed() / 1e6:.2f} M MAC/pair decode, "
          f"{m.attn_macs_expanded() / 1e6:.2f} M MAC/pair prefill")
    arrays = {"32x32 x4 chips (baseline)": 4 * 1024 * 1e9,
              "64x64 x4 chips": 4 * 4096 * 1e9,
              "128x128 x4 chips": 4 * 16384 * 1e9}
    contexts = [1_000, 10_000, 32_000, 128_000]
    print("\nPrefill time (s), whole prompt, no prefix cache")
    print("array".ljust(36) + "".join(f"{c:>10,}" for c in contexts))
    for label, rate in arrays.items():
        print(label.ljust(36) + "".join(f"{prefill_seconds(m, c, rate):>10.0f}" for c in contexts))
    print("host GPU, weights streamed".ljust(36)
          + "".join(f"{host_gpu_prefill_seconds(m, c):>10.0f}" for c in contexts))
    print("\nNew 2,000-token turn with prefix cache (s), by history length")
    print("array".ljust(36) + "".join(f"{c:>10,}" for c in contexts))
    for label, rate in arrays.items():
        print(label.ljust(36) + "".join(f"{append_seconds(m, 2_000, c, rate):>10.1f}" for c in contexts))
    print("\nDecode tok/s at context length (card bandwidth 550 GB/s)")
    print("array".ljust(36) + "".join(f"{c:>10,}" for c in contexts))
    for label, rate in arrays.items():
        print(label.ljust(36) + "".join(f"{decode_tokens_per_s(m, c, rate):>10.1f}" for c in contexts))
    print("\nCard MAC rate for 20 tok/s decode (TMAC/s)")
    print("".ljust(36) + "".join(f"{card_macs_for_decode(m, c) / 1e12:>10.1f}" for c in contexts))


if __name__ == "__main__":
    main()
