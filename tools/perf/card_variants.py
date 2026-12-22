"""Card family: which model sizes each card variant holds fully in DRAM, and how fast.

Used by D-0017. All inputs are estimates; sources in .docs/research/card-variants.md.
Every variant keeps the whole model in DRAM (D-0001); no flash tier (D-0016).
"""

from dataclasses import dataclass

BUS_GBPS = 34  # one 32-bit LPDDR5X bus at 8533 MT/s
WEIGHT_BYTES_PER_PARAM = 0.57  # D-0013: experts ~4.5 bits incl. scales, the small rest 8-bit
READ_BYTES_PER_ACTIVE_PARAM = 22 / 32  # D-0013: Kimi K2 reads ~22 GB per token for 32B active
RUNTIME_SHARE = 0.03  # buffers, router tables, firmware
DRAM_USD_PER_GB = 19.5  # LPDDR5X contract, Q2 2026 (pricing-2026-12.md)
REST_USD_PER_POD = 6_500 / 16  # rest of the baseline card (~$6.5k at 16 pods), scaled per pod
POWER_FIXED_W = 17
POWER_PER_POD_W = (90 - 17) / 16  # baseline: ~90 W at 16 pods
LINK_OVERHEAD_PER_EXTRA_CARD = 0.03  # vector exchange between cards, twice per layer (pods-power-cost.md)


@dataclass(frozen=True)
class Card:
    name: str
    pods: int
    gb_per_pod: int  # two packages per bus

    @property
    def dram_gb(self) -> int:
        return self.pods * self.gb_per_pod

    @property
    def bandwidth_gbps(self) -> int:
        return self.pods * BUS_GBPS

    @property
    def cost_usd(self) -> float:
        return self.dram_gb * DRAM_USD_PER_GB + self.pods * REST_USD_PER_POD

    @property
    def power_w(self) -> float:
        return POWER_FIXED_W + self.pods * POWER_PER_POD_W


@dataclass(frozen=True)
class Model:
    name: str
    params_b: float
    active_b: float
    kv_gb: float  # FP8 KV cache at 128K context

    @property
    def needs_gb(self) -> float:
        return self.params_b * WEIGHT_BYTES_PER_PARAM * (1 + RUNTIME_SHARE) + self.kv_gb

    @property
    def read_gb_per_token(self) -> float:
        return self.active_b * READ_BYTES_PER_ACTIVE_PARAM


# S, M and L share one 16-pod board and differ only in DRAM package size; XL is a 24-pod board.
CARDS = [
    Card("S", 16, 16),
    Card("M", 16, 32),
    Card("L (baseline)", 16, 48),
    Card("XL", 24, 64),
]

# Active and KV numbers for released models are from their model cards (unverified here);
# 2T and 4T are hypothetical, with an active share like Kimi K2 (~3.2%).
MODELS = [
    Model("Qwen3-235B-A22B", 235, 22, 12.6),
    Model("GLM-4.5, 355B / 32B active", 355, 32, 24),
    Model("DeepSeek-V3 / R1, 671B / 37B active", 671, 37, 4.5),
    Model("Kimi K2, 1.04T / 32B active", 1040, 32, 4.5),
    Model("Ling-1T, 1T / ~50B active", 1000, 50, 10),
    Model("2T / ~64B active (hypothetical)", 2000, 64, 10),
    Model("4T / ~128B active (hypothetical)", 4000, 128, 20),
]


def speed(model: Model, card: Card, cards: int) -> float:
    """Experts are sliced across every pod of every card, so bandwidth adds across cards."""
    bandwidth = card.bandwidth_gbps * cards / (1 + LINK_OVERHEAD_PER_EXTRA_CARD * (cards - 1))
    return bandwidth / model.read_gb_per_token


def smallest_fit(model: Model) -> tuple[Card, int]:
    for cards in range(1, 9):
        for card in CARDS:
            if card.dram_gb * cards >= model.needs_gb:
                return card, cards
    raise ValueError(f"{model.name} needs more than 8 cards")


def main() -> None:
    print("| Card | Pods x GB | DRAM | Bandwidth | Power | Cost (1k units) |")
    print("|---|---|---|---|---|---|")
    for c in CARDS:
        print(f"| {c.name} | {c.pods} x {c.gb_per_pod} | {c.dram_gb} GB | {c.bandwidth_gbps} GB/s | ~{c.power_w:.0f} W | ~${c.cost_usd / 1000:.1f}k |")
    print("\n| Model | Needs | Smallest fit | Fill | tok/s |")
    print("|---|---|---|---|---|")
    for m in MODELS:
        card, n = smallest_fit(m)
        label = card.name if n == 1 else f"{n} x {card.name}"
        fill = m.needs_gb / (card.dram_gb * n)
        print(f"| {m.name} | {m.needs_gb:.0f} GB | {label} | {fill:.0%} | {speed(m, card, n):.1f} |")


if __name__ == "__main__":
    main()
