"""Flash tier on the card: speed vs expert hit rate and number of flash controllers.

Used by D-0016. All inputs are estimates; see .docs/research/expert-offload.md for the model.
Hit rate h = share of a token's routed-expert bytes already in DRAM when the layer needs them.
"""

LAYERS = 61
BYTES_PER_TOKEN = 22e9  # D-0013: experts INT4 (~4.5 bits incl. scales), the rest 8-bit
EXPERT_BYTES_PER_TOKEN = 21.1e9 * 4.5 / 8  # routed experts only, ~11.9 GB
DRAM_BW = 550e9  # baseline card, 16 pods
FLASH_BW_PER_CONTROLLER = 14e9  # one PCIe 5 SSD-class controller (unverified for on-card parts)
FLASH_WAVE_LATENCY = 100e-6  # one parallel read wave per layer when waiting for the router


def tokens_per_second(hit: float, controllers: int, prefetch: bool) -> float:
    dram_time = BYTES_PER_TOKEN / DRAM_BW
    miss_bytes = (1 - hit) * EXPERT_BYTES_PER_TOKEN
    flash_time = miss_bytes / (controllers * FLASH_BW_PER_CONTROLLER)
    if prefetch:
        # Perfect next-layer prediction: flash reads overlap DRAM reads.
        return 1 / max(dram_time, flash_time)
    latency = LAYERS * FLASH_WAVE_LATENCY if hit < 1 else 0
    return 1 / (dram_time + flash_time + latency)


def cutoff(target: float, controllers: int, prefetch: bool) -> float | None:
    """Lowest hit rate (0.1% steps) that reaches the target speed, or None."""
    for step in range(0, 1001):
        hit = step / 1000
        if tokens_per_second(hit, controllers, prefetch) >= target:
            return hit
    return None


def main() -> None:
    counts = [1, 2, 4, 8]
    hits = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    for prefetch in (False, True):
        mode = "perfect prefetch" if prefetch else "wait for router, then load"
        print(f"\n## {mode}: tok/s by hit rate (rows) and flash controllers (columns)")
        print("| hit | " + " | ".join(f"{n}x ({n * 14} GB/s)" for n in counts) + " |")
        print("|---|" + "---|" * len(counts))
        for h in hits:
            row = " | ".join(f"{tokens_per_second(h, n, prefetch):.1f}" for n in counts)
            print(f"| {h:.0%} | {row} |")
        for target in (10, 20):
            cuts = []
            for n in counts:
                c = cutoff(target, n, prefetch)
                cuts.append("never" if c is None else f"{c:.0%}")
            print(f"Cutoff for {target} tok/s: " + ", ".join(f"{n}x: {c}" for n, c in zip(counts, cuts)))


if __name__ == "__main__":
    main()
