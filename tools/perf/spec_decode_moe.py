"""Speculative decoding on a Kimi K2-class MoE at batch size 1, bandwidth-bound.

Verifying k draft tokens reads the union of experts that the k+1 tokens route to.
Net speedup = expected tokens per pass / (bytes per pass / bytes of one plain token).
Stdlib only. Run: python tools/perf/spec_decode_moe.py
"""

from dataclasses import dataclass

# Kimi K2 shape, from its config.json (Hugging Face).
LAYERS_MOE = 60  # 61 layers, the first is dense
N_EXPERTS = 384
TOP_K = 8
HIDDEN = 7168
MOE_FFN = 2048
EXPERT_PARAMS = 3 * HIDDEN * MOE_FFN  # gate, up, down projections: 44.04 M

# Always-read weights per token (attention, shared expert, dense layer, lm_head), estimate from the config shape.
FIXED_PARAMS = 10.4e9
BYTES_PER_PARAM = 0.5  # 4-bit, the project's assumption

# Locality fit: Kimi-K2.5 measured 23.3 unique experts for 4 tokens (arXiv 2610.38981, Table 3),
# where independent routing gives 30.2. Solving for the equivalent number of independent tokens
# gives 2.97, so every token after the first counts as LOCALITY_F of an independent token.
# Extrapolation to other pass sizes is an estimate, not a measurement.
LOCALITY_F = 0.658


@dataclass(frozen=True)
class Costs:
    routed_gb_per_token: float  # routed experts read by one plain token
    fixed_gb: float  # always-read weights, read once per pass


FIXED_BYTES_PER_PARAM = BYTES_PER_PARAM  # set to 2.0 to model attention, shared experts and lm_head kept in 16-bit


def costs() -> Costs:
    routed = LAYERS_MOE * TOP_K * EXPERT_PARAMS * BYTES_PER_PARAM / 1e9
    return Costs(routed, FIXED_PARAMS * FIXED_BYTES_PER_PARAM / 1e9)


def unique_experts(tokens: float, n: int = N_EXPERTS, m: int = TOP_K) -> float:
    """Expected distinct experts per layer when `tokens` tokens each pick m of n independently."""
    return n * (1.0 - (1.0 - m / n) ** tokens)


def unique_experts_local(tokens: int) -> float:
    return unique_experts(1.0 + (tokens - 1) * LOCALITY_F)


def tokens_per_pass(k: int, alpha: float) -> float:
    """k drafts, each accepted with probability alpha given the previous one, plus one bonus token."""
    return (1.0 - alpha ** (k + 1)) / (1.0 - alpha)


def pass_gb(k: int, local: bool, draft_gb: float) -> float:
    c = costs()
    uniq = unique_experts_local(k + 1) if local else unique_experts(k + 1)
    routed = c.routed_gb_per_token * uniq / TOP_K
    return c.fixed_gb + routed + k * draft_gb


def speedup(k: int, alpha: float, local: bool, draft_gb: float) -> float:
    base = pass_gb(0, local, 0.0)
    return tokens_per_pass(k, alpha) / (pass_gb(k, local, draft_gb) / base)


def main() -> None:
    global FIXED_BYTES_PER_PARAM
    print("## Case A: everything 4-bit (project assumption)")
    print()
    report()
    FIXED_BYTES_PER_PARAM = 2.0
    print()
    print("## Case B: always-read weights (attention, shared experts, dense layer, lm_head) in 16-bit")
    print()
    report()


def report() -> None:
    c = costs()
    base = c.fixed_gb + c.routed_gb_per_token
    print(f"plain token: {base:.1f} GB (routed {c.routed_gb_per_token:.1f} + fixed {c.fixed_gb:.1f})")
    print()
    print("| k | tokens in pass | unique experts/layer, independent | unique, locality fit | bytes vs 1 token, independent | bytes vs 1 token, locality |")
    print("|---|---|---|---|---|---|")
    for k in range(1, 9):
        t = k + 1
        print(
            f"| {k} | {t} | {unique_experts(t):.1f} | {unique_experts_local(t):.1f} "
            f"| {pass_gb(k, False, 0) / base:.2f}x | {pass_gb(k, True, 0) / base:.2f}x |"
        )
    print()
    for draft_gb, label in ((0.3, "MTP head, 0.3 GB per draft token"), (1.0, "1-2B dense draft at 4-bit, 1.0 GB per draft token")):
        print(f"Net speedup, {label}")
        print()
        print("| k | a=0.6 indep | a=0.6 local | a=0.8 indep | a=0.8 local | a=0.9 indep | a=0.9 local |")
        print("|---|---|---|---|---|---|---|")
        for k in range(1, 9):
            cells = []
            for a in (0.6, 0.8, 0.9):
                for local in (False, True):
                    cells.append(f"{speedup(k, a, local, draft_gb):.2f}x")
            print(f"| {k} | " + " | ".join(cells) + " |")
        print()
    print("Tokens per pass (a = acceptance of each draft token given the previous)")
    print()
    print("| k | a=0.6 | a=0.8 | a=0.9 |")
    print("|---|---|---|---|")
    for k in range(1, 9):
        print(f"| {k} | " + " | ".join(f"{tokens_per_pass(k, a):.2f}" for a in (0.6, 0.8, 0.9)) + " |")


if __name__ == "__main__":
    main()
