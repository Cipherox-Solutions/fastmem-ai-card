import numpy as np
import pytest

from analyze import analyze, cache_size
from routing_trace import Trace

EXPERTS, TOP_K, LAYERS = 64, 4, 6


def make_trace(experts: np.ndarray, prompt_len: int = 8) -> Trace:
    tokens = experts.shape[0]
    generated = np.arange(tokens) >= prompt_len
    return Trace("synthetic", EXPERTS, TOP_K, experts.astype(np.int16), np.zeros(tokens, np.int32), generated)


def random_picks(rng: np.random.Generator, tokens: int) -> np.ndarray:
    return np.stack([[rng.choice(EXPERTS, TOP_K, replace=False) for _ in range(LAYERS)] for _ in range(tokens)])


def test_same_experts_every_token_always_hits() -> None:
    picks = np.tile(np.arange(TOP_K), (200, LAYERS, 1))
    result = analyze(make_trace(picks))
    assert result["lru_hit"]["0.1"] == 1.0
    assert result["reuse"]["1"] == 1.0
    assert result["guess_from_picks"] == 1.0


def test_random_routing_hits_match_cached_share() -> None:
    rng = np.random.default_rng(0)
    result = analyze(make_trace(random_picks(rng, 3000)))
    for share in (0.25, 0.5, 0.75):
        expected = cache_size(share, EXPERTS) / EXPERTS
        assert result["lru_hit"][str(share)] == pytest.approx(expected, abs=0.03)
        assert result["static_hit"][str(share)] == pytest.approx(expected, abs=0.03)
    assert result["reuse"]["1"] == pytest.approx(TOP_K / EXPERTS, abs=0.02)
    assert result["locality"]["0.5"] == pytest.approx(0.0, abs=0.06)


@pytest.mark.parametrize("num_experts, top_k, share", [(64, 4, 0.25), (64, 8, 0.1), (8, 2, 0.1), (384, 8, 0.5)])
def test_lru_matches_direct_simulation(num_experts: int, top_k: int, share: float) -> None:
    rng = np.random.default_rng(1)
    tokens, layers = 300, 3
    picks = np.stack([[rng.choice(num_experts, top_k, replace=False) for _ in range(layers)] for _ in range(tokens)])
    for row in range(1, tokens):  # sticky routing: each token keeps most of the previous token's experts
        keep = rng.random(layers) < 0.7
        picks[row, keep] = picks[row - 1, keep]
    generated = np.arange(tokens) >= 8
    trace = Trace("synthetic", num_experts, top_k, picks.astype(np.int16), np.zeros(tokens, np.int32), generated)
    size = cache_size(share, num_experts)
    hits = total = 0
    for layer in range(layers):
        cache: list[int] = []  # most recent last; a token's picks load in order
        for row in range(tokens):
            current = [int(e) for e in picks[row, layer]]
            if generated[row]:
                hits += sum(e in cache[-size:] for e in current)
                total += top_k
            for expert in current:
                if expert in cache:
                    cache.remove(expert)
            cache.extend(current)
    assert analyze(trace)["lru_hit"][str(share)] == pytest.approx(hits / total, abs=1e-12)


def test_trace_round_trip(tmp_path) -> None:
    rng = np.random.default_rng(2)
    trace = make_trace(random_picks(rng, 20))
    path = tmp_path / "t.npz"
    trace.save(path)
    loaded = Trace.load(path)
    assert loaded.model == "synthetic" and np.array_equal(loaded.experts, trace.experts)


def test_rejects_out_of_range_ids() -> None:
    picks = np.full((10, LAYERS, TOP_K), EXPERTS)
    with pytest.raises(ValueError, match="expert IDs"):
        make_trace(picks)


def test_compare_traces_agrees_with_itself_and_flags_differences() -> None:
    from compare_traces import prompt_agreement

    rng = np.random.default_rng(3)
    trace = make_trace(random_picks(rng, 30))
    assert prompt_agreement(trace, trace) == 1.0
    shuffled = make_trace(random_picks(rng, 30))
    assert prompt_agreement(trace, shuffled) < 0.5
