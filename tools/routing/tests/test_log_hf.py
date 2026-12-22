"""Smoke test on tiny randomly initialised MoE models (no download)."""

import numpy as np
import pytest
import torch
import transformers

from analyze import analyze
from log_hf import record

TINY = dict(vocab_size=128, hidden_size=32, intermediate_size=32, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=256, num_experts_per_tok=2)

CONFIGS = {
    "Mixtral": lambda: transformers.MixtralConfig(**TINY, num_local_experts=8),
    "Qwen3Moe": lambda: transformers.Qwen3MoeConfig(**TINY, num_experts=8, moe_intermediate_size=16, head_dim=8),
    "Olmoe": lambda: transformers.OlmoeConfig(**TINY, num_experts=8),
    # Kimi K2 uses this architecture: grouped, bias-corrected routing; layer 0 is dense.
    "DeepseekV3": lambda: transformers.DeepseekV3Config(
        **{**TINY, "num_hidden_layers": 4}, n_routed_experts=8, first_k_dense_replace=1, moe_intermediate_size=16,
        n_group=2, topk_group=1, kv_lora_rank=8, q_lora_rank=8, qk_rope_head_dim=4, qk_nope_head_dim=4, v_head_dim=8,
    ),
}


@pytest.mark.parametrize("family", CONFIGS)
def test_records_every_token_and_layer(family: str) -> None:
    torch.manual_seed(0)
    config = CONFIGS[family]()
    config.eos_token_id = None
    model = transformers.AutoModelForCausalLM.from_config(config).eval()
    prompts = [torch.randint(0, 128, (1, 12)), torch.randint(0, 128, (1, 7))]
    trace = record(model, prompts, max_new_tokens=5, model_name=family)
    assert trace.experts.shape[1:] == (3, 2)
    assert [int(np.sum((trace.doc == d) & ~trace.generated)) for d in (0, 1)] == [12, 7]
    assert trace.generated.sum() == 2 * 4
    assert np.all(trace.guess[:, 0] == -1) and np.all(trace.guess[:, 1:] >= 0)
    # Rows hold distinct experts per token, as a real router picks them.
    assert all(len(set(row)) == 2 for row in trace.experts.reshape(-1, 2).tolist())
    result = analyze(trace)
    assert 0 <= result["lru_hit"]["0.5"] <= 1 and result["guess_from_hidden"] is not None
