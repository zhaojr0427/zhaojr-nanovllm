"""Small CPU regressions. No checkpoint download or GPU required."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v1/src"))
from engine import Engine
from kv.context import get_forward_context
from model import Qwen3ForCausalLM
from sampler import Sampler


def tiny_engine(backend="hash", pages=4):
    cfg = Qwen3Config(vocab_size=48, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=1, head_dim=8, max_position_embeddings=64)
    torch.manual_seed(7)
    e = Engine.__new__(Engine)
    e.device = torch.device("cpu")
    e.dtype = torch.float32
    e.context_len = 32
    e.eos_token_id = -1
    e.model = Qwen3ForCausalLM(cfg).eval()
    e.sampler = Sampler()
    e.config = SimpleNamespace(num_kv_blocks=pages, block_size=4, prefix_backend=backend)
    e._init_kv()
    return e


@pytest.mark.parametrize("limit", [0, 1, 2, 6])
def test_token_budget(limit):
    e = tiny_engine()
    result = list(e.generate_ids([1, 2, 3], limit))
    assert len(result) == limit
    assert not e.kv.pool.used_ids
    assert get_forward_context() is None


def test_sampling_arguments_survive_decode():
    e = tiny_engine()
    e.sampler = Mock(return_value=torch.tensor([8]))
    list(e.generate_ids([1], 3, temperature=0.7, top_p=0.85, top_k=4))
    assert e.sampler.call_count == 3
    for call in e.sampler.call_args_list:
        _, temp, p, k = call.args
        assert (temp.item(), p.item(), k.item()) == pytest.approx((0.7, 0.85, 4))
    list(e.generate_ids([1], 1, temperature=0, top_p=0.95, top_k=4))
    assert e.sampler.call_args.args[1:] == (None, None, None)


def test_unsaved_last_token_is_not_published():
    e = tiny_engine()
    prompt = [1, 2, 3]
    token, = e.generate_ids(prompt, 1)
    list(e.generate_ids(prompt + [token], 1))
    assert e.last_num_cached_tokens == 0


@pytest.mark.parametrize("backend", ["hash", "radix"])
def test_partial_prefix_matches_cold_decode(backend):
    e = tiny_engine(backend)
    ids = [1, 2, 3, 4, 5, 6]
    cold = list(e.generate_ids(ids, 3))
    assert list(e.generate_ids(ids, 3)) == cold
    assert e.last_num_cached_tokens == 4


def test_evict_unrelated_cached_page():
    e = tiny_engine(pages=1)
    for ids in ([1, 2, 3, 4], [4, 3, 2, 1], [1, 2, 3, 4]):
        list(e.generate_ids(ids, 1))
        assert e.last_num_cached_tokens == 0
        assert len(e.kv.pool.cached_ids) == 1
        assert not e.kv.pool.used_ids


def test_live_prefix_is_not_counted_twice():
    e = tiny_engine(pages=1)
    list(e.generate_ids([1, 2, 3, 4], 1))
    with pytest.raises(RuntimeError, match="not enough"):
        list(e.generate_ids([1, 2, 3, 4, 5], 1))
    assert not e.kv.pool.used_ids
    assert len(e.kv.pool.cached_ids) == 1
