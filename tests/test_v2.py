from types import SimpleNamespace

import torch

from v2.src.kv.manager import KVManager
from v2.src.kv.sequence import Sequence


def test_chunked_prefill_only_publishes_written_blocks():
    attn = SimpleNamespace(num_kv_heads=1, head_dim=8)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]))
    kv = KVManager(model, num_blocks=2, block_size=4, prefix_backend="hash",
                   device=torch.device("cpu"), dtype=torch.float32)
    seq = Sequence.from_prompt(list(range(8)), block_size=4)
    kv.allocate(seq)
    seq.num_cached_tokens = 4
    kv.sync_prefix(seq)
    assert kv.index.match(seq, kv.pool) == seq.block_table[:1]
    kv.finish(seq)
    assert len(kv.pool.cached_ids) == 1
    other = Sequence.from_prompt(list(range(10, 18)), block_size=4)
    assert kv.can_allocate(other)
    kv.allocate(other)
    assert not other.num_cached_tokens
    assert len(kv.pool.used_ids) == 2
