import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_paged_decode():
    from utils.paged_attention import decode
    torch.manual_seed(11)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 6, 256, 8, 128, **kw)
    q = torch.randn(4, 32, 128, **kw)
    tables = torch.tensor([[4, -1], [1, 5], [0, 3], [-1, -1]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([31, 257, 512, 0], device="cuda", dtype=torch.int32)
    out = decode(q, k, v, tables, lengths)
    for i, n in enumerate(lengths.tolist()[:3]):
        keys, values = [x[tables[i]].flatten(0, 1)[:n].transpose(0, 1) for x in (k, v)]
        ref = sdpa(q[i, :, None], keys, values, enable_gqa=True)
        torch.testing.assert_close(out[i], ref.squeeze(1), atol=0.008, rtol=0.01)
    assert out[-1].count_nonzero() == 0


@pytest.mark.parametrize("cached", [False, True])
def test_packed_prefill(cached):
    from utils.paged_attention import prefill
    torch.manual_seed(5)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(10, 32, 128, **kw)
    k, v = torch.randn(2, 3, 256, 8, 128, **kw)
    tables = torch.tensor([[2, 0], [1, -1]], device="cuda", dtype=torch.int32)
    cu_q = torch.tensor([0, 4, 10], device="cuda", dtype=torch.int32)
    lengths = [258, 6] if cached else [4, 6]
    cu_k = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)
    packed = [torch.cat([x[t].flatten(0, 1)[:n] for t, n in zip(tables, lengths)]) for x in (k, v)]
    pools = (k, v) if cached else packed
    out = prefill(q, *pools, cu_q, cu_k, 6, max(lengths), tables if cached else None)
    for i, n in enumerate(lengths):
        a, b = [0, 4, 10][i:i+2]
        start = 0 if i == 0 else lengths[0]
        mask = torch.ones(b-a, n, dtype=torch.bool, device="cuda").tril(n - (b-a))
        ref = sdpa(q[a:b].transpose(0, 1), *(x[start:start+n].transpose(0, 1) for x in packed),
                   attn_mask=mask, enable_gqa=True)
        torch.testing.assert_close(out[a:b], ref.transpose(0, 1), atol=0.008, rtol=0.01)
