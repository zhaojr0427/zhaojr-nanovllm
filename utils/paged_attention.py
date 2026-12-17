"""SM120 path for environments whose external FlashAttention wheel lacks sm_120."""

import torch
import triton
import triton.language as tl
from torch.nn.attention.varlen import varlen_attn


def prefill(q, k, v, cu_q, cu_k, max_q, max_k, tables):
    if tables is not None:
        # Only cached / chunked prefill needs a gather. Pack the live part of each row.
        lengths = (cu_k[1:] - cu_k[:-1]).tolist()
        def pack(pool):
            page = pool.shape[1]
            rows = []
            for table, n in zip(tables, lengths):
                ids = table[: (n + page - 1) // page]
                rows.append(pool.index_select(0, ids).flatten(0, 1)[:n])
            return torch.cat(rows)

        k, v = pack(k), pack(v)
    return varlen_attn(q, k, v, cu_q, cu_k, max_q, max_k, window_size=(-1, 0))


@triton.jit
def _decode(Q, K, V, OUT, TABLE, LENGTH, WIDTH: tl.constexpr, PAGE: tl.constexpr,
            HEADS: tl.constexpr, KV_HEADS: tl.constexpr, D: tl.constexpr,
            TILE: tl.constexpr):
    # One program per query head. Keep a running softmax across 32-token tiles.
    row, head = tl.program_id(0), tl.program_id(1)
    n = tl.load(LENGTH + row)
    d = tl.arange(0, D)
    offset = (row * HEADS + head) * D + d
    q = tl.load(Q + offset).to(tl.float32)
    kv_head = head // (HEADS // KV_HEADS)
    peak = -float("inf")
    total = 0.0
    acc = tl.full([D], 0, tl.float32)
    for start in range(0, n, TILE):
        page = tl.load(TABLE + row * WIDTH + start // PAGE)
        pos = start + tl.arange(0, TILE)
        valid = pos < n
        slots = page * PAGE + pos % PAGE
        ptr = (slots[:, None] * KV_HEADS + kv_head) * D + d[None, :]
        k = tl.load(K + ptr, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(V + ptr, mask=valid[:, None], other=0.0).to(tl.float32)
        score = tl.sum(k * q[None, :], axis=1) * (D ** -0.5)
        score = tl.where(valid, score, -float("inf"))
        new_peak = tl.maximum(peak, tl.max(score, axis=0))
        rescale = tl.exp(peak - new_peak)
        prob = tl.exp(score - new_peak)
        acc = acc * rescale + tl.sum(prob[:, None] * v, axis=0)
        total = total * rescale + tl.sum(prob, axis=0)
        peak = new_peak
    tl.store(OUT + offset, acc / tl.maximum(total, 1.0))


def decode(q, k, v, tables, lengths):
    batch, heads, dim = q.shape
    assert k.shape[1] % 32 == 0 and triton.next_power_of_2(dim) == dim
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
    assert tables.is_contiguous() and lengths.is_contiguous()
    out = torch.empty_like(q)
    _decode[(batch, heads)](q, k, v, out, tables, lengths, tables.shape[1],
                            k.shape[1], heads, k.shape[2], dim, 32)
    return out
