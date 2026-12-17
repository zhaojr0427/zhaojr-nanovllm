from __future__ import annotations

from typing import Literal

import torch
from torch import nn

from ..pagedattention import PagedStore
from .gather import _gather_kv, _write_kv
from .pool import BlockPool
from .prefix import HashPrefixIndex, NoopPrefixIndex, RadixPrefixIndex
from .sequence import Sequence

_PrefixBackend = Literal["none", "hash", "radix"]


def _make_index(backend: _PrefixBackend):
    if backend == "hash":
        return HashPrefixIndex()
    if backend == "radix":
        return RadixPrefixIndex()
    return NoopPrefixIndex()


class KVManager:
    def __init__(
        self,
        model: nn.Module,
        *,
        num_blocks: int,
        block_size: int,
        prefix_backend: _PrefixBackend,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.block_size = block_size
        self.prefix_backend = prefix_backend
        self.pool = BlockPool.allocate(
            model,
            num_blocks=num_blocks,
            block_size=block_size,
            device=device,
            dtype=dtype,
        )
        self.store = PagedStore(self.pool)
        self.index = _make_index(prefix_backend)
        self.pool.on_evict = lambda bid: self.index.invalidate(bid, self.pool)
        self.last_num_cached_tokens = 0

    def _fit_prefix(self, seq: Sequence) -> int:
        """Largest prefix block count that still leaves enough free pages."""
        need = seq.num_blocks
        if need == 0:
            return 0
        hit = self.index.match(seq, self.pool)
        max_cached = min(len(hit), need)
        # 即将复用的页不能算进当前请求的可回收容量。
        evictable = self.pool.cached_ids.difference(hit)
        available = len(self.pool.free_ids) + len(evictable)
        return max_cached if need - max_cached <= available else -1

    def can_allocate(self, seq: Sequence) -> bool:
        return self._fit_prefix(seq) >= 0

    def allocate(self, seq: Sequence) -> None:
        """Match prefix, bind cached blocks, allocate the rest fresh."""
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        need = seq.num_blocks
        if need == 0:
            self.last_num_cached_tokens = 0
            return

        max_cached = self._fit_prefix(seq)
        if max_cached < 0:
            raise RuntimeError("not enough KV blocks for sequence")
        hit = self.index.match(seq, self.pool)

        for bid in hit[:max_cached]:
            if bid in self.pool.used_ids:
                self.pool.blocks[bid].ref_count += 1
            elif bid in self.pool.cached_ids:
                self.pool.reclaim_cached(bid)
            else:
                raise RuntimeError(f"prefix hit on non-resident block {bid}")
            seq.block_table.append(bid)

        for _ in range(max_cached, need):
            seq.block_table.append(self.pool.allocate_fresh())

        seq.num_cached_tokens = max_cached * self.block_size
        self.last_num_cached_tokens = seq.num_cached_tokens

        if isinstance(self.index, RadixPrefixIndex) and max_cached > 0:
            key = self.index._block_hashes(seq, max_cached)  # noqa: SLF001
            _ids, node = self.index.tree.match_prefix(key)
            self.index.tree.inc_ref(node)
            self.index._seq_node[seq.seq_id] = node  # noqa: SLF001

    def can_append(self, seq: Sequence) -> bool:
        # After a token already appended at a block boundary, need one free page.
        need_new = len(seq) % self.block_size == 1
        return (not need_new) or bool(self.pool.free_ids or self.pool.cached_ids)

    def may_append(self, seq: Sequence) -> None:
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self.pool.allocate_fresh())

    def ensure_blocks(self, seq: Sequence) -> None:
        while len(seq.block_table) < seq.num_blocks:
            seq.block_table.append(self.pool.allocate_fresh())

    def sync_prefix(self, seq: Sequence) -> None:
        """Publish currently completed full blocks (for cross-request hits)."""
        # 分块 prefill 时，已分配的页可能尚未写完。只发布已经算过 KV 的整页。
        n_full = min(seq.num_tokens, seq.num_cached_tokens) // self.block_size
        if n_full > 0 and self.prefix_backend != "none":
            self.index.publish(seq, n_full, self.pool)

    def write(
        self,
        layer_id: int,
        seq: Sequence,
        start: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        _write_kv(self.pool, seq, layer_id, start, k, v)

    def gather(
        self, layer_id: int, seq: Sequence, length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _gather_kv(self.pool, seq, layer_id, length)

    def deallocate(self, seq: Sequence, *, publish: bool) -> None:
        """Release pages. ``publish=True`` keeps full blocks in prefix cache."""
        # 生成结束时最后一个 token 可能还没做前向，不能仅凭序列长度发布缓存。
        n_full = min(seq.num_tokens, seq.num_cached_tokens) // self.block_size if publish else 0
        if publish and n_full > 0:
            self.index.publish(seq, n_full, self.pool)

        if isinstance(self.index, RadixPrefixIndex):
            self.index.release_seq(seq.seq_id)

        published = set(seq.block_table[:n_full]) if n_full > 0 else set()
        for bid in list(seq.block_table):
            keep = bid in published and self.prefix_backend != "none"
            if not keep and self.prefix_backend == "hash":
                self.index.invalidate(bid, self.pool)
            self.pool.release_to_cached_or_free(bid, keep_cached=keep)

        seq.block_table.clear()
        seq.num_cached_tokens = 0

    def finish(self, seq: Sequence) -> None:
        self.deallocate(seq, publish=True)
