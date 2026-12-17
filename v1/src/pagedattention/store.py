""" 按页读写物理 KV 页池 """

from __future__ import annotations

import torch

class PagedStore:
    """ 分页 KV 存储：write（本步 K/V 写入 slot）+ gather（按页表读回历史）。

    物理布局 [num_layers, num_blocks, block_size, num_kv_heads, head_dim]。
    """

    def __init__(self,pool) -> None:
        """ 绑定一块物理页池。 """
        self.pool = pool

    @property
    def block_size(self) -> int:
        return self.pool.block_size

    @property
    def device(self) -> torch.device:
        return self.pool.k.device

    def write(
        self,
        layer_id: int,
        slot_mapping: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """ 把当前步算出的 K/V（[B, S, Hkv, D]，B 固定为 1）按 slot_mapping 写入页池 """
        # v1 只接收单请求。支持批量时需要给每条序列分别计算 slot。
        k = k[0]
        v = v[0]
        n = k.shape[0]
        if slot_mapping.numel() != n:
            raise ValueError("slot number mismatch between token number")

        # 展平后的行号就是物理 slot，K 和 V 必须共用同一份映射。
        flat_dim = self.pool.num_kv_heads * self.pool.head_dim
        flat_k = self.pool.k[layer_id].reshape(-1, flat_dim)
        flat_v = self.pool.v[layer_id].reshape(-1, flat_dim)

        with torch.no_grad():
            flat_k.index_copy_(0, slot_mapping, k.reshape(n, flat_dim))
            flat_v.index_copy_(0, slot_mapping, v.reshape(n, flat_dim))

    def gather(
        self,
        layer_id: int,
        block_table: list[int],
        seq_len: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """ 按逻辑顺序读回前缀 [0, seq_len) 的 K/V """
        if seq_len <= 0:
            empty = self.pool.k.new_empty(
                0,self.pool.num_kv_heads,self.pool.head_dim
            )
            return empty, empty.clone()

        bs = self.pool.block_size
        need_block = (seq_len + bs -1) // bs
        if len(block_table) < need_block:
            raise IndexError("not enough blocks in block_table")

        device = self.pool.k.device
        # 只读取 seq_len 覆盖的页，最后一页可能还有旧请求的数据。
        table = torch.tensor(block_table[:need_block],device=device,dtype=torch.long)
        positions = torch.arange(seq_len,device=device,dtype=torch.long)
        physical = table[positions // bs]
        offsets = positions % bs
        k = self.pool.k[layer_id,physical,offsets]
        v = self.pool.v[layer_id,physical,offsets]
        return k,v
