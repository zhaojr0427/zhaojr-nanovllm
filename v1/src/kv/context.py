"""单次前向使用的 KV 页表与写入位置。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..pagedattention import PagedStore


@dataclass
class ForwardContext:
    """本次写入范围为 [cache_len, seq_len)。"""

    is_prefill: bool
    cache_len: int
    seq_len: int
    slot_mapping: torch.Tensor
    block_table: list[int]
    store: PagedStore

# 上下文由整个模块共享。每次生成结束都要清空，不能交错运行两个请求。
_forward_ctx: ForwardContext | None = None

def set_forward_context(ctx: ForwardContext | None) -> None:
    """设置或清除当前前向的上下文。"""
    global _forward_ctx
    _forward_ctx = ctx

def get_forward_context() -> ForwardContext | None:
    """ 读取当前 ForwardContext；无则 Attention 走无缓存 SDPA """
    return _forward_ctx
