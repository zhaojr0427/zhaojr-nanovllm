"""按 slot 写入 KV，按逻辑页表读回。页的分配和回收由 kv 管理。"""

from .slots import slots_tensor
from .store import PagedStore

__all__ = [
    "PagedStore",
    "slots_tensor",
]
