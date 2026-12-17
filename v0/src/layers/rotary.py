from __future__ import annotations
import torch
from torch import nn

def _rotate(x: torch.Tensor,cos:torch.Tensor,sin:torch.Tensor) -> torch.Tensor:
    # Qwen3 将前后半维配对，改成奇偶交错会改变旋转结果。
    x1,x2 = x.chunk(2,dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin),dim=-1)

class RotaryEmbedding(nn.Module):
    def __init__(self,head_size:int,rotary_dim:int,max_position_embedding:int,base:float) -> None:
        super(RotaryEmbedding,self).__init__()
        if rotary_dim % 2 != 0:
            raise ValueError("rotary_dim must be even")
        self.head_size = head_size
        self.rotary_dim = rotary_dim

        # 建表时显式指定 FP32，避免受加载权重时的默认 dtype 影响。
        inv_freq = 1.0 / (
            base ** (torch.arange(0, rotary_dim, 2,dtype=torch.float) / rotary_dim)
        )
        t = torch.arange(max_position_embedding,dtype=torch.float)
        freqs = torch.outer(t,inv_freq)
        self.register_buffer(
            'cos_sin_cache',
            torch.cat((freqs.cos(),freqs.sin()),dim=-1),
        persistent=False,
        )

    def forward(self,positions:torch.Tensor,query:torch.Tensor,key:torch.Tensor) -> tuple[torch.Tensor,torch.Tensor]:
        flat = positions.reshape(-1)
        cos_sin = self.cos_sin_cache.index_select(0,flat).to(dtype=query.dtype)
        cos,sin = cos_sin.chunk(2,dim=-1)
        # 给头维留一个广播维度，这张表要同时用于 Q 和 KV 两种头数。
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
        def _apply(x:torch.Tensor)-> torch.Tensor:
            shape = x.shape
            x = x.reshape(flat.numel(),-1,self.head_size)
            x_rot = _rotate(x[..., : self.rotary_dim], cos, sin)
            # 部分旋转时，尾部维度保持原值。
            x_pass = x[..., self.rotary_dim:]
            x_out = torch.cat([x_rot, x_pass], dim=-1)
            return x_out.reshape(shape)
        return _apply(query),_apply(key)

if __name__ == "__main__":
    head_size = 64
    rotary_dim = 32
    max_pos = 128
    base = 10000.0
    rope = RotaryEmbedding(head_size, rotary_dim, max_pos, base)

    q = torch.randn(1, 8, 4, head_size)
    k = torch.randn_like(q)
    pos = torch.arange(8).unsqueeze(0)

    q_rot, k_rot = rope.forward(pos,q,k)
    print("q shape", q_rot.shape)
    print("k shape", k_rot.shape)
