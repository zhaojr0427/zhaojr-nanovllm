from __future__ import annotations
import torch
import torch.nn.functional as F
from torch import nn

class Attention(nn.Module):
    def __init__(self,num_heads:int,head_dim:int,num_kv_heads:int) -> None:
        """GQA 即分组查询注意力 多个Q公用一组KV"""
        super().__init__()
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads mast be divided by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.scaling = head_dim ** -0.5
    def forward(self, q:torch.Tensor,k:torch.Tensor,v:torch.Tensor)->torch.Tensor:
        # SDPA 接收 [B, H, S, D]，返回前要把序列维换回来。
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        out = F.scaled_dot_product_attention(q,k,v,is_causal=True,scale=self.scaling,enable_gqa=self.num_kv_heads!=self.num_heads)
        return out.transpose(1, 2).contiguous()

if __name__ == "__main__":
    attn = Attention(num_heads=8, head_dim=64, num_kv_heads=2)
    B, S = 1, 8
    q = torch.randn(B, S, 8, 64)
    k = torch.randn(B, S, 2, 64)
    v = torch.randn(B, S, 2, 64)
    out = attn.forward(q, k, v)
    print("out shape", out.shape)
