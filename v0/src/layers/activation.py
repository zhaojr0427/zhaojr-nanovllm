from __future__ import division
import torch
import torch.nn.functional as F
from torch import nn

class SiluAndMul(nn.Module):
    """silu and mul 组合算子"""
    def forward(self,x:torch.Tensor) -> torch.Tensor:
        # 调用方按 [up, gate] 拼接，换融合算子时核对顺序。
        x,y = x.chunk(2,dim=-1)
        return F.silu(y) * x

if __name__ == "__main__":
    mod = SiluAndMul()
    x = torch.randn(2, 10, 128)
    out = mod(x)
    print("out shape", out.shape)
