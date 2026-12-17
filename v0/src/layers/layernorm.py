from __future__ import annotations
import torch
from torch import nn

class RMSNorm(nn.Module):
    def __init__(self,hidden_size:int,eps:float = 1e-6):
        super().__init__()

        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
    def forward(self, x:torch.Tensor,residual:torch.Tensor|None = None) -> torch.Tensor | tuple[torch.Tensor,torch.Tensor]:
        orig_dtype = x.dtype
        # 残差相加和均方计算都用 FP32，最后再转回输入精度。
        x32 = x.float()
        if residual is not None:
            x32 = x32 + residual.float()
            residual =  x32.to(orig_dtype)

        rms = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        x_normed = x32 * rms
        out32 = x_normed * self.weight.float()
        out = out32.to(orig_dtype)
        return (out,residual) if residual is not None else out

if __name__ == "__main__":
    norm = RMSNorm(64)
    x = torch.randn(1, 10, 64)
    o1 = norm(x)
    print(o1.shape)

    res = torch.randn_like(x)
    o2, res_new = norm(x, res)
    print(o2.shape, res_new.shape)
