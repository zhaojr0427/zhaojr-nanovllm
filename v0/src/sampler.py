from __future__ import annotations
import torch

class Sampler:
    def __call__(self,
        logits: torch.Tensor,
        temperatures: torch.Tensor | None = None,
        top_ps: torch.Tensor | None = None,
        top_ks: torch.Tensor | None = None,
    )->torch.Tensor:
        if temperatures is None and top_ps is None and top_ks is None:
            return torch.argmax(logits, dim=-1)

        # 过滤和 softmax 都在 FP32 下做。
        logits = logits.float()
        if temperatures is not None:
            temperatures = torch.where(temperatures <= 0, 1.0, temperatures)
            logits = logits / temperatures.unsqueeze(1)
        logits = _top_k_top_p(logits, top_ps, top_ks)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)

def _top_k_top_p(
    logits: torch.Tensor,
    p: torch.Tensor | None = None,
    k: torch.Tensor | None = None,
)->torch.Tensor:
    if p is None and k is None:
        return logits
    vocab = logits.size(-1)
    # 这里按升序排。改排序方向时，top-k 下标和 top-p 累加方向要一起改。
    sorted_logits,sorted_idx = logits.sort(dim=-1,descending=False)

    if k is not None:
        k = torch.where(k<=0,vocab,k)
        cutoff = sorted_logits.gather(1,(vocab-k.to(torch.long)).unsqueeze(1))
        sorted_logits = sorted_logits.masked_fill(sorted_logits<cutoff,-float("inf"))

    if p is not None:
        p = torch.where(p <= 0, 1.0, p)
        probs = sorted_logits.softmax(dim=-1)
        mask = probs.cumsum(dim=-1) <= (1 - p).unsqueeze(1)
        # 即使累计概率发生舍入，也要留下分数最高的候选。
        mask[:, -1] = False
        sorted_logits = sorted_logits.masked_fill(mask, -float("inf"))
    return torch.empty_like(sorted_logits).scatter_(1, sorted_idx, sorted_logits)
