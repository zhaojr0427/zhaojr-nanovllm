from __future__ import annotations

import torch
from transformers import AutoTokenizer

from .config import EngineConfig
from .model import Qwen3ForCausalLM
from .model_loader import load_model, default_dtype_context, skip_param_init
from .sampler import Sampler

class Engine:
    def __init__(self,config:EngineConfig) -> None:
        self.config = config
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.dtype = self._resolve_dtype()

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model,trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eos_token_id = self.tokenizer.eos_token_id

        # 跳过了参数初始化，加载时漏掉的权重必须报错。
        with default_dtype_context(self.dtype), skip_param_init():
            self.model = Qwen3ForCausalLM(config.hf_config)
        load_model(self.model,config.model)
        self.model = self.model.to(dtype=self.dtype,device=self.device).eval()
        if not config.enforce_eager and self.device.type == "cuda":
            self.model = torch.compile(self.model,mode="reduce-overhead")

        self.sampler = Sampler()

    def _resolve_dtype(self) -> torch.dtype:
        if self.config.dtype != "auto":
            return getattr(torch,self.config.dtype)
        cfg = self.config.hf_config
        dt = getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)
        return dt if isinstance(dt,torch.dtype) else torch.float16

    @torch.inference_mode()
    def generate_ids(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
    ):
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        if max_new_tokens == 0:
            return
        if not prompt:
            raise ValueError("empty prompt")
        ids = (
            list(prompt)
            if isinstance(prompt,list)
            else self.tokenizer.encode(prompt)
        )
        ctx = self.config.context_len

        if len(ids) > ctx:
            ids = ids[-ctx:]

        def pack(v,dtype):
            return None if v is None else torch.tensor([v],device=self.device,dtype=dtype)

        # 贪心模式下三个采样参数都要置空，否则 Sampler 会走随机采样。
        temp_t = None if temperature<=0 else pack(temperature,torch.float)
        top_p_t = pack(top_p, torch.float) if temp_t is not None else None
        top_k_t = pack(top_k, torch.int) if temp_t is not None else None

        # 保留全序列重算，方便和 v1 的增量解码对比。
        for _ in range(max_new_tokens):
            input_ids = torch.tensor([ids], device=self.device,dtype=torch.long)
            positions = torch.arange(len(ids),device=self.device).unsqueeze(0)

            h = self.model(input_ids,positions)
            # 只投影最后一个位置，避免生成整段的词表 logits。
            logits = self.model.compute_logits(h[:,-1:]).squeeze(1)
            next_id = int(self.sampler(logits,temp_t,top_p_t,top_k_t).item())
            yield next_id
            ids.append(next_id)
            if next_id==self.eos_token_id or len(ids)>= ctx:
                break

    def generate(self, prompt, max_new_tokens=128, temperature=0.0, top_p=None, top_k=None):
        """流式文本接口。计时和逐 token 对比使用 generate_ids。"""
        for token in self.generate_ids(prompt, max_new_tokens, temperature, top_p, top_k):
            yield self.tokenizer.decode([token])
