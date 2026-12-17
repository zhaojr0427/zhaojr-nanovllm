from __future__ import annotations

from typing import Literal

import torch
from transformers import AutoTokenizer

from config import EngineConfig
from model import Qwen3ForCausalLM
from model_loader import load_model, default_dtype_context, skip_param_init
from sampler import Sampler
from kv.context import ForwardContext,set_forward_context
from kv.manager import KVManager
from kv.sequence import Sequence
from pagedattention.slots import slots_tensor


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
        self.context_len = self.config.context_len
        # 跳过随机初始化后，必须在第一次前向前加载全部权重。
        with default_dtype_context(self.dtype), skip_param_init():
            self.model = Qwen3ForCausalLM(config.hf_config)
        load_model(self.model,config.model)
        self.model = self.model.to(dtype=self.dtype,device=self.device).eval()
        self.sampler = Sampler()
        self._init_kv()
        self.last_num_cached_tokens=0

    def _init_kv(self) -> None:
        """按当前 config 重建页池与前缀索引（不重载模型权重）"""
        self.kv = KVManager(
            self.model,
            num_blocks=self.config.num_kv_blocks,
            block_size=self.config.block_size,
            prefix_backend=self.config.prefix_backend,
            device=self.device,
            dtype=self.dtype,
        )
    def reset_kv(
        self,prefix_backend: Literal["none","hash","radix"] | None = None,
    ) -> None:
        """清空 KV / 前缀状态；可选切换 prefix_backend。供测试复用同一模型 """
        if prefix_backend is not None:
            if prefix_backend not in ("none","hash","radix"):
                raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
            self.config.prefix_backend = prefix_backend
        # 重建期间新旧 KV 池会同时占用显存。
        old = getattr(self,"kv",None)
        self._init_kv()
        self.last_num_cached_tokens = 0
        if old is not None:
            del old
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def _bind_ctx(
        self,
        seq: Sequence,
        *,
        is_prefill: bool,
        cache_len: int,
        write_end: int,
    ) -> None:
        """安装 ForwardContext：暴露本步要写入的 slot_mapping 与页表给 Attention """
        slots = slots_tensor(
            seq.block_table,
            cache_len,
            write_end,
            self.kv.block_size,
            device=self.device,
        )
        set_forward_context(
            ForwardContext(
                is_prefill=is_prefill,
                cache_len=cache_len,
                seq_len=write_end,
                slot_mapping=slots,
                block_table=seq.block_table,
                store=self.kv.store,
            )
        )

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
        input_ids = (
            list(prompt)
            if isinstance(prompt,list)
            else self.tokenizer.encode(prompt)
        )
        if len(input_ids) > self.context_len:
            input_ids = input_ids[-self.context_len:]

        def pack(v,dtype):
            return None if v is None else torch.tensor([v],device=self.device,dtype=dtype)

        # 贪心模式要同时关掉 top-p 和 top-k，避免沿用配置文件里的采样参数。
        temp_t = None if temperature<=0 else pack(temperature,torch.float)
        top_p_t = pack(top_p, torch.float) if temp_t is not None else None
        top_k_t = pack(top_k, torch.int) if temp_t is not None else None

        seq: Sequence = self.kv.new_sequence(input_ids)
        self.kv.allocate(seq)
        self.last_num_cached_tokens = seq.num_cached_tokens
        cached = seq.num_cached_tokens
        prompt_len = len(input_ids)

        try:
            if cached < prompt_len:
                self._bind_ctx(
                    seq,is_prefill=True,cache_len=cached,write_end=prompt_len,
                )
                # 只送未命中的后缀，位置编号仍从 cached 开始。
                new_ids = input_ids[cached:]

                ids = torch.tensor([new_ids], device=self.device,dtype=torch.long)
                positions = torch.arange(cached,prompt_len,device=self.device).unsqueeze(0)
                h = self.model(ids,positions)
                logits = self.model.compute_logits(h[:,-1:]).squeeze(1)

            else:
                # 整段命中时只有 KV，仍需重算最后一个位置才能得到首个输出的 logits。
                self._bind_ctx(
                    seq, is_prefill=False, cache_len=prompt_len - 1, write_end=prompt_len
                )
                ids = torch.tensor([[input_ids[-1]]], device=self.device, dtype=torch.long)
                positions = torch.tensor(
                    [[prompt_len - 1]], device=self.device, dtype=torch.long
                )
                h = self.model(ids, positions)
                logits = self.model.compute_logits(h[:, -1:]).squeeze(1)

            next_id = int(self.sampler(logits,temp_t,top_p_t,top_k_t).item())
            yield next_id
            # prefill 已经生成一个 token，剩余预算要减一。
            for _ in range(max_new_tokens - 1):
                if next_id == self.eos_token_id or seq.num_tokens >= self.context_len:
                    break
                pos = seq.num_tokens
                # 下一步要写 KV 时才追加，避免把最后采样但尚未计算的 token 发布到缓存。
                seq.append_token(next_id)
                self.kv.ensure_blocks(seq)
                self._bind_ctx(seq, is_prefill=False, cache_len=pos, write_end=pos + 1)
                ids = torch.tensor([[next_id]], device=self.device, dtype=torch.long)
                positions = torch.tensor([[pos]], device=self.device, dtype=torch.long)
                h = self.model(ids, positions)
                logits = self.model.compute_logits(h[:, -1:]).squeeze(1)
                next_id = int(self.sampler(logits, temp_t, top_p_t, top_k_t).item())
                yield next_id
        finally:
            # 生成器被提前关闭时也要清掉上下文并归还页。
            set_forward_context(None)
            self.kv.finish(seq)

    def generate(self, prompt, max_new_tokens=128, temperature=0.0, top_p=None, top_k=None):
        """流式文本接口。计时和逐 token 对比使用 generate_ids。"""
        for token in self.generate_ids(prompt, max_new_tokens, temperature, top_p, top_k):
            yield self.tokenizer.decode([token])
