from __future__ import annotations
import gc
import warnings
from collections.abc import Iterator
from dataclasses import replace
import torch
from transformers import AutoTokenizer

from ..compute.executor import ModelExecutor
from ..config import EngineConfig
from ..data import KVManager, Sequence
from ..sampling_params import SamplingParams
from .scheduler import Scheduler


class Engine:
    """管理请求与调度。模型和 KV 池由 ModelExecutor 持有。"""

    _MAX_IDLE_STEPS = 1024

    def __init__(self, config: EngineConfig):
        self.config = config
        self.device = torch.device("cuda:0")
        self.dtype = self._resolve_dtype()

        # 做贪心输出对照时，保持各版本的 BF16 归约精度一致。
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        self.tokenizer = self._load_tokenizer()
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        self.context_len = config.context_len
        self.block_size = config.block_size

        self.executor = ModelExecutor(config, self.device, self.dtype)
        self._idle_steps = 0
        self._init_kv()

    def _resolve_dtype(self) -> torch.dtype:
        """优先采用显式 dtype，模型未声明精度时回退到 FP16。"""
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)
        dt = getattr(self.config.hf_config, "torch_dtype", None)
        return dt if isinstance(dt, torch.dtype) else torch.float16

    def _load_tokenizer(self):
        """加载 tokenizer，并确保 pad_token 可用。"""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    def _build_scheduler(self) -> Scheduler:
        return Scheduler(
            self.kv,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            eos_token_id=self.eos_token_id,
            mix_prefill_decode=self.config.mix_prefill_decode,
        )

    def _init_kv(self) -> None:
        """初始化 KV 池与调度器（KV 池与 runner 由 executor 装配）。"""
        self.kv = self.executor.init_kv()
        self.scheduler = self._build_scheduler()
        self.last_num_cached_tokens = 0

    def reset_kv(self, prefix_backend: str | None = None) -> None:
        """重建 KV cache 池、调度器和 ModelRunner。

        Args:
            prefix_backend: 可选的新前缀缓存后端，仅支持 "none"、"hash"、"radix"。

        Raises:
            ValueError: prefix_backend 非法。
        """
        if prefix_backend is not None and prefix_backend not in ("none", "hash", "radix"):
            raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
        self.kv = self.executor.reset_kv(prefix_backend)
        self.scheduler = self._build_scheduler()
        self.last_num_cached_tokens = 0
        torch.cuda.empty_cache()

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Sequence:
        """添加一条生成请求。

        Args:
            prompt: 文本 prompt 或 token id 列表。
            sampling_params: 采样参数；为 None 时使用默认采样参数。

        Returns:
            已加入调度器的 Sequence 对象。

        Raises:
            ValueError: prompt 为空。
        """
        sp = sampling_params or SamplingParams()
        token_ids = (
            list(prompt) if isinstance(prompt, list) else self.tokenizer.encode(prompt)
        )
        if not token_ids:
            raise ValueError("empty prompt")

        if len(token_ids) > self.context_len:
            warnings.warn(
                f"prompt length {len(token_ids)} > context_len={self.context_len}; "
                f"truncating to last {self.context_len} tokens",
                stacklevel=2,
            )
            token_ids = token_ids[-self.context_len :]

        max_ok = max(0, self.context_len - len(token_ids))
        if sp.max_tokens > max_ok:
            warnings.warn(
                f"max_tokens={sp.max_tokens} + prompt={len(token_ids)} exceeds "
                f"context_len={self.context_len}; clamping max_tokens to {max_ok}",
                stacklevel=2,
            )
            sp = replace(sp, max_tokens=max_ok)

        seq = Sequence.from_prompt(token_ids, block_size=self.block_size, sampling=sp)
        self.scheduler.add(seq)
        return seq

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        """返回本步结束的请求及其完整生成序列，以及本步处理的 token 数。"""
        sched = self.scheduler.schedule()
        if sched.is_empty():
            if not self.scheduler.is_finished():
                # 队列非空却连续拿不到批次时，先检查还有多少 KV 页可分配。
                self._idle_steps += 1
                if self._idle_steps >= self._MAX_IDLE_STEPS:
                    raise RuntimeError(
                        "scheduler returned empty for too long while requests remain "
                        f"(idle_steps={self._idle_steps}). Likely KV pool exhaustion "
                        f"(free_blocks={self.kv.num_free})."
                    )
            return [], 0
        self._idle_steps = 0

        self.last_num_cached_tokens = self.kv.last_num_cached_tokens

        # 命中的前缀不参与本轮计算，吞吐统计只计实际调度的 token。
        prefill_toks = sum(s.num_scheduled_tokens for s in sched.prefills)
        metric = prefill_toks + len(sched.decodes)

        n_p, n_d = self.executor.run(sched)
        p_ids, d_ids = self.executor.read_samples(n_p, n_d)

        finished: list[Sequence] = []
        if sched.decodes:
            finished.extend(self.scheduler.postprocess(sched.decodes, d_ids, is_prefill=False))
        if sched.prefills:
            finished.extend(self.scheduler.postprocess(sched.prefills, p_ids, is_prefill=True))
        outputs = [
            (seq.seq_id, seq.token_ids[seq.num_prompt_tokens :]) for seq in finished
        ]
        return outputs, metric

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        """按输入顺序返回文本，允许各请求在不同步结束。"""
        sps = self._normalize_sampling_params(prompts, sampling_params)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, sps)]
        finished_text: dict[int, str] = {}
        while not self.scheduler.is_finished():
            outputs, _ = self.step()
            for seq_id, completion_ids in outputs:
                finished_text[seq_id] = self.tokenizer.decode(completion_ids)
        return [finished_text[seq.seq_id] for seq in seqs]

    def generate(
        self,
        prompt: str | list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
    ) -> Iterator[str]:
        """逐步返回当前请求新增的文本片段。"""
        sp = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            max_tokens=max_new_tokens,
        )
        seq = self.add_request(prompt, sp)
        emitted = 0
        while not seq.is_finished:
            self.step()
            while emitted < seq.num_completion_tokens:
                tid = seq.token_ids[seq.num_prompt_tokens + emitted]
                emitted += 1
                yield self.tokenizer.decode([tid])

    @staticmethod
    def _normalize_sampling_params(
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None,
    ) -> list[SamplingParams]:
        """将 sampling_params 归一化为与 prompts 长度一致的列表。"""
        if sampling_params is None:
            return [SamplingParams() for _ in prompts]
        if isinstance(sampling_params, SamplingParams):
            return [sampling_params for _ in prompts]
        if len(sampling_params) != len(prompts):
            raise ValueError("sampling_params length must match prompts")
        return list(sampling_params)

    def destroy(self) -> None:
        """释放 executor（模型、KV 池、runner）与调度器占用的显存。"""
        executor = getattr(self, "executor", None)
        if executor is not None:
            executor.destroy()
        self.kv = None
        self.scheduler = None
        gc.collect()
        torch.cuda.empty_cache()
