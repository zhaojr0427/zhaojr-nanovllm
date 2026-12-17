from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import replace

import torch
from transformers import AutoTokenizer

from ..config import EngineConfig
from ..data import Sequence, SequenceStatus
from ..sampling_params import SamplingParams
from .client import InprocClient, make_client


class Engine:
    """提交请求并跟踪输出。DP 副本通过客户端管理，TP 和 PP 由执行器处理。"""

    def __init__(self, config: EngineConfig, executor=None) -> None:
        self.config = config
        self.device = torch.device("cuda:0")
        self.dtype = self._resolve_dtype()

        # 禁用 BF16 matmul 的低精度 reduction，保证累加精度。
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        self.tokenizer = self._load_tokenizer()
        self.eos_token_id = int(self.tokenizer.eos_token_id)
        self.context_len = config.context_len
        self.block_size = config.block_size

        # torchrun 已初始化 rank 0 的执行器，直接复用，避免重复建组。
        self._client = make_client(
            config,
            eos_token_id=self.eos_token_id,
            device=self.device,
            dtype=self.dtype,
            executor=executor,
        )

        self._seqs: dict[int, Sequence] = {}

    def _resolve_dtype(self) -> torch.dtype:
        """根据配置解析计算精度，默认回退到模型自带的 torch_dtype。"""
        if self.config.dtype != "auto":
            return getattr(torch, self.config.dtype)
        dt = getattr(self.config.hf_config, "torch_dtype", None)
        return dt if isinstance(dt, torch.dtype) else torch.float16

    def _load_tokenizer(self):
        """加载 tokenizer，若缺少 pad_token 则用 eos_token 补位。"""
        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model, trust_remote_code=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer

    @property
    def scheduler(self):
        """调试时只允许从单副本进程直接访问调度器。"""
        if not isinstance(self._client, InprocClient):
            raise NotImplementedError(
                "scheduler is only reachable for the in-process (dp=1) engine"
            )
        return self._client.engine_core.scheduler

    @property
    def last_num_cached_tokens(self) -> int:
        """上一步命中前缀缓存的 token 数。dp>1 时暂不支持，返回 0。"""
        if not isinstance(self._client, InprocClient):
            return 0
        return self._client.engine_core.last_num_cached_tokens

    def reset_kv(self, prefix_backend: str | None = None) -> None:
        """
            清空 KV cache 并重建调度器。
            可选切换前缀缓存后端（"none" / "hash" / "radix"）。
            仅支持 dp=1。
        """
        if not isinstance(self._client, InprocClient):
            raise NotImplementedError("reset_kv is only supported for dp=1")
        if prefix_backend is not None and prefix_backend not in ("none", "hash", "radix"):
            raise ValueError(f"invalid prefix_backend: {prefix_backend!r}")
        core = self._client.engine_core
        core.kv = core.executor.reset_kv(prefix_backend)
        core.scheduler = core._build_scheduler()
        core.last_num_cached_tokens = 0
        torch.cuda.empty_cache()

    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams | None = None,
    ) -> Sequence:
        """提交请求并返回用于跟踪进度的 Sequence，生成预算受上下文剩余长度限制。"""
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
        self._seqs[seq.seq_id] = seq
        self._client.add_request(seq)
        return seq

    def step(self) -> tuple[list[tuple[int, list[int]]], int]:
        """返回本步结束的请求及其完整生成序列，以及本步处理的 token 数。"""
        outputs, metric = self._client.step()

        # 只有跨进程的副本才要补写增量。同进程的 Sequence 已被调度器更新。
        if not isinstance(self._client, InprocClient):
            for out in outputs:
                seq = self._seqs.get(out.seq_id)
                if seq is None:
                    continue
                for tid in out.new_token_ids:
                    seq.append_token(tid)
                if out.is_finished:
                    seq.status = SequenceStatus.FINISHED

        finished: list[tuple[int, list[int]]] = []
        for out in outputs:
            if out.is_finished:
                seq = self._seqs.get(out.seq_id)
                if seq is not None:
                    finished.append(
                        (out.seq_id, seq.token_ids[seq.num_prompt_tokens :])
                    )
        return finished, metric

    def generate_batch(
        self,
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None = None,
    ) -> list[str]:
        """批量推理，按输入顺序返回文本。"""
        sps = self._normalize_sampling_params(prompts, sampling_params)
        seqs = [self.add_request(p, sp) for p, sp in zip(prompts, sps)]
        finished_text: dict[int, str] = {}
        while self.has_unfinished():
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

    def has_unfinished(self) -> bool:
        """是否还有未完成的请求在调度队列中。"""
        return self._client.has_unfinished()

    @staticmethod
    def _normalize_sampling_params(
        prompts: list[str | list[int]],
        sampling_params: SamplingParams | list[SamplingParams] | None,
    ) -> list[SamplingParams]:
        """
            将采样参数统一为与 prompts 等长的列表。
            支持三种输入：None（全部默认）、单个（广播）、列表（逐一对应）。
        """
        if sampling_params is None:
            return [SamplingParams() for _ in prompts]
        if isinstance(sampling_params, SamplingParams):
            return [sampling_params for _ in prompts]
        if len(sampling_params) != len(prompts):
            raise ValueError("sampling_params length must match prompts")
        return list(sampling_params)

    def destroy(self) -> None:
        """释放引擎资源：关闭底层 client，清空请求镜像。"""
        self._client.destroy()
        self._seqs.clear()
