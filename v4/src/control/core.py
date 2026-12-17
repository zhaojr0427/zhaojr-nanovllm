from __future__ import annotations

import gc

import torch

from ..config import EngineConfig
from ..data import EngineCoreOutput, KVManager, ScheduledBatch, Sequence
from .executor import create_executor
from .scheduler import Scheduler


class EngineCore:

    _MAX_IDLE_STEPS = 1024

    def __init__(
        self,
        config: EngineConfig,
        *,
        eos_token_id: int,
        device: torch.device,
        dtype: torch.dtype,
        executor=None,
    ) -> None:
        self.config = config
        self.eos_token_id = eos_token_id

        self.executor = executor or create_executor(config, device, dtype)

        self._idle_steps = 0
        self._init_kv()

    def _build_scheduler(self) -> Scheduler:
        return Scheduler(
            self.kv,
            max_num_seqs=self.config.max_num_seqs,
            max_num_batched_tokens=self.config.max_num_batched_tokens,
            eos_token_id=self.eos_token_id,
            mix_prefill_decode=self.config.mix_prefill_decode,
        )

    def _init_kv(self) -> None:
        """初始化 KV 池和调度器。"""
        # 重建 KV 池时同步替换调度器，避免继续使用上一轮的页表。
        self.kv: KVManager = self.executor.init_kv()
        self.scheduler = self._build_scheduler()
        self.last_num_cached_tokens = 0

    def add_request(self, seq: Sequence) -> None:
        """将一条已编码的请求加入调度队列。"""
        self.scheduler.add(seq)

    def has_unfinished(self) -> bool:
        """是否还有未完成的请求（等待中或正在生成）。"""
        return not self.scheduler.is_finished()

    def step(self) -> tuple[list[EngineCoreOutput], int]:
        """执行一个批次，返回各请求的增量输出与本步 token 数。"""
        sched: ScheduledBatch = self.scheduler.schedule()

        if sched.is_empty():
            if not self.scheduler.is_finished():
                # 空队列可以正常退出。还有请求却连续空转时，检查 KV 池是否耗尽。
                self._idle_steps += 1
                if self._idle_steps >= self._MAX_IDLE_STEPS:
                    raise RuntimeError(
                        "scheduler returned empty for too long while requests remain "
                        f"(idle_steps={self._idle_steps}). Likely KV pool exhaustion "
                        f"(free_blocks={self.kv.num_free})."
                    )
            return [], 0

        self._idle_steps = 0

        n_p, n_d = self.executor.run(sched)
        self.last_num_cached_tokens = self.kv.last_num_cached_tokens

        # 在 update 清空调度计数前统计实际处理的 token 数。
        prefill_toks = sum(s.num_scheduled_tokens for s in sched.prefills)
        metric = prefill_toks + len(sched.decodes)

        p_ids, d_ids = self.executor.read_samples(n_p, n_d)

        outputs = self.scheduler.update(sched, p_ids, d_ids)
        return outputs, metric

    def destroy(self) -> None:
        """
            释放引擎核心资源。
            先销毁执行器（释放模型权重与 KV 显存），
            再断开对 KV 和调度器的引用，最后触发 GC 与 CUDA 缓存回收。
        """
        self.executor.destroy()
        self.kv = None
        self.scheduler = None
        gc.collect()
        torch.cuda.empty_cache()
