from __future__ import annotations
from collections import deque
from ..data import KVManager, ScheduledBatch, Sequence, SequenceStatus


class Scheduler:
    """按序列数和 token 预算调度 prefill 与 decode。"""

    def __init__(
        self,
        kv: KVManager,
        *,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        eos_token_id: int,
        mix_prefill_decode: bool = True,
    ) -> None:
        self.kv = kv

        self.max_num_seqs = max_num_seqs

        self.max_num_batched_tokens = max_num_batched_tokens

        self.eos = eos_token_id

        self.mix_prefill_decode = mix_prefill_decode

        self.waiting: deque[Sequence] = deque()

        self.running: deque[Sequence] = deque()

    def is_finished(self) -> bool:
        """判断是否所有请求都已执行完成。"""
        return not self.waiting and not self.running

    def add(self, seq: Sequence) -> None:
        """将新序列加入等待队列。"""
        seq.status = SequenceStatus.WAITING
        self.waiting.append(seq)

    def schedule(self) -> ScheduledBatch:
        """调度一步可执行的序列。"""
        if self.mix_prefill_decode:
            p, d = self._schedule_mixed()
        else:
            p, d = self._schedule_prefill_first()
        return ScheduledBatch(prefills=p, decodes=d)

    def _room(self, prefills: list[Sequence], decodes: list[Sequence]) -> bool:
        """判断当前批次是否还能容纳新的序列。"""
        return len(prefills) + len(decodes) < self.max_num_seqs

    def _try_alloc(self, seq: Sequence) -> bool:
        """已绑定的页直接复用，分配失败时保留等待状态。"""
        if seq.block_table:
            return True
        if not self.kv.can_allocate(seq):
            return False
        self.kv.allocate(seq)
        return True

    def _schedule_decode(
        self,
        prefills: list[Sequence],
        decodes: list[Sequence],
        tokens_used: int,
    ) -> int:
        """优先保留队头的解码请求，KV 不够时从队尾抢占。"""
        while self.running and self._room(prefills, decodes):
            if tokens_used + 1 > self.max_num_batched_tokens:
                break

            seq = self.running.popleft()

            while not self.kv.can_append(seq) and self.running:
                self.preempt(self.running.pop())

            if not self.kv.can_append(seq):
                self.preempt(seq)
                break

            seq.num_scheduled_tokens = 1
            self.kv.may_append(seq)
            decodes.append(seq)
            tokens_used += 1

        if decodes:
            # extendleft 会反转顺序，先 reversed 才能维持原队列顺序。
            self.running.extendleft(reversed(decodes))

        return tokens_used

    def _pull_prefill_chunk(
        self,
        prefills: list[Sequence],
        decodes: list[Sequence],
        tokens_used: int,
        *,
        allow_trailing_partial: bool = True,
    ) -> int:
        """用剩余预算处理等待队列，返回累计调度的 token 数。"""
        if not self.waiting or not self._room(prefills, decodes):
            return tokens_used

        # 一轮最多留一个未完成的 prefill，下一轮从它的缓存位置继续。
        n_partial = 0

        for seq in list(self.waiting):
            if not self._room(prefills, decodes):
                break

            remaining = self.max_num_batched_tokens - tokens_used
            if remaining <= 0:
                break

            if not self._try_alloc(seq):
                break

            need = seq.num_tokens - seq.num_cached_tokens

            if need <= 0:
                seq.status = SequenceStatus.RUNNING
                self.waiting.remove(seq)
                self.running.append(seq)
                continue

            if remaining < need and prefills and not allow_trailing_partial:
                break

            chunk = min(need, remaining)
            seq.num_scheduled_tokens = chunk
            prefills.append(seq)
            tokens_used += chunk

            if seq.num_cached_tokens + chunk == seq.num_tokens:
                seq.need_sample = True
                seq.status = SequenceStatus.RUNNING
                self.waiting.remove(seq)
                self.running.append(seq)
            else:
                seq.need_sample = False
                n_partial += 1
                if n_partial >= 1:
                    break

        return tokens_used

    def _schedule_prefill_first(self) -> tuple[list[Sequence], list[Sequence]]:
        """优先调度 prefill，有剩余长请求时留到下一轮。"""
        prefills: list[Sequence] = []
        decodes: list[Sequence] = []

        self._pull_prefill_chunk(prefills, decodes, 0, allow_trailing_partial=False)

        if prefills:
            return prefills, []

        self._schedule_decode(prefills, decodes, 0)
        return [], decodes

    def _schedule_mixed(self) -> tuple[list[Sequence], list[Sequence]]:
        """先为 decode 留出预算，再填入 prefill 分块。"""
        prefills: list[Sequence] = []
        decodes: list[Sequence] = []

        used = self._schedule_decode(prefills, decodes, 0)

        if decodes:
            self._pull_prefill_chunk(prefills, decodes, used)
            return prefills, decodes

        return self._schedule_prefill_first()

    def preempt(self, seq: Sequence) -> None:
        """释放本轮占用的页，把请求放回等待队头。"""
        if seq.status == SequenceStatus.FINISHED:
            return

        seq.status = SequenceStatus.WAITING
        self.kv.deallocate(seq, publish=False)
        # 被抢占的请求优先恢复，避免一直排在新请求后面。
        self.waiting.appendleft(seq)

    def postprocess(
        self,
        seqs: list[Sequence],
        token_ids: list[int],
        *,
        is_prefill: bool,
    ) -> list[Sequence]:
        """按 seqs 的顺序消费采样结果，只返回本步结束的请求。"""
        finished: list[Sequence] = []

        for seq, token_id in zip(seqs, token_ids):
            seq.num_cached_tokens += seq.num_scheduled_tokens

            # 先发布本轮写完的 KV，再追加新采样的 token。
            self.kv.sync_prefix(seq)
            seq.num_scheduled_tokens = 0

            # 中间分块只推进缓存位置，不能把占位采样结果写入序列。
            if is_prefill and seq.num_cached_tokens < seq.num_prompt_tokens:
                continue

            if seq.max_tokens <= 0:
                seq.status = SequenceStatus.FINISHED
                self.kv.deallocate(seq, publish=True)
                finished.append(seq)
                continue

            seq.append_token(token_id)
            hit_eos = (not seq.ignore_eos) and token_id == self.eos
            hit_len = seq.num_completion_tokens >= seq.max_tokens

            if hit_eos or hit_len:
                seq.status = SequenceStatus.FINISHED

                self.kv.deallocate(seq, publish=True)
                finished.append(seq)

        if finished:
            done = {s.seq_id for s in finished}
            self.running = deque(s for s in self.running if s.seq_id not in done)

        return finished
