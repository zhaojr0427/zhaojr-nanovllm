from __future__ import annotations

import multiprocessing as mp
import os
import uuid
from abc import ABC, abstractmethod

import msgspec
import torch
import torch.distributed as dist

from ..compute.worker import Worker
from ..config import EngineConfig
from ..data import KVManager, ScheduledBatch, SchedulerOutput
from ..distributed import ControlChannel, get_world_group


def _sampler_rank(tp_size: int, pp_size: int) -> int:
    """仅最后一个 PP 阶段的 TP rank 0 负责采样。"""
    return (pp_size - 1) * tp_size


def _terminate_procs(procs: list[mp.Process]) -> None:
    """Wait for shutdown, then terminate workers that did not exit."""
    for p in procs:
        p.join(timeout=3)
    for p in procs:
        if p.is_alive():
            p.terminate()
    for p in procs:
        p.join(timeout=3)
    for p in procs:
        if p.is_alive():
            p.kill()
    for p in procs:
        p.join(timeout=5)
    procs.clear()


class ControlCommand(msgspec.Struct):
    """通过 Gloo 广播的执行命令。"""

    op: str                              # "execute" | "reset_kv" | "shutdown"
    sched: SchedulerOutput | None = None
    prefix_backend: str | None = None


class Executor(ABC):
    """在单卡和多卡执行器之间统一调度与采样接口。"""

    def __init__(
        self, config: EngineConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        self.config = config
        self.device = device
        self.dtype = dtype
        self.sampler_rank = _sampler_rank(config.tp_size, config.pp_size)
        self.kv: KVManager | None = None

    def _kv_manager(self, num_blocks: int) -> KVManager:
        """根据 Worker 报告的可用块数，构造门面侧的 KVManager。"""
        return KVManager(
            num_blocks=num_blocks,
            block_size=self.config.block_size,
            prefix_backend=self.config.prefix_backend,
        )

    @abstractmethod
    def init_kv(self) -> KVManager: ...

    @abstractmethod
    def reset_kv(self, prefix_backend: str | None = None) -> KVManager: ...

    @abstractmethod
    def run(self, sched: ScheduledBatch) -> tuple[int, int]: ...

    @abstractmethod
    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]: ...

    @abstractmethod
    def destroy(self) -> None: ...

    def collective_rpc(self, op: str, **payload) -> object:
        """向所有 Worker 广播控制命令。基类默认拒绝未知操作。"""
        raise ValueError(f"unknown control op: {op}")

    def shutdown(self) -> None:
        """通知所有 Worker 退出。单进程实现无需操作。"""
        return None


def _spawn_worker(
    config: EngineConfig, rank: int, tp_rank: int, pp_rank: int
) -> None:
    """初始化子进程，退出时释放本 rank 的通信资源。"""
    worker = Worker(config, rank, tp_rank, pp_rank)
    try:
        worker.init_environment()
        worker.initialize()
        dist.barrier()
        worker_loop(worker)
    finally:
        worker.destroy_environment()


def worker_loop(worker: Worker) -> None:
    """各 rank 按同一顺序处理命令，采样 rank 先回传数量，再回传 token ID。"""
    channel = ControlChannel(get_world_group().cpu_group)
    enc = msgspec.msgpack.Encoder()
    dec = msgspec.msgpack.Decoder(ControlCommand)
    sampler_rank = _sampler_rank(worker.tp_size, worker.pp_size)

    while True:
        cmd = dec.decode(channel.broadcast(None, src=0))

        if cmd.op == "shutdown":
            break

        if cmd.op == "reset_kv":
            worker.reset_kv(cmd.prefix_backend)
            continue

        if cmd.op != "execute":
            raise ValueError(f"unknown control op: {cmd.op}")

        counts = worker.execute_model(cmd.sched)

        # 只有采样 rank 回传结果，其他 rank 直接等下一条命令。
        if worker.rank != sampler_rank:
            continue

        n_p, n_d = counts
        channel.send(enc.encode([n_p, n_d]), dst=0)
        p_ids, d_ids = worker.read_samples(n_p, n_d)
        channel.send(enc.encode([p_ids, d_ids]), dst=0)


class UniprocExecutor(Executor):
    """单卡直接调用本地 worker。"""

    def __init__(
        self, config: EngineConfig, device: torch.device, dtype: torch.dtype
    ) -> None:
        super().__init__(config, device, dtype)
        self.worker = Worker(config, rank=0, tp_rank=0, pp_rank=0)
        self.worker.init_environment()
        self._ready = False

    def init_kv(self) -> KVManager:
        """首次调用时初始化模型权重，之后每次调用构造 KVManager。"""
        if not self._ready:
            self.worker.initialize()
            self._ready = True
        self.kv = self._kv_manager(self.worker.get_kv_cache_size())
        return self.kv

    def reset_kv(self, prefix_backend: str | None = None) -> KVManager:
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend
        self.worker.reset_kv(prefix_backend)
        self.kv = self._kv_manager(self.worker.get_kv_cache_size())
        return self.kv

    def run(self, sched: ScheduledBatch) -> tuple[int, int]:
        """直接调用 Worker 执行前向，返回 (n_prefill, n_decode)。"""
        counts = self.worker.execute_model(sched.to_wire())
        assert counts is not None
        return counts

    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]:
        return self.worker.read_samples(n_p, n_d)

    def collective_rpc(self, op: str, **payload) -> object:
        """单进程下无需广播，直接本地执行。"""
        if op == "reset_kv":
            self.worker.reset_kv(payload.get("prefix_backend"))
            return None
        return super().collective_rpc(op, **payload)

    def destroy(self) -> None:
        self.kv = None
        self.worker.destroy_environment()


class MultiprocExecutor(Executor):
    """rank 0 广播调度结果，并参与本地前向计算。"""

    def __init__(
        self,
        config: EngineConfig,
        device: torch.device,
        dtype: torch.dtype,
        worker: Worker | None = None,
    ) -> None:
        super().__init__(config, device, dtype)

        self._enc = msgspec.msgpack.Encoder()
        self._dec_counts = msgspec.msgpack.Decoder(list[int])
        self._dec_sample = msgspec.msgpack.Decoder(list[list[int]])

        self._procs: list[mp.Process] = []
        # 外部传入的 worker 由 torchrun 管理，退出时不要重复回收。
        self._owns_workers = worker is None
        self._healthy = True

        if worker is None:
            if config.master_addr in ("", "127.0.0.1", "localhost"):
                config.rendezvous_file = (
                    f"/tmp/dzyy_vllm_rdv_{os.getpid()}_{uuid.uuid4().hex}"
                )
            worker = self._spawn_world()

        self.worker = worker
        self.num_blocks = worker.get_kv_cache_size()
        self._channel = ControlChannel(get_world_group().cpu_group)

    def _spawn_world(self) -> Worker:
        """启动非零 rank 后初始化本地 worker，任一阶段失败都要回收子进程。"""
        driver: Worker | None = None
        try:
            ctx = mp.get_context("spawn")
            tp, pp = self.config.tp_size, self.config.pp_size

            for pp_rank in range(pp):
                for tp_rank in range(tp):
                    rank = pp_rank * tp + tp_rank
                    if rank == 0:
                        continue
                    p = ctx.Process(
                        target=_spawn_worker,
                        args=(self.config, rank, tp_rank, pp_rank),
                        daemon=False,
                    )
                    p.start()
                    self._procs.append(p)

            driver = Worker(self.config, rank=0, tp_rank=0, pp_rank=0)
            driver.init_environment()
            driver.initialize()

            # 等各 rank 都加载完模型再发第一条调度指令。
            dist.barrier()
            return driver

        except BaseException:
            _terminate_procs(self._procs)
            if driver is not None:
                try:
                    driver.destroy_environment()
                except Exception:
                    pass
            raise

    def init_kv(self) -> KVManager:
        """按 worker 实际分配的页数初始化调度端的 KV 管理器。"""
        self.kv = self._kv_manager(self.num_blocks)
        return self.kv

    def reset_kv(self, prefix_backend: str | None = None) -> KVManager:
        """重置所有 rank 的 KV 池后再重建本地页表。"""
        if prefix_backend is not None:
            self.config.prefix_backend = prefix_backend
        self.collective_rpc("reset_kv", prefix_backend=prefix_backend)
        self.worker.reset_kv(prefix_backend)
        self.num_blocks = self.worker.get_kv_cache_size()
        self.kv = self._kv_manager(self.num_blocks)
        return self.kv

    def collective_rpc(self, op: str, **payload) -> object:
        """广播给其他 rank。本地 worker 由调用方单独执行。"""
        cmd = ControlCommand(
            op=op,
            sched=payload.get("sched"),
            prefix_backend=payload.get("prefix_backend"),
        )
        self._channel.broadcast(self._enc.encode(cmd), src=0)
        return None

    def run(self, sched: ScheduledBatch) -> tuple[int, int]:
        """执行一次前向，返回 prefill 和 decode 的采样数量。"""
        wire = sched.to_wire()

        self.collective_rpc("execute", sched=wire)

        try:
            counts = self.worker.execute_model(wire)
        except BaseException:
            self._healthy = False
            raise

        if self.sampler_rank == 0:
            assert counts is not None
            return counts

        # PP 的采样结果在末段，接收顺序必须和 worker_loop 的两次发送一致。
        n_p, n_d = self._dec_counts.decode(self._channel.recv(self.sampler_rank))
        return n_p, n_d

    def read_samples(self, n_p: int, n_d: int) -> tuple[list[int], list[int]]:
        """按 prefill、decode 的顺序返回采样 ID。"""
        if self.sampler_rank == 0:
            return self.worker.read_samples(n_p, n_d)
        p_ids, d_ids = self._dec_sample.decode(self._channel.recv(self.sampler_rank))
        return p_ids, d_ids

    def shutdown(self) -> None:
        """广播 shutdown 命令，通知所有子进程退出命令循环。"""
        self.collective_rpc("shutdown")

    def destroy(self) -> None:
        """只关闭当前执行器启动的进程，外部 worker 由调用方释放。"""
        if self._owns_workers:
            if self._healthy and all(p.is_alive() for p in self._procs):
                try:
                    self.shutdown()
                except Exception:
                    pass
            # 先让 rank 0 参与通信组清理，再等待子进程退出，避免互相等待。
            try:
                self.worker.destroy_environment()
            finally:
                _terminate_procs(self._procs)
            if self.config.rendezvous_file:
                try:
                    os.unlink(self.config.rendezvous_file)
                except FileNotFoundError:
                    pass
        self.kv = None


def create_executor(
    config: EngineConfig,
    device: torch.device,
    dtype: torch.dtype,
    *,
    rank0_worker: Worker | None = None,
) -> Executor:
    """按 TP 和 PP 规模选择执行器，DP 副本由客户端管理。"""
    if config.tp_size == 1 and config.pp_size == 1:
        return UniprocExecutor(config, device, dtype)
    return MultiprocExecutor(config, device, dtype, worker=rank0_worker)
