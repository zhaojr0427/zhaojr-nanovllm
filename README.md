# zhaojr-nanovllm

一个围绕 Qwen3 推理的复现与实验项目。用同一份 8B 权重比较逐步重算、分页 KV 缓存、连续组批和 CUDA Graph，再用两张卡检查并行结果。

代码基于 [dzyy-team/dzyy-vllm 的 v0–v4](https://github.com/dzyy-team/dzyy-vllm/tree/98d456286c202922bba32f690424d918708333c7) 及其本地工作区。这里保留了分阶段的引擎和测试，新增 5090 注意力适配、跨版本基准和缓存回归用例。原仓库该快照未见项目级 LICENSE，本仓库没有为上游代码另行指定许可证。

## 先看一个结果

在 RTX 5090 上，单请求输入 32 个 token 时，v1 比 v0 略慢。把输入拉到 512 个 token，v1 的吞吐从同条件下 v0 的 13.64 提高到 **30.10 token/s**。v1 每步要从页池取回历史 KV。短输入下，这些操作的开销可能抵消省下的计算。可以从 [缓存读取](v1/src/pagedattention/store.py) 开始排查。

以下是 Qwen3-8B BF16、每条生成 32 个 token、每组 5 次的总吞吐中位数。CG 表示仅对 decode 使用 CUDA Graph。

| 版本 | 32 输入，单请求 | 512 输入，单请求 | 512 输入，4 请求 |
|:---|---:|---:|---:|
| v0 | 32.51 | 13.64 | — |
| v1 | 31.14 | 30.10 | — |
| v2 | 29.64 | 28.80 | 72.58 |
| v3 | 58.08 | 55.42 | 177.12 |
| v3 + CG | 95.27 | 81.35 | 246.43 |
| v4 | 46.05 | 54.21 | 165.70 |
| v4 + CG | 95.45 | 81.98 | 246.11 |

[完整记录和测量方法](results/README.md) · [逐次日志](results/5090-8b/) · [双卡输出对照](results/parallel-8b.jsonl)

## 运行

实测环境为 Linux、Python 3.12、PyTorch 2.11.0+cu128。模型目录需要配置、分词器、索引和完整的 safetensors 分片。可用本地路径，也可用短名从 `~/models` 或 `~/huggingface` 查找。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
export MODEL="$HOME/models/Qwen3-8B"
# 本地尚无权重时再下载
# hf download Qwen/Qwen3-8B --local-dir "$MODEL"
python v1/run.py --model "$MODEL" --prompt "The capital of France is" --max-new-tokens 24
```

v3、v4 还需要 FlashInfer、Triton 和匹配的 CUDA 工具链。这里的 5090 使用 PyTorch 变长注意力和 [Triton 分页解码](utils/paged_attention.py)。其他架构默认调用外部 FlashAttention，4090 实测使用与上述 PyTorch 匹配的 flash-attn 2.8.3.post1。

```bash
python -m pip install flashinfer-python==0.6.13 flashinfer-cubin==0.6.13
# 以下环境变量对应本次 RTX 5090 + CUDA Toolkit 12.8 环境
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export FLASHINFER_CUDA_ARCH_LIST=12.0a
export MAX_JOBS=4 OMP_NUM_THREADS=4
python v4/run.py --model "$MODEL" --cg --prompt "The capital of France is" --max-new-tokens 24
python -m pytest -q
bash run_bench.sh "$MODEL"
```

多卡机器先用 `CUDA_VISIBLE_DEVICES` 选择目标卡。切换到 4090 时要取消上面的架构覆盖。首次运行可能需要编译算子。基准每次创建新的结果目录，旧记录不会被覆盖。

## 代码入口

| 版本 | 关注的问题 | 建议先读 |
|:---|:---|:---|
| v0 | 不存 KV 时每步重算了什么 | [生成循环](v0/src/engine.py) |
| v1 | 哪些页能复用，哪些页可以回收 | [KV 管理](v1/src/kv/manager.py) |
| v2 | 如何在已有请求解码时插入新请求 | [调度器](v2/src/engine/scheduler.py) |
| v3 | 哪些张量要固定地址才能重放 | [CUDA Graph](v3/src/compute/cuda_graph.py) |
| v4 | 单卡与 TP、PP 怎样共用执行接口 | [执行器](v4/src/control/executor.py) |
| v5 | 异步请求、取消和流式响应 | [计划](v5/README.md) |

## 回归检查

- **长度和采样**。v1 在 prefill 后已产生第一个 token，decode 最多再跑 `max_new_tokens - 1` 步。测试覆盖预算 0、1、2、6，以及 top-p 和 top-k 在两阶段的传递。
- **缓存边界**。采样出一个 token 后还没计算它的 KV。只发布实际写满的页，同时检查短前缀命中、页驱逐和部分 prefill。见 [v1 用例](tests/test_cache.py) 和 [v2 用例](tests/test_v2.py)。
- **设备适配**。5090 路径用 PyTorch SDPA 作对照，检查跨页、分组查询、非等长输入和补齐空行。见 [数值用例](tests/test_attention.py)。
