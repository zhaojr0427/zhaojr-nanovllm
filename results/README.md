# Qwen3-8B 推理记录

本次重跑的单卡环境为 RTX 5090，驱动 580.119.02，PyTorch 2.11.0+cu128，Transformers 4.57.6。v3、v4 使用 FlashInfer 0.6.13 和 Triton 3.6.0。未开启 torch.compile。

## 单卡测量

[基准程序](../bench.py) 将固定英文片段分词后重复并截取到指定长度。不同批内请求带不同编号。每组预热 2 次、计时 5 次，固定贪心解码，关闭跨请求前缀复用。19 组共 95 条计时记录，每条请求实际生成 32 个 token。同一输入和批量下，参与比较的版本在这些样本上的输出 ID 一致。重复片段适合控制长度，不能据此评价对话质量。

计时从提交已分词的请求开始，到全部输出 ID 就绪为止。起止及首 token 处同步 CUDA，不计权重加载、预热、建图和文本解码。批量首 token 时间取所有请求都产生首个 token 的时刻。总吞吐按整批生成数除以总耗时计算，含 prefill。表中延迟和吞吐取中位数，显存取各轮 PyTorch 已分配显存的最大值，包含模型和 KV 池。各版本的 KV 池大小不同。

| 版本 | 输入长度 | 批量 | 次数 | 首 token (ms) | 总吞吐 (token/s) | 峰值 (GiB) |
|:---|---:|---:|---:|---:|---:|---:|
| v0 | 32 | 1 | 5 | 30.68 | 32.51 | 15.63 |
| v0 | 512 | 1 | 5 | 60.74 | 13.64 | 15.69 |
| v1 | 32 | 1 | 5 | 33.97 | 31.14 | 15.90 |
| v1 | 512 | 1 | 5 | 65.13 | 30.10 | 15.96 |
| v2 | 32 | 1 | 5 | 30.41 | 29.64 | 16.75 |
| v2 | 512 | 1 | 5 | 60.76 | 28.80 | 16.81 |
| v2 | 512 | 4 | 5 | 242.47 | 72.58 | 16.81 |
| v3 | 32 | 1 | 5 | 21.19 | 58.08 | 17.10 |
| v3 | 512 | 1 | 5 | 45.56 | 55.42 | 17.15 |
| v3 | 512 | 4 | 5 | 150.48 | 177.12 | 17.30 |
| v3 + CG | 32 | 1 | 5 | 22.21 | 95.27 | 17.16 |
| v3 + CG | 512 | 1 | 5 | 45.89 | 81.35 | 17.20 |
| v3 + CG | 512 | 4 | 5 | 150.96 | 246.43 | 17.36 |
| v4 | 32 | 1 | 5 | 28.14 | 46.05 | 17.10 |
| v4 | 512 | 1 | 5 | 46.03 | 54.21 | 17.15 |
| v4 | 512 | 4 | 5 | 151.15 | 165.70 | 17.30 |
| v4 + CG | 32 | 1 | 5 | 22.79 | 95.45 | 17.16 |
| v4 + CG | 512 | 1 | 5 | 46.17 | 81.98 | 17.20 |
| v4 + CG | 512 | 4 | 5 | 151.40 | 246.11 | 17.36 |

v4 在 512 输入、批量 4 时，开启 CG 后总吞吐由 165.70 提升到 246.11 token/s，约提高 48.5%。首 token 时间分别为 151.15 和 151.40 ms。这里捕获的是 decode，首 token 仍经过 prefill。v3 与 v4 开图后的差距很小，5 次测量不足以判断哪一版长期更快。

## 复查与复现

```bash
# 在仓库根目录重算表格，不需要 GPU
python summarize.py results/5090-8b
# 单独跑一组版本，使用新路径保存日志
python bench.py v4 --cg --model ~/models/Qwen3-8B --output results/new/v4-cg.jsonl
```

本机外部 FlashAttention 扩展在 5090 上报过 `no kernel image is available`。最终采用 PyTorch varlen prefill 和 Triton paged decode。带前缀的 prefill 会先按页表收集有效 KV，存在主机同步开销。这部分没有纳入关闭前缀复用的吞吐实验。

## v4 多卡检查

另用两张 RTX 4090，启用外部 FlashAttention。固定 32 个输入 token、16 个输出 token，单卡、TP=2 和 PP=2 的[逐 token 结果](parallel-8b.jsonl)相同。DP=2 另用 4 条相同请求检查副本输出，[测试通过](dp-8b.txt)。这些检查没有测量多卡加速比。

```bash
unset FLASHINFER_CUDA_ARCH_LIST
export CUDA_VISIBLE_DEVICES=1,2  # 按实际设备调整
export NCCL_P2P_DISABLE=1 GLOO_SOCKET_IFNAME=lo NCCL_SOCKET_IFNAME=lo
python v4/test/check_parallel.py --output results/parallel-new.jsonl
python v4/test/test_dp.py --dp 2 --n-reqs 4
```
