# POWER9 NumPy 单头 Attention 分段计时

单头 CPU 参考复用 H3 Ref768 第 0 层真实 `Q4096/K44860/H56/D128` 捕获，在 CPU 节点 8、22 个物理 POWER9 核上运行。NumPy/OpenBLAS warmup 一次后计两次，每次按同一行 K128 在线 softmax 顺序执行。head 提取时间另记，CUDA 在环境中隐藏。

| 阶段 | 热运行中位耗时 | 占分段合计 |
|---|---:|---:|
| Q/K/V FP16 转 FP32 | 0.035 s | 0.65% |
| QK matmul 与 scale | 0.234 s | 4.34% |
| online max、exp2、行和 | 1.596 s | 29.64% |
| 概率 F32→FP16→F32 | 3.182 s | 59.10% |
| PV matmul | 0.187 s | 3.46% |
| 输出 rescale、累加 | 0.149 s | 2.76% |
| 最终归一化、输出 FP16 | 0.003 s | 0.06% |
| **分段合计** | **5.384 s** | **100%** |

两次分段总耗时为 5.372 s 与 5.397 s。CPU 输出两个 run 的 SHA 相同。对 GPU head 的 524,288 个 FP16 值，有 277,913 个位型不同，最大绝对误差 2.44e-4，RMSE 9.81e-6。

CPU profile 与此前完整 head 5.40 s 同量级。主要时间在小 K128 块的 online softmax 和 FP32 概率两次格式转换，QK 与 PV 矩阵乘合计不足 8%。此结果量的是 NumPy/OpenBLAS 数学参考，未测专门编写的 POWER9 VSX C++ 内核。数值结果也不是 Volta HMMA 的逐位模拟。

- [完整分段与数值回执](q128-profile.json)
- [计时脚本](profile_stages.py) · [原 CPU NumPy 参考副本](cpu_head_reference.py)
