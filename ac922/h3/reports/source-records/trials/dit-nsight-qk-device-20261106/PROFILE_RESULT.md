# DiT 的 V100 算子计数器

2026-11-06 CST，物理 GPU4，AC922 V100-SXM2-16GB。用 Nsight Compute 2024.1.1 在原守卫内采集三个 NVTX 算子。时钟与缓存控制为 `none`，每核三次硬件事件回放。基准 Attention 是生产 Q-resident SHA `cc9a214b…cff3`。输入使用生产尺寸与布局、合成操作数。FC1/FC2 调用现有 `torch.mm` 的 FP16 操作数、FP32 输出路径。

| 算子 | 尺寸 | Nsight 核时长 | HBM 峰值占比 | L2 请求命中 | HMMA 活跃占比 | 每调度器可发射 warp |
|---|---|---:|---:|---:|---:|---:|
| Attention | Q4096×K44860，H56、D128 | 90.405 ms | 9.74% | 87.76% | 50.43% | 0.85 |
| FC1 | 1024×5376 → 28672 | 3.487 ms | 19.81% | 93.75% | 83.40% | 0.84 |
| FC2 | 1024×14336 → 5376 | 1.894 ms | 26.20% | 92.37% | 76.35% | 0.78 |

Attention 的实际 DRAM 读写约 8.01 GB，约 88.61 GB/s。启动回执为 236 寄存器每线程、84,992 B 动态共享内存，每 SM 由这两项限制为一块。长 scoreboard 停顿占 2.08%。这组数据支持优先查片上供数、同步和可发射 warp，HBM 带宽有明显余量。FC1/FC2 的 DRAM 读写约 177/234 GB/s，两者的 HMMA 已较忙，实际 kernel 均为 Volta CUTLASS s884 GEMM。FC2 启动网格为 `(64, 6, 4)`。

这是代表性单窗和投影块的计数器，整层和整片的时间来自独立非 profiler 记录。该轮覆盖生产算子尺寸，Q4 解码、折叠及真实 activation 数值由另行首层回放验证。

- [计数器摘要](profile_release/evidence/metrics-summary.json)
- [Nsight 原始报告](profile_release/evidence/report.ncu-rep)
- [守卫回执](profile_release/evidence/guard/guard-result.json)
