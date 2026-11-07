# Q128 softmax 概率写回实测

2026-11-06，AC922 物理 GPU4。Nsight Compute 2024.1.1 对生产 Q-resident 二进制 `cc9a214b…cff3` 和独立候选 `27837240…573a` 采集 SourceCounters。两者使用相同 Ref768 首层真实 Q/K/V，Q4096、K44860、H56、D128。以 SASS PC 对照原二进制的寄存器活跃区间。没有替换生产文件。

原核完整 K128 路径的 32 个概率写回 `STS` 各有 5,031,936 次额外 shared wavefront，合计 161,021,952，占全核 230,911,280 的 69.73%。该打包和写回 PC 区间占 94,150/147,266 个 MIO throttle 采样。QK HMMA 及其操作数准备的静态活跃寄存器峰值为 228，概率打包和写回区间为 183。行最大值共享原子更新也有冲突，历史行最大值聚合在相同几何下已测到退化。

候选只改 P 的写入次序。lane 位 2 为 1 的线程先写行对中 r+2 的概率，再写 r 的概率。CPU 枚举核对 16,384 个 FP16 元素的位址与覆盖范围。原地址、FP16 舍入、FP32 行最大值和行和、PV 布局、Q128/K128 与 K/V 复用均保持。两版本的 `fmha.h` 和 `prefetch_mma.h` 字节一致。

| 同输入口径 | 生产原核 | 概率写回重排 |
|---|---:|---:|
| 真实首层中位数，CUDA event | 1,568.752 ms | 1,578.497 ms（+0.62%） |
| 真实完整窗中位数，CUDA event | 89.490 ms | 91.038 ms（+1.73%） |
| 同一 Nsight 窗口核时长 | 86.321 ms | 87.786 ms |
| 概率写回额外 shared wavefront | 161,021,952 | 0 |
| 全核额外 shared wavefront | 230,911,280 | 69,889,328 |
| MIO throttle 占活跃 warp 周期 | 4.17% | 3.85% |
| HMMA 活跃占比 | 50.46% | 49.58% |
| 寄存器每线程 | 236 | 233 |

候选为 256 线程、84,992 B 动态共享内存、0 spill。完整窗、Q3900 尾窗及 Q130/K135 边界的输出逐位一致。真实首层每臂预热一次，计时序列 ABBA + BAAB，全部 10 次整层 SHA-256 相同，每次 11 个 Attention 窗口、零回退。试验在首次 Euler 更新前结束，采样参数、精度和 LoRA 与生产相同。候选通过数值门、未通过速度门。GPU4 清理后 0 MiB，生产配置与核的摘要读回一致。

- [按 PC 汇总的计数器](profile-comparison.json) · [原核 Nsight 报告](production-profile/report.ncu-rep) · [候选 Nsight 报告](candidate-profile/report.ncu-rep)
- [首层逐样本与输出摘要](runs/h3-q128-softmax-20261106T115923/q128-layer.json) · [窗口配对](screen.json)
- [候选写回源码](sources/default_fmha.h) · [地址枚举](layout.json)
