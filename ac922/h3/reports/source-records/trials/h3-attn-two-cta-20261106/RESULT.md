# H3 Attention 双块驻留实测

2026-11-06，AC922 物理 GPU4。生产基线为 Q-resident `cc9a214b…cff3`。私有实验用同一份四图 Ref768、124 帧、六步请求和权重，只执行首次 Euler 更新前的第 0 层。每臂预热一次，随后以 ABCCBA 记录 CUDA event。真实 Q/K/V 在 B 的预热中保存，该轮从计时中排除。三路每次均调用 11 个 Attention 窗口，原始 FP32 层输出 SHA-256 均为 `12f2880bacfb58a3790c32e754574629220279ecf2ffeb59b78b3ecc6c5b2fa7`。

| 口径 | 生产原核 | 64 行双块 | 64 行双块＋K/V 接力 |
|---|---:|---:|---:|
| 完整首层中位数（CUDA event） | 1565.43 ms | 1626.72 ms | 1739.95 ms |
| Nsight，同一真实 4096×44860 窗口 | 87.31 ms | 92.29 ms | 107.22 ms |
| 每块线程数 | 256 | 128 | 128 |
| 寄存器每线程 | 236 | 252 | 255 |
| 动态共享内存每块 | 83 KiB | 48 KiB | 48 KiB |
| 实测活跃块每 SM | 1.00 | 2.00 | 2.00 |
| 活跃 warp 占峰值 | 12.50% | 12.50% | 12.48% |
| 每调度器可发射 warp | 0.85 | 0.83 | 0.71 |
| HMMA 活跃 | 50.42% | 48.85% | 42.39% |
| DRAM 读取 | 7.41 GB | 11.88 GB | 21.02 GB |
| 长记分牌等待占活跃 warp 周期 | 2.06% | 3.02% | 12.09% |

双块版把查询从每块 128 行减到 64 行，让 softmax 暂存与 V 分时复用。每块未计分配粒度的寄存器数从 60,416 减到 32,256，共享内存减少 42%。活跃块翻倍时，每块 warp 从 8 个减至 4 个。更窄的块让更多查询块重复遍历 K/V。GPU 在该窗的 HBM 吞吐峰值占比依次为 9.29%、13.70%、21.71%。

接力版在当前 PV 的最后一段 HMMA 发射下一块 K/V 的首个 32 元素计算片段，并在共享内存腾出后交给下一轮。反汇编中，下一块 V 和 K 的首条 LDG 到首条 STS 之间分别有 96、128 个静态 HMMA 指令位置。该距离用于确认指令交错。编译使用 255 寄存器、88 字节本地栈帧并报告 spill。Nsight 计数和整层时间均显示回退。[SASS 对照](v3/build/ac922-sm70/disassembly/lookahead-instruction-windows.json)

逐位门通过，速度门失败，生产沿用原 Q-resident。守卫核对 GPU4 原 UUID/BDF、300 W、温度、显存和 ECC；结束后显存读回 0 MiB，安全监控 active。范围止于一个真实层和一个从该层截取的真实 Nsight 窗口。采样步数、精度、LoRA 沿用生产值。

- [真实首层逐样本与输出摘要](runs/two-cta-both-20261106T113525/two-cta-layer.json)
- [Nsight 原始报告](ncu-real-window/report.ncu-rep) · [计数器摘要](ncu-real-window/metrics-summary.json)
- [首层守卫](runs/two-cta-both-20261106T113525/guard/guard-result.json) · [Nsight 守卫](ncu-real-window/guard/guard-result.json)
- [寄存器接力试验](screen.json) · [共享区接力试验](v2/screen.json) · [顺序接力试验](v3/screen.json)

初次 CPU 预检的源码列表指向 v1。实机加载的 v3 二进制摘要由 v3 构建回执固定。补充预检按该回执重新校验 v3 源码，首次运行的源码快照和回执保留。
