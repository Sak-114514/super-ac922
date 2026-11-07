# Q128 QK 寄存器活跃区间与固定分组验收

2026-11-06，AC922 物理 GPU4。原核为生产 Q-resident `cc9a214b…cff3`。沿用前一次同输入的原核 Nsight 报告，对独立候选 `484caa3b…9824` 重新采集 SourceCounters。真实 Q/K/V 为 Ref768 首层保存的 Q4096、K44860、H56、D128 窗口。

原核 PC `0x3b40` 的 228 个活跃 GPR 中，R4–R67 为当前 QK 的 64 个 FP32 分数累加器，R68–R131 为跨 K 块保留的 64 个 FP32 输出累加器。剩余 100 个含双缓冲 Q/K 操作数、等待写入共享区的 K 片段、指针、索引和循环状态。双缓冲的源数据类型对应 8 个 Q 与 16 个 K 的 32 位寄存器位置。编译器另有重排及暂存寄存器。原核在 Q 的共享读取与半片选择附近有显著的短记分牌采样。

独立版本在 QK 内给 Q 的 Volta warp iterator 提供已展开的 k-group。原先 Q 迭代器递增自己的计数并在读取后动态选择 64 位半片。固定分组让编译器折叠这些选择。保持 Q128/K128、原 Q/K 双缓冲、共享布局、全局 K staging、PV、softmax、HMMA 顺序与精度。没有修改 P writer。

| 同输入结果 | 原核 | 固定 Q 分组 |
|---|---:|---:|
| 首层中位数，CUDA event | 1,570.94 ms | 1,531.91 ms（−2.48%） |
| 完整窗中位数，CUDA event | 88.59 ms | 87.27 ms |
| 尾窗中位数，CUDA event | 86.14 ms | 83.84 ms |
| Nsight 单窗耗时 | 86.321 ms | 83.229 ms |
| QK 静态 HMMA 位置 | 256 | 256 |
| QK 静态 SEL 位置 | 29 | 3 |
| QK 活跃寄存器峰值 | 228 | 227 |
| 每线程分配寄存器 | 236 | 234 |
| HMMA 活跃占比 | 50.46% | 51.75% |
| 全核短记分牌停顿占比 | 5.78% | 9.71% |

没有 spill。共用 256 线程、84,992 B 动态共享内存。结果支持供数指令变少且整层变快。短记分牌占比和可发射 warp 计数显示等数据的停顿没有减少。首层两臂各预热一次，再按 ABBA + BAAB 比较。全部 10 次输出摘要相同，每次均实际执行 11 个 Attention 窗口。候选最慢的计时样本仍快于原核最快的样本。运行停在首次 Euler 更新前。

生产配置已启用，范围为 `larry-ref768` 下 K44860、Q4096 或 Q3900、Q128/K128 的现有 H56 路径。原核二进制原位保留。守卫内的发布预览分别验证候选命中与其他窗口回退，两个输出都逐位一致。保留步数、精度和 LoRA。服务沿用此前的停止状态。GPU4 复查 0 MiB。

- [首层逐样本](runs/h3-qk-lifetime-20261106T121545/qk-layer.json)
- [QK 寄存器与指令对照](qk-profile-comparison.json) · [候选 Nsight 原始报告](candidate-profile/report.ncu-rep)
- [生产切换回执](promotion/enable.json) · [选择与回退预览](promotion/preview-result.json)

在 AC922 的 H3 API 与 GPU 工作进程空闲时，可恢复此前三份生产元数据：

```sh
python3 -B /home/debian/research/h3-service/trials/h3-attn-qk-lifetime-20261106/promotion/deploy.py rollback
```

## CPU 参与的可行性

本机有 44 个物理 POWER9 核和 176 个 SMT 线程。GPU4 亲和 NUMA 8，两条各 25 GB/s 的 NVLink 接 CPU，另四条接同侧两张 V100。NUMA 0 和 8 合计约 32 GiB 主机 DDR。GPU 的 NUMA 内存与这份 DDR 分开计算。

Strata 将不在 GPU 缓存里的稀疏 MoE 专家留在主机内存，由 CPU 算 miss 专家，与 GPU 算 hit 专家重叠。其 AC922 作者在两卡窗口测到 35.7→32.5 ms，四卡每层落到 CPU 的专家很少，收益消失。H3 实测 QK/PV 和 FC1/FC2 都走稠密计算。没有这样的按请求可独立分派的专家。 [Strata AC922 实测与配置](https://github.com/eelgaev/Strata-AC922/blob/ac922/docs/IBM_AC922.md)

同一 H3 Attention 窗口的 QK 加 PV 约 5.268 TFLOP，原核 Nsight 为 86.3 ms。按 44 核、3.8 GHz、每核每周期 16 FP32 FLOP 估算，CPU 理论峰值约 2.68 TFLOP/s。即使达到峰值，整窗仅矩阵运算约 1.97 秒。完整 Q/K/V 为 1.345 GB，FP16 返回值为 58.7 MB，以 GPU4 的单向名义 50 GB/s 计算，来回搬运理想约 28.1 ms。分头并行且忽略通信和等待的模型里，时延理想缩短约 4.2%。这些是计算边界，CPU Attention 未做性能实测，CPU 归约亦须另外验证逐位行为。 [POWER9 处理器手册](https://openpowerfoundation.org/resources/ibmpower9usermanual/) · [IBM AC922 技术资料](https://www.redbooks.ibm.com/abstracts/redp5494.html)

更直接的 CPU 并行机会是把已由 CPU 执行的 x264、封装与落盘移出 GPU2 的串行工作段，给后续任务的 GPU 解码让出空档。可按物理 NUMA 划线程池并保持现有编码参数。此前 124 帧回放中，GPU YUV 路径的送帧加 x264 为约 1.82 秒。收益目标是多请求吞吐。另可异步准备下一请求的素材和条件，或对确有传输等待的路径试 NUMA 本地 pinned 双缓冲。保留 GPU 常驻权重。 [GPU YUV 组件实测](../vae-component-replay-20261106/RESULT.md)
