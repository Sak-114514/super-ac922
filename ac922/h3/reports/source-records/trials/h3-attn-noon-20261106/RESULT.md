# H3 Attention 本机进展

本轮以四图 768×1344、124 帧、六步、44,860 token、H56/D128 的已验收运行作口径。采样墙钟 497.628 秒，Attention CUDA event 累计 300.801 秒。试验只在 Mac 和本机 ARM64 Linux 容器编译及做 CPU 对照。原生产源码包、LoRA、采样步数和数值口径沿用原版。 [采样实测](<LOCAL_SOURCE>/trials/combined-qresident-pair2-runner-20261105/evidence/combined-v3-gpu4-20261105T072721/RESULT.md)

## 优先候选

`q192-loop` 在一个 384 线程块内用 12 个 warp，每个 warp 负责 16 行查询。每个 warp 完成 QK、online softmax 和 PV，FP32 行最大值及行和保持原两路 64 键分组。概率在求和后按原 FP16 舍入打包，通过同 warp 的 XOR2、XOR4 交接给 PV。PV 按 16 个键为一段循环，仍按原 K4 顺序累加 FP32 输出。

当前固定用例有十个 Q4096 窗口及一个 Q3900 尾窗。按 128 行切分，每头需要 351 个块。按 192 行切分，每头需要 241 个块。每层的 K/V 逻辑读取从 451.47 GB 降到 309.98 GB，减少 31.34%。有效查询 warp 数和输出覆盖一致。缓存命中、屏障等待、实际 HBM 流量及墙钟改善需设备验证。 [逻辑字节账](ptx-resources.json)

五个存档服务长度的同窗口 K/V 逻辑读取降幅均为 31.06%–31.37%。旧 Q-resident 的 236 寄存器按 warp 粒度上取到 240，256 线程合计 61,440 个。新 Q192 为 168×384，合计 64,512 个。两个共享内存申请都只允许每个 SM 同时放一个此类块，单块理论就绪的 warp 数从 8 到 12。实际就绪 warp、命中率和 SM 利用率还要设备计数器。 [五形状账本](window-alignment.json) · [原 Q-resident 资源](../h3-attn-currentv-overlap-20261105/README.md) · [NVIDIA 寄存器分配说明](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-best-practices-guide/index.html#calculating-occupancy)

| 编译变体 | 每块 Q 行 | 动态共享内存 | 实际寄存器/线程 | 实际 spill 写/读 | SASS 段大小 |
|---|---:|---:|---:|---:|---:|
| `q128` | 128 | 64 KiB | 228 | 0/0 B | 76,928 B |
| `q128-loop` | 128 | 64 KiB | 213 | 0/0 B | 50,176 B |
| `q128-qk8` | 128 | 64 KiB | 218 | 0/0 B | 47,104 B |
| `q192` 未提前打包 | 192 | 80 KiB | 168 | 68/96 B | 79,232 B |
| `q192-packed` | 192 | 80 KiB | 168 | 0/0 B | 72,832 B |
| `q192-loop` | 192 | 80 KiB | 168 | 0/0 B | 49,664 B |
| `q192-loop-range` | 192 | 80 KiB | 168 | 0/0 B | 53,888 B |
| `q192-loop-prefetch` | 192 | 80 KiB | 168 | 0/0 B | 49,792 B |
| `q192-projection-half` | 192 | 80 KiB | 168 | 0/0 B | 52,736 B |

物理数据来自 CUDA 12.4.131 `ptxas` 及 12.4.127 `nvdisasm`。初版宽块在热循环确有局部内存指令。V 改成按 16 通道分段的共享内存布局，使每个 lane 的读取地址使用一个基址和常量偏移。提前打包 P16 后，宽块清除了 spill。短循环把 192 行版机器码缩小约 31.8%，SASS 中也逐条核查了 LDL、STL、HMMA、同步及预取。Volta 的实际寄存器分配还受每 warp 分配粒度影响。 [二进制资源](ptxas/sass-noon-resources.json) · [NVIDIA Volta 资源说明](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-c-best-practices-guide/index.html#calculating-occupancy)

## 其他改动与筛除

- **指数范围门。** 真实三头捕获的 CPU FP32 分数模型中，6,793,344 个有效指数参数均在正常快路径范围，最小约 −46.73。实际快路径在局部最小分数减本行最大分数小于 −126 时保留原兼容分支。补位原始零分数可把最小值再降低，因此只会多用兼容分支。源码口径另验正分数尾块、极负尾块和门槛相邻 ULP，全部指数位型相同。快分支的效率须同窗对照。 [范围门报告](order_audit/EXP2_GATE_REVIEW.md) · [源码口径回执](range-guard-source.json)
- **K-only 预取。** 从下一块每条有效 K 行发两条 L2 hint。`nvdisasm` 确认最终二进制含两处 `CCTL.E.PF2`，保持零 spill。与同一短循环版本配对。 [SASS 回执](ptxas/sass-noon-resources.json)
- **K8 读取。** 两次 K4 仍按原顺序执行，共享内存单次加载 8 个 FP16。CPU 检查了 40,960 个 packed word，拆回的 K4 字节一致。128 行版零 spill，可以和 `q128-loop` 单独比较。192 行版有一处热循环 LDL，保留为观察项。 [K8 CPU 地址回执](qk8-cpu.json)
- **输出投影。** 独立的 FP16 ×128 原位转换核实际为 8 个寄存器、零 spill。另有融合入最终写回的编译版。它仍执行原始 FP16 舍入，再 FP32 ×128，最后舍入到投影 FP16。历史输出的 5,376 个值和 190,458 个 FP32 边界值对照通过。省掉首次舍入会改变 6,144 个边界结果。此接口仅供预折叠 Q4 投影，单独保留。 [独立转换报告](alternative_audit/FP16_ATTENTION_OUTPUT_STAGING.md) · [融合舍入回执](projection-half-cpu.json)
- **全零 PV 组。** 三头捕获共有 106,200 个含有效键的 Q16×K4 组，631 个组在 CPU 的 P16 模型中全零，约 0.594%，集中在 head55。加入投票和分支的收益空间有限，现行候选继续做完整 PV。 [K4 统计](pv-zero-screen.json)

## 正确性范围

用归档 CuTe 表逐项校验了 2,048 个 C 输出和 4,096 个 P 操作数槽，另用整数或二进制有理数检查 20,480 个 MMA 输出坐标。CPU 两路在线模型共享同一个 QK 数值来源和指数模型，独立实现旧两组求和及新的 warp 归约。7 组构造和 9 组历史真实查询窗口的行状态、P16 与最终 FP16 逐位一致，含 5,897 键尾块。主机 NumPy 无法证明设备 HMMA 累加和 MUFU 指数逐位一致。初版矩阵夹具曾出现索引维度错误及 BLAS 正负零差异，修正后使用整数检查操作数布局，在线 FP32 模型仍要求逐位相同。 [数值回执](cpu-layout-math-v4.json) · [独立顺序审查](order_audit/ORDER_CONTRACT.md)

把 CPU 模型与更早的 1Cat bridge 保存的 42 条 GPU 输出向量对照，行相对 L2 中位数约 0.0181%，5,376 个 FP16 元素中 4,907 个逐位相同，25 个超过 1 ULP。这个校准量化了 host 指数和矩阵乘模拟的差距。正式精确性检查使用同一设备上的原 Q-resident 和新 cubin，不用 CPU 输出作为逐位设备基准。 [历史输出复核](historical-output-replay.json) · [主候选独立源码复核](order_audit/FINAL_SOURCE_REVIEW.md)

## 复核入口

现有 GPU2 受控组件 runner 的源摘要已固定。`guarded_abba.py` 默认只输出计划，设备路径要求原 guardian、executor、UUID、BDF 和过程组信息。正式对照仅选 4096×44860 与 3900×44860 两个窗，实际计时输出 raw FP16 与恢复 FP32 均须逐位一致。另备真实三头嵌入 H56 的正确性夹具，其他 53 头填零，其数据只用于正确性。所有正常测量臂已通过 CPU 参数 ABI、共享读写边界与物理零 spill 检查。 [对照计划](guarded-plan.json) · [ABI 回执](launch-check.json) · [共享存取边界](contract-checks.json)

以上准备的第一目标是当前 300.801 秒 Attention 时间降低 5%–10%，对应约 15–30 秒的算子时间空间。对应采样墙钟的变化依设备配对计时确定。

## 查询窗口与 192 行计算块对齐

当前 4096 行窗口与 192 行块相除会留 64 行小尾。3072 和 6144 都是 192 与原投影切片 1024 的整数倍。对五个存档服务长度枚举后，两档都保持原投影的每个 1024 行区间，减少了分窗产生的小尾块。

| 44,860 token 口径 | 每层 FA 调用 | 每头 Q 块 | 理想每 SM 一块时的波次 | 单窗与投影转换的局部缓冲 |
|---|---:|---:|---:|---:|
| 现行 Q128 / 4096 | 11 | 351 | 252 | 98 MiB |
| 新 Q192 / 4096 | 11 | 241 | 175 | 98 MiB |
| 新 Q192 / 3072 | 15 | 234 | 175 | 84 MiB |
| 新 Q192 / 6144 | 8 | 234 | 168 | 126 MiB |
| 新 Q192 / 6144，输出已经为投影 FP16 | 8 | 234 | 168 | 84 MiB |

Q3072 与 Q6144 相对 Q192/4096 再少 7 个 K/V 扫描块。Q3072 的理想波次数保持 175，较小窗口主要改善局部缓冲，启动次数上升。Q6144 的 FP16 投影融合带来的内存空间取决于实际缓冲生命周期。现行守卫单独计算整个 FA 输出窗口，选择较大窗口时仍会看到额外 28 MiB 的 FA 输出申请。仍以 Q4096 与尾窗首测，窗口改动留作后续同输入对照。 [五形状字节账](window-alignment.json)
