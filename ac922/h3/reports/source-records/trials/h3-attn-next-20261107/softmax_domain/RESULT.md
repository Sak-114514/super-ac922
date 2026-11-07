# P 概率 exp2 范围实验判断

`exp2f(frag[idx] - mi_row)` 的输入对有限 Q/K 是非正数，因为 `mi` 是该行有效分数最大值。另一个 `exp2f(m_prime_id - mi_id)` 受 `m_prime_id < mi_id` 条件保护，也只接收负数。生产 SASS 的 `FSETP.GE ..., RZ` 检查出现在 `ATOMS.MAX/MIN` 行最大值实现中，不是 exp2 的正向范围检查。

NVIDIA 当前 CUDA 单精度 intrinsic 列表里没有 `__exp2f`。唯一直接替代探针是内联 PTX `ex2.approx.ftz.f32`。已核对它会改变数值：CPU host-libm 中 `exp2(-127)` 是 FP32 subnormal `5.877471754111438e-39`，FTZ 候选返回 0。当前 SASS 恰好用 `x >= -126` 分支修复这类下溢。

隔离 patch 只把 P 概率点的一个 `exp2f` 调用改为 PTX FTZ；`m_prime` rescale、精度类型和周围运算顺序均保持。Patch 可应用于固定版本源码，receipt 记录了源 SHA 和 patch SHA。它没有在本机 CUDA 工具链或设备上编译、运行。

CPU 边界 probe 检查了 `-inf`、-200、-150、-149、F32 的 -126 邻点和该端点，以及 -25、0 等指数范围。一个含 `exp2(0)=1` 的最大值及 44,859 个 `exp2(-127)` 的构造行中，host FP32 顺序和得到的分母都等于 1，低值转 FP16 也全为 0。它只是一个代表性边界例子。

本地构造行未找到分母或最终 FP16 差异，但它没有遍历 CUTLASS 的逐 lane / warp FP32 累加图，不证明全域位型相同。微小 denominator 扰动是否会在实际 reduction 中跨舍入边界，需要结合完整累加顺序或设备捕获。之前权重范数和 simplified-RoPE 的 exp2 范围扫描也不是完整运行 activation 的证书；旧 standalone exp2 probe 没有覆盖 `P16 -> PV -> output FP16` 链。

因此，这个 CPU lane 没有找到能推翻该候选边界的分母反例，但也没有证明全域逐位等价。父代理另外完成的有限 GPU 向量样本同样没有发现输出差异，应作为独立的有限样本设备证据。这个结果不能外推成任意激活、任意序列下的证明。本报告不新增 GPU 结果。
