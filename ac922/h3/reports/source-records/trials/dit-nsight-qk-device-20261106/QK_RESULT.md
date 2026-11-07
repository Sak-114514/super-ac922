# Q/K 直写的首层对照

在 AC922 GPU4 复用验收过的 768×1344、124 帧、四图、六步 Ref768 请求。实际装载原 Q4 底模和 Larry v4-600 EMA，通过生产绑定保留 Q-resident、pair2 和 FP16 投影。截取第一次去噪的第一层，恢复同一份 `44860×5376` 输入后执行 ABBA。每一臂完成 11 个 FP16 投影窗。候选每次执行 88 次 Q/K 直写。

| 首层 ABBA | 生产基准 | Q/K 直写 | 守卫 |
|---|---:|---:|---|
| 第一轮 | 1579.715 ms | 1550.994 ms | 退出时记录无主显存 |
| 修正私有释放顺序 | 1562.896 ms | 1565.573 ms | PASS |

两轮均核对首个 1024 行块与 828 行尾块的 Q/K FP16 位型，差异为零。12 次整层输出的 SHA-256 一致。第一轮测量完成后，CUDA 进程已退出而 NVML 仍有一个 11,824 MiB 读数，下一次设备快照回到 0 MiB。复测先在原进程内释放权重引用，再退出。守卫通过，ECC 为零，进程退出后 0 MiB。

复测未复现首轮约 1.82% 的缩短，因此保留候选、维持现行默认。计时范围为首层，切换发生于 Euler 更新之前。结果没有测量六步 RoPE 表复用或整片耗时。

- [第一轮数值和时间](qk/evidence/qk-direct-layer-20261106T093504/qk-layer.json)
- [第一轮守卫异常](qk/evidence/qk-direct-layer-20261106T093504/guard/guard-result.json)
- [复测数值和时间](qk/evidence/qk-direct-layer-20261106T093902/qk-layer.json)
- [复测守卫回执](qk/evidence/qk-direct-layer-20261106T093902/guard/guard-result.json)
