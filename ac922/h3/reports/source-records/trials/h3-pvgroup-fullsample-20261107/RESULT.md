完整六步采样已通过。2026-11-07，AC922 物理 GPU4，原验收四图 Ref768 输入，768×1344、124 帧、24 fps、6 步、seed 482，Larry v4-600 EMA 与当前生产精度。条件和初始状态复用已验收任务 h3-20261104T121425-dab89aa6。

| 计时范围 | 上次完整采样 | 本次 | 减少 |
| --- | ---: | ---: | ---: |
| 六步采样墙钟 | 488.488 s | 465.374 s | 23.113 s，4.732% |
| Attention 累计 CUDA event | 298.813 s | 276.098 s | 22.715 s，7.602% |

基准与本次是不同时间各一次的记录；它们之间包含 Q 和 PV 固定分组两项内核更新，不能把整段差值全部归给最后的 PV 改动。此处计时排除 4B 编码、参考图 VAE、视频/音频解码和导出。本次独立装载、采样及收尾校验的总墙钟为 515.914 秒。

六个 Euler 状态和最终打包 latent 均与原验收结果逐位一致，新核实际命中 3300/3300 次。最终 latent SHA-256 为 fa240bf6ba5aa67bafd0785010dcdf058ee6054b55b2c1674b847961bc9cb004。本次还覆盖了真实最后一个 Q3900 窗口及所有后续层、步，补齐前次只在保存的 Q 前缀上测试 Q3900 的局限。

守卫 PASS。最高 GPU 温度 56°C，最小空闲显存 731.375 MiB，守卫记录的主机 DDR 最低约 28,550 MiB。运行后六卡显存为零，模型进程为空。服务器保持开机，生产策略沿用已转正版本。

[机器可读汇总](SUMMARY.json) · [完整采样原始结果](evidence/runs/pvgroup-full-20261107T040325/RESULT.json) · [每步轨迹](evidence/runs/pvgroup-full-20261107T040325/job/sampling/step_trace.jsonl) · [模型执行与内核计数](evidence/runs/pvgroup-full-20261107T040325/job/sampling/manifest.json) · [守卫回执](evidence/runs/pvgroup-full-20261107T040325/guard/guard-result.json)

本轮源码研究仍由独立子代理在 Mac 进行，结果放在 ../h3-attn-next-20261107/。采样期间未增加服务器编译或其他 GPU 负载。
