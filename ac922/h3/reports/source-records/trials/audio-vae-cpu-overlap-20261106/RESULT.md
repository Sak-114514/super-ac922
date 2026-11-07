# H3 CPU AudioVAE 实机结果

2026-11-06，AC922。用原生产 probe 的独立副本，将后端绑定为 CPU。编译和链接沿用原冻结 GGML 库。复用 GPU 存档记录中的权重路径和 latent，核对两份输入的 SHA-256。CPU 权重文件的 SHA-256 为 `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48`。CPU worker 运行在 NUMA 8 的 22 个物理 POWER9 核上，每核一个硬件线程，内存绑定到同 NUMA 节点。CUDA 设备在进程环境中隐藏，worker 验证实际后端为 CPU。模型保持驻留，每个长度先回放一次，再计热运行。

| 存档输入 | GPU 存档解码 | CPU 热解码 | CPU 热 RPC | FP32 位型不同 | RMSE | SNR |
|---|---:|---:|---:|---:|---:|---:|
| Ref768 124 帧，207 latent | 2.567 s | 55.453 s | 55.455 s | 331,189 / 331,200 | 3.671e-5 | 66.34 dB |
| 544p 243 帧，405 latent | 4.363 s | 106.896 s | 106.899 s | 647,996 / 648,000 | 1.883e-5 | 55.17 dB |

两档均完整输出有限的原始双声道 PCM，形状分别为 `[165600,2,1,1]` 和 `[324000,2,1,1]`。每档的 CPU 热输出与本档第一遍 CPU 输出逐位一致。上表的差异以存档 GPU 原始 FP32 PCM 为参考，未做听感或 AAC 验收。

CPU 初次解码分别为 55.507 s 和 107.043 s，驻留 worker 到 READY 为 0.101 s。物理 DDR 最低可用 28,292 MiB，CPU worker 峰值 RSS 为 763,328 KiB。四次解码均完成，worker 正常退出。

并发筛查在 CPU 阶段停止。对应 GPU 存档的 LightVAE 解码及像素映射为 15.426 s 和 16.403 s，连同当时整段视频 worker RPC 和 GPU 音频解码相加也仅约 24.88 s 和 27.03 s。CPU 热音频一条分支已超过各自串行基线，并且未过逐位门。本轮未启动 GPU2 并发回放。GPU2 收尾读回 0 MiB。生产后端与服务状态保持原样。

- [CPU 热运行与波形比较回执](cpu22/result.json)
- [CPU 构建回执](build/identity.json) · [测试入口](bench_audio.py)
- [主层单 head CPU 与 GPU 参考夹具](../h3-cpu-head-20261106/PLAN.md)

复现 CPU 试验时选择新的输出目录：

```sh
cd /home/debian/research/h3-service/trials/audio-vae-cpu-overlap-20261106
CUDA_VISIBLE_DEVICES="" /home/user1/ac922-h3-lightvae-20261025/venv/bin/python -B bench_audio.py --out cpu22-replay --threads 22 --node 8
```
