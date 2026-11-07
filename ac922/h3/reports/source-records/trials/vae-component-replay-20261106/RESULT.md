# D64 去复制和 GPU YUV 叠加验证

2026-11-06 CST，AC922 GPU2。复用已验收 Ref768 的 768×1344、124 帧、24 fps 的 denormalized VAE latent。权重、FP16 decoder 和 x264 参数沿用原运行设置。第一轮只解码一次，在这份真实激活上抽查 D64，在同一份解码 RGB 上比较两个导出路径。

| D64 的实际调用编号 | 原连续化＋Attention | stride-aware Attention | 输出 |
|---|---:|---:|---|
| 1 | 2.162 ms | 2.053 ms | 逐位一致 |
| 1176 | 1.896 ms | 1.807 ms | 逐位一致 |
| 2352 | 1.887 ms | 1.813 ms | 逐位一致 |

每组为 ABBA 中位数，输入形状为 `[1,32,1797,64]`，步长为 `[3680256,64,2048,1]`。基准计入三次连续化。候选直接读取同一 Q/K/V 地址并保持原 D64 核的计算和连续输出。

| 同一解码输入的导出 | 原逐帧搬运＋NumPy BT.709＋x264 | GPU YUV 打包＋D2H＋同一 x264 |
|---|---:|---:|
| 墙钟 | 7.137 s | 1.846 s |
| 打包 CUDA event | — | 2.554 ms |
| 打包后的 D2H 墙钟 | — | 19.707 ms |
| x264 与送帧墙钟 | 包含在总计 | 1.824 s |

整组 YUV420p 输入字节、解码后全 124 帧和 MP4 文件 SHA-256 均一致。独立 GPU YUV 的路径耗时差为 5.291 秒。基准 GPU RGB 像素映射另测约 21.99 ms。

随后在一个独立组合回放里打开两个候选。2352 次 D64 均使用 stride-aware 入口，直接由原始 decoder 输出打包 YUV，再由同一 libx264 编码。解码到 MP4 的墙钟 **16.635 秒**，其中解码 14.992 秒、打包约 2.50 ms、D2H 22.86 ms、送帧和编码约 1.617 秒。组合输出与第一轮基准的 YUV、完整解码像素和 MP4 字节全部一致。两次 GPU2 守卫均 PASS，退出后显存为 0 MiB。

第一轮基准解码和导出相加为 22.432 秒，其中解码包含三个 D64 微测探针。组合轮与其相差约 5.80 秒，是同一 latent 的两个记录口径。YUV 的 5.291 秒来自同一解码张量上的单独配对。两个阶段的范围都是保存好的 latent 到视频 MP4。

组合试验入口为 [run_stacked.py](run_stacked.py)。它要求先有通过逐位和速度门的 [组件回执](evidence/vae-component-replay-20261106/run-001/results/result.json)，核对编译产物与输入摘要后在 GPU2 原守卫内执行。支持范围为已验收的这一份 768p latent 和相应 D64 张量布局。

- [组合回执](evidence/vae-component-replay-20261106/stack-001/results/stack-result.json)
- [组合守卫](evidence/vae-component-replay-20261106/stack-001/guard/guard-result.json)
- [D64 构建回执](evidence/vae-d64-yuv-device-20261106/stride-build-receipt.json)
- [YUV 构建回执](evidence/vae-yuv-only-device-20261106/build_receipt.json)
