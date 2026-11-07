# GPU2 视频导出生产切换

2026-11-06（上海时间）。生产 `/home/debian/research/h3-fleet-20261102/commands.json` 注册的 LightVAE 池仍由同一 GPU2 守卫和同一 socket 启动。池只改一处 worker 路径，指向本发布包。原 LightVAE 权重、D64 Attention、BT.709、YUV420p、libx264 参数及音频路径保留。超出 GPU 打包合同的形状及 `raw_f32` 仍走原路径。四个正式配方的采样步数、精度、LoRA 和主模型开关不变。

- 768×1344、124 帧的同一解码张量：原转换、搬运和编码共 7.137 秒，GPU 打包、搬运和同一编码共 1.846 秒；YUV、完整解码像素及 MP4 SHA-256 一致。[组件实测](/Users/lyx/Desktop/ssh/research/h3-service/trials/vae-component-replay-20261106/RESULT.md)
- 本发布包通过实际 GPU2 池的 READY、解码和退出协议，以存档 960×544、243 帧 latent 解码一次。对同一解码张量，CPU 与 GPU 两条路径 243 帧全部逐字节相同，MP4 解码回读 SHA-256 等于 YUV 输入。守卫通过，无故障。该回放含对照插桩，不用其墙钟衡量速度。[发布验证](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/lightvae-gpu-yuv-v1/acceptance/run/receipt.json)
- D64 去复制单独保留在试验版。对相同输入逐个核对实际 2352 次调用，发现 115 个 FP16 位型差异，未转正。[D64 对照](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/lightvae-d64-yuv-v1/acceptance/parity/receipt.json)

[生产切换回执](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/lightvae-gpu-yuv-v1/acceptance/enable.json)；[生产配置回读](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/lightvae-gpu-yuv-v1/acceptance/readback.json)。切换时 API 和共享 GPU2 服务处于停止状态，保留其原启动状态。下次正常启动取新 worker。未重跑 DiT 或整片生成。

回退须在 API 和 GPU2 工作进程停止后于 AC922 执行：

```sh
python3 -B /home/debian/research/h3-service/optimizations/lightvae-gpu-yuv-v1/deploy.py rollback
```

原池与 worker 的字节副本在本目录 `baseline/`。切换和回退都核对 SHA-256，使用生产操作锁及原 GPU2 设备锁。
