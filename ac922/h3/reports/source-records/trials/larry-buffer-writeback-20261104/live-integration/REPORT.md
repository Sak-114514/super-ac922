# 四图参考 768p 六步快路径实测

日期 2026-11-04。测试经生产 HTTPS API 提交一次。基线为 `h3-20261104T015213-cdad3643`，快路径为 `h3-20261104T121425-dab89aa6`，两次均在 GPU4。保留相同提示词、参考图顺序、seed 482、768×1344、124 帧、六步及 Ref2VA Q4/Larry 配方。完整条件缓存未命中，重新生成的条件在采样前通过旧输入字节哈希核对。按用户指定跳过单层 GPU 对照。

| 采样指标 | 昨晚 | 本次 `combined-v2-fa-window` | 变化 |
|---|---:|---:|---:|
| 采样墙钟 | 533.916 s | 501.734 s | −32.182 s，−6.03% |
| FA CUDA 事件累计 | 317.811 s | 304.733 s | −13.078 s，−4.12% |
| FA 调用数 | 13200 | 3300 | −75% |
| 最低剩余显存 | 832.94 MiB | 803.38 MiB | −29.56 MiB |

本次为组合单次复测，配对基线来自昨晚。无法从该试验拆出每个开关的独立收益。FA 事件累计改善低于此前 8% 的单项目标。按实际 300 层调用核对 FA 调用数，FA1 回退为零，生产守卫通过，GPU4 不可纠正 ECC 为零。

六步速度张量、六次 Euler 状态及最终 packed latent 的 SHA-256 均与基线相同。输出为 768×1344、124 帧、带 32 kHz 双声道 AAC 的原生 MP4。解码音频 PCM 哈希相同。视频像素哈希不同，使用本机 FFmpeg 对齐全部 124 帧后平均 PSNR 97.138 dB，最低帧 89.201 dB。采样通过逐位核对，导出视频存在极小像素差异。

安全监控冷启动时记录了 8 秒 NVIDIA 查询超时。复查六张卡后归档该条启动故障并重新启动原监控，当前 healthy、ready。GPU2 解码服务及五张生成卡 ready，HTTPS 健康检查 HTTP 200。现有精度和硬件阈值沿用原配置。

生产接线加入只匹配本次请求的开关。原 daemon 备份在 AC922 的 `/home/debian/research/h3-service/trials/larry-fastpath-20261104-live/daemon.production-before.py`。普通任务仍使用原路径。候选模块和二进制的实际 SHA 已进任务回执。Mac 的原发布快照和源文件保留。

本地证据为 [结果 JSON](<LOCAL_SOURCE>/trials/larry-buffer-writeback-20261104/live-integration/evidence/result.json)、[解码哈希](<LOCAL_SOURCE>/trials/larry-buffer-writeback-20261104/live-integration/evidence/decoded-comparison.json)、[路由回执](<LOCAL_SOURCE>/trials/larry-buffer-writeback-20261104/live-integration/evidence/sampling/resident-route-checks.json) 和 [成片](<LOCAL_SOURCE>/trials/larry-buffer-writeback-20261104/live-integration/evidence/museum-six-fastpath.mp4)。
