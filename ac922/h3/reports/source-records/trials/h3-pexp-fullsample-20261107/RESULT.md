P 概率指数版完整六步采样已通过，并已叠加到四个主 DiT 生产配方。

2026-11-07，AC922 GPU4，复用同一组四图 Ref768 条件，768×1344、124 帧、24 fps、6 步、seed 482。通过私有进程加载候选核，完成验收后才发布生产配置。

| 范围 | Q/PV 基线 | 加 P 指数版 | 时间减少 |
| --- | ---: | ---: | ---: |
| 六步采样墙钟 | 465.374 s | 459.554 s | 5.821 s，1.251% |
| Attention 累计 CUDA event | 276.098 s | 270.096 s | 6.001 s，2.174% |

六个 Euler 中间状态与最终打包 latent 均逐位一致，新核命中 3300/3300 次。最终 SHA-256 为 fa240bf6ba5aa67bafd0785010dcdf058ee6054b55b2c1674b847961bc9cb004。最高 GPU 温度 56°C，最小空闲显存 730.625 MiB，原守卫 PASS。此计时复用准备好的条件，排除 4B、参考图编码和视频/音频解码导出。基线和本次各测一次，属于不同时刻的同输入完整采样。

发布前又用四配方实际序列长度对应的八组查询形状，对照 Q/PV 基线与新核，全部逐位一致。四配方覆盖是同一真实捕获的长度切片；完整六步证据来自上述 Ref768 样本。该指数实现会清除 FP32 subnormal，当前结果没有证明任意输入的全域逐位等价。

服务器和 Mac 镜像的生产绑定、manifest、policy 均已更新。旧 Q/PV、旧 fixed-Q 和 fullv2 二进制保留。只回滚本次 P 指数叠加可在 API/GPU 空闲时执行：

```sh
/home/user1/ac922-video-a14b-research-20261024/venv/bin/python -B /home/debian/research/h3-service/trials/h3-pexp-fullsample-20261107/promote.py rollback
```

[机器汇总](SUMMARY.json) · [原始采样结果](evidence/runs/pexp-full-20261107T045552/RESULT.json) · [六步轨迹](evidence/runs/pexp-full-20261107T045552/job/sampling/step_trace.jsonl) · [守卫](evidence/runs/pexp-full-20261107T045552/guard/guard-result.json) · [四配方长度对照](evidence/coverage.json) · [发布回执](evidence/deployment-enable.json)

本轮子代理继续本机源码审查，未找到新的高收益且保持既有舍入顺序的补丁。输出 ×128 并入 Attention 写回最多约省 0.6 秒/采样，暂不投入设备验证；历史 K32 掩码和同步路径也已有负结果。记录见 ../h3-attn-next-20261107/next_epilogue/AUDIT.md 和 ../h3-attn-next-20261107/sass_next_hotspots/AUDIT.md。
