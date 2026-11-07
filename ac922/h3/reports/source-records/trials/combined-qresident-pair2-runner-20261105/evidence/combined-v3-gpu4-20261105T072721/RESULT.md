# Q-resident FA + Q4 pair2：GPU4 六步组合测试

2026-11-05，单卡 GPU4，私有 worker，不改生产默认。输入复用已验收任务 `h3-20261104T121425-dab89aa6`：Ref768、四参考图、768×1344、124 帧、24 fps、六步、seed 482，Larry v4-600 LoRA 与精度不变。原始结果在本目录，远端运行目录为 `/home/debian/research/h3-service/trials/combined-qresident-pair2-runner-20261105/runs/combined-qresident-pair2-gpu4-20261105T072721/`。

| 指标 | 已保存生产基线 | 本次组合 |
|---|---:|---:|
| 六步采样墙钟 | 501.734 s | 497.628 s |
| FA CUDA event 累计 | 304.733 s | 300.801 s |
| CUDA event 累计：原 LoRA 折叠 / 候选 Q4 解码＋折叠 | 5.452 s | 4.277 s |
| 运行中最低剩余显存 | 803.375 MiB | 731.375 MiB |

本次少 4.106 s、约 0.82%。基线与候选来自不同时间、各一次，不能据此认为收益稳定，也不能直接把分项事件时间相加作为整片加速。原路径的折叠 event 不包括单独 Q4 解码，而候选 event 包含融合后的解码＋折叠，两列统计范围不同，不能当作严格配对的折叠算子提速。最低剩余显存比基线少 72 MiB，仍高于本次 256 MiB 下限。

## 正确性与实际覆盖

- 真实权重小样本 provider smoke PASS：零起始 QKV、out、fc1、fc2 结果与原 provider 逐位一致；非零起始片段按设计回退且逐位一致。
- Q-resident 运行 3300/3300 次，无候选回退；pair2 的 qkv/out/fc1/fc2 各执行 300 次缓存未命中视图，Q/K/V/out/fc1/fc2 各计数 300，原缓存命中 51,600 次，没有意外回退。
- 六次 Euler 状态 SHA-256 均等于基线；最终 packed latent SHA-256 `fa240bf6ba5aa67bafd0785010dcdf058ee6054b55b2c1674b847961bc9cb004`，与基线一致。现有任务与运行门禁 PASS。
- 候选的 full-view Q/K/V 在本次整次采样真实执行，非零起始 view 走旧逻辑；这不证明任意形状、帧数、其他配方都已验证。
- 任务生成 latent 和 GPU2 post 输入回执；未发起 post、编码或视频人工验收，因此没有新的完整视频质量或端到端延迟结论。生产实例与统一 API 恢复 ready，5/5 workers ready。

`comparison.json` 为本机对原始 manifest、receipt 和先前基线逐字段核对的机器可读摘要；其余原始 JSON 保留在同目录。下一步如果需要改变生产默认，先按调度线约定进行联合验收，且考虑到本次 0.82% 小于可从单次配对确定的稳定改善，需要独立重复与显存/质量证据。
