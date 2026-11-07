# 四张参考图生成卡共用 Ref544 / Ref768

2026-11-05 按用户要求启用。GPU0、GPU3、GPU4、GPU5 共用相同 Ref2VA Q4 底模和 Larry v4-600 LoRA，每张均声明 `larry-ref544` 和 `larry-ref768`；请求切换 profile 时复用原有常驻模型，按各 profile 仍有的分辨率、帧数、采样和 LoRA 合同验证。Ref544 配置支持 124–243 帧，Ref768 仍固定 124 帧。两档卡均接受合法横竖画幅。GPU1 文生和 GPU2 共享准备/解码策略未改。

上线在 operations lock 内对 API 排空，仅停止/重启 GPU0 和 GPU3，再重启 API；GPU1、GPU4、GPU5 的 PID 和 GPU2 guardian PID 与上线前相同。未改 `service/worker_runtime`、采样器或算子代码。五张生成实例与 API 上线后报告 ready。针对运行时最新 catalog 的 CPU 选择演练：Ref768 124 帧隐式请求 `[0,3,4,5]`；Ref544 124/243 帧 `[0,3,4,5]`；T2V768 仍 `[1]`。

验证范围：隔离配置合同 CPU 7/7、上线事务 CPU 13/13；主线 catalog 更新后的 15/15、operations 的 13/13 在 Mac 与 AC922 CPU 均通过，Mac API 11/11 通过。服务器只读 plan、上线健康和选择器检查通过。**GPU0/GPU3 的 Ref768 和 243 帧 Ref544 尚未在此次上线后实际采样、检查峰值显存或导出视频**；在 GPU4 上曾测得四图 Ref768 6 步最低空闲约 731 MiB，不能直接证明 GPU0/3 每次任务都有相同余量。任何不满足现有显存准入的请求仍应失败，不改低保护阈值。

远端原始备份：`/home/debian/research/h3-service/trials/ref-unified-rollout-20261105/backups/20261105T153801Z-3757249/`。本目录保存 `backup.json`、`rollout-result.json` 以及原 `operations.py`、`workers.json`。

如需退回 GPU0/3 的原 Ref544-only 配置，使用既有维护脚本（该操作会 drain API 并刷新 GPU0/3；备份、源码漂移和实例所有权校验不通过会拒绝）：

```sh
ssh ac922 'cd /home/debian/research/h3-service && /home/user1/ac922-video-a14b-research-20261024/venv/bin/python -B trials/ref-unified-rollout-20261105/rollout.py rollback --backup-dir /home/debian/research/h3-service/trials/ref-unified-rollout-20261105/backups/20261105T153801Z-3757249'
```

远端部署后实际 `service/operations.py`、`config/workers.json` 与隔离候选逐字节一致；全服务 API 排队仍先占生成卡再做 GPU2 准备，“准备完再领卡”属于另一调度线，未因本次卡共用而自动完成。
