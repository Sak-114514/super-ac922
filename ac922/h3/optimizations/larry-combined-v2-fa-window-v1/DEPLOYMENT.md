# Larry 组合快路径生产启用

2026-11-04 将 `combined-v2-fa-window` 启用于 `larry-ref544`、`larry-ref768`、`larry-t2v544` 和 `larry-t2v768`。配方文件哈希与上线前一致。步数、底模、LoRA、采样器和精度沿用原设置。第一段和尾帧试验配方保持原有状态。

上线前 CPU 回归 16 项通过。随后排空 API，确认五个生成 worker 属于当前服务，逐个正常退出并核对设备锁释放，再串行启动新版本。上线后五卡就绪，GPU2 的常驻进程 PID 与上线前一致。监控保持健康。本次上线未提交采样任务。[上线验证](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/larry-combined-v2-fa-window-v1/evidence/verification.json) · [上线日志](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/larry-combined-v2-fa-window-v1/evidence/promotion.log)

宽 FA 窗口先做包含额外工作区的原有显存预检。若这一步拒绝，在任何该层 Q/K/V 分配前用原 1024-token 窗口重新预检。运行期分配或 CUDA 错误直接由已有保护处理。回执按各窗口实际通过的层数校验 FA 调用数，256 MiB、65°C、ECC、300W 和 DDR 保护沿用原配置。

线上回滚命令如下。开关在每单入口读取，切换影响下一单。已经开始的任务沿用它启动时选定的路径。回滚开关在本次维护窗口完成关、开核验，当前处于开启状态。

```bash
ssh ac922 'python3 -B /home/debian/research/h3-service/operations/fastpath.py status'
ssh ac922 'python3 -B /home/debian/research/h3-service/operations/fastpath.py disable'
ssh ac922 'python3 -B /home/debian/research/h3-service/operations/fastpath.py enable'
```

原发布包和试验结果继续保留。部署前 daemon 备份在 AC922 的 `/home/debian/research/h3-service/trials/larry-production-promotion-20261104/production-before/service/worker_runtime/daemon.py`。[部署前哈希](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/larry-combined-v2-fa-window-v1/evidence/production-before/MANIFEST.json)

## 后续速度基准和候选

后续统一使用四图参考 768p、124 帧、原六步配方。现有对照为原版 **533.916 s**、已启用组合 **501.734 s**。组合的 FA 事件累计 **304.733 s**。这份记录是一次同输入实机复测，其他三配方本轮证据为 CPU、源码和服务上线验证。[六步实测](/Users/lyx/Desktop/ssh/research/h3-service/trials/larry-buffer-writeback-20261104/live-integration/evidence/result.json)

1. **单卡 8192-token FA 窗口。** 保留 M128/N128 和每行累加顺序，原来每层 11 次启动变为 6 次，FP16 输出预算从 56 MiB 增至 112 MiB。候选只需比较同输入的 FA 和整层耗时，先检查末尾 tile 和逐位输出。已有 4096 窗口实测不支持线性外推。
2. **逐层回收计时与按需回收。** 501.734 秒减去已有层计时和是约 16.79 秒。这部分还包含输入组装、输出头和校验，先给 `empty_cache` 单独打点。只有确认该项花费显著，才尝试保留复用块并在原预检门前按需回收。物理空闲下限保持不变。
3. **空闲双卡按头并行。** 已读到 GPU4 和 GPU5 为 NV2，P2P 读能力报告 OK，空闲时各剩约 4345 MiB。每张卡独立算 28 个头，原卡合并 FP16 输出后执行原有输出投影。候选直接构造两个半头缓存，避免在主卡的完整 Q/K/V 缓存之外再复制一份。半头 Q/K/V 约 920 MiB，每层单向发 Q/K/V 和回传输出合计约 1.286 GB。先测直连拷贝及两卡同输入的逐位结果，再把拷贝、重排和同步算进 FA 计时。如果 FA 整段省 25%，其余耗时相同，采样约省 76 秒。这个是验收情景。该模式需要同时独占两张空闲卡，属于低延迟的独立候选。[CUDA P2P 和事件说明](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/multi-gpu-systems.html#multi-device-peer-to-peer-transfers-and-memory-access) · [内存与流量账本](/Users/lyx/Desktop/ssh/research/h3-service/optimizations/larry-combined-v2-fa-window-v1/evidence/next-768-budget.json)

完整一层 FP16 展开权重约 735 MiB，而四图 768p 的已测最低剩余显存约 803 MiB。整层跨步保留会吃掉现有保护余量。当前优先把额外空间留给 FA 工作区和短测候选。
