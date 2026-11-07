# GPU2 resident conditioning

统一 API 的 `h3-prepare-v2` 使用已有 GPU2 顺序队列，依次完成真实请求的参考图预处理、Qwen3-VL-4B tap24、ClipProj、原参考图 VAE、CPU bundle capture 和 Larry TokenRefiner。导演仍直接提供编排好的 prompt；4B 不写提示词。

两个常驻 actor 与原 LightVAE、AudioVAE 由同一 GPU2 supervisor 串行装载；没有第二个队列或 GPU 控制器。encoder 的每次请求接收有序 0–4 张图，清理本次计算工作区但保留权重。Python actor 保留 ClipProj 和分开的 Ref2VA/FL2VA Refiner 权重；启动完成前预装两族。参考图数量、图序号、tags、token IDs 和四轴位置仍逐请求生成。

四种配方沿用各自底模、Larry v4-600 EMA、strength 1.0、Simple 12/3、cfg 1.0 和原来的步数范围。没有改采样精度或量化数值。Refiner 原始 5120 维条件投影保留 FP32；不能用 FP16 统一替代。

选择器为 `config/conditioning_backend.json`，发布清单 `MANIFEST.json` 固定运行文件和模型资产身份。开启后若 actor 未就绪或条件不符，请求显式失败，不自动换到另一种模型/LoRA 或重放请求。旧 CLI 文件保留；策略关闭后恢复旧准备入口。发布的验收数据、失败记录及实际显存见 `trials/production-tightening-20261107/`。

一键启动继续使用 `operations/start.sh`。它维护原 `commands.json`，保留 LightVAE/AudioVAE，追加本发布两个 actor；已运行且身份匹配的服务复用。闲时做 RPC 身份检查；处理请求期间按 supervisor 所有的真实进程核对存活，避免把正在计算、暂时不能回答 ping 的同步服务误报为故障。

回滚：先等待 GPU2 当前任务结束，关闭 `config/conditioning_backend.json` 的 `enabled`，再由统一启动器重建 registry。运行中的 supervisor 不会热增加/删除 child，需按原有 drain/stop/start 流程切换 GPU2；不要另起一套服务。完整原配置备份在 `trials/production-tightening-20261107/baseline/`，registry 修改前另自动保存到 `runtime/operations/registry-backups/`。
