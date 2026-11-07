# 首轮 VAE 对照中止记录

pair001 只完成了第 1 张 brand 图的单图基线。该 latent 已保存在 `gpu2-pair-001/`，没有批处理输出，不能用于速度或四图等价性结论。

停止原因是 bench harness 用 `start_new_session=True` 启动 VAE probe，导致 probe 脱离 GPU2 guardian 管理的进程组。Guardian 将其判作外部 GPU 进程并终止共享 GPU2 executor。首轮队列回执为 `FAILED`，错误为 `GPU2 operation failed, exit=-15`。

重试前已移除 `start_new_session` 和进程组 kill，使用新的 task ID `private-vae-batch-pair-20261104-rerun02` 和新输出目录 `gpu2-pair-002/`。GPU2 由主代理按既定流程恢复后，pair002 在守卫进程组中完成。没有覆盖或删除首轮现场。

本目录保留首轮队列失败回执、executor 日志及第一张图日志。
