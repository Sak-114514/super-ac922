# 四图参考 VAE 单次加载候选

当前服务的两个参考图准备路径逐张启动 `h3-vae-encode-probe`，每个进程都会重新 eager-load 同一套 VAE 权重。本候选保留旧单图参数，新增 `--jobs-json` 批量入口，在一个进程内按参考图顺序加载、编码、写出 latent。

精确对应生产记录的单图源代码是 `work/i2v/vae_encode_probe.cpp`。其 SHA-256 `c9f1693e…7f3e95` 与 AC922 现有 probe build identity 一致，现有 probe 二进制 SHA-256 为 `31b68f8d…14f0b`，所链接的 encoder-v3 库 SHA-256 为 `38fe5409…31cb4`。候选从该源文件复制，新增 batch manifest 解析和循环。每张图仍调用独立 `runner->encode`，每次从相同请求 seed 新建 Philox RNG，并写现有 `.f32` latent 与 `.json` 元数据格式。

本机留存的四图参考任务记录显示，四次模型加载合计约 **14.05 秒**，四张图编码合计约 **26.83 秒**。若单进程加载耗时接近其中一次加载，重复加载部分预计减少约 **10.57 秒**。这是按旧记录推算的上限候选收益，真实候选耗时尚未测量。

接线候选保存在 `service_candidate/`，包含从当前两个服务模块复制出的隔离副本和 [prepare_job_batch.patch](service_candidate/prepare_job_batch.patch)。差异只将四图逐图 `_run` 改成一次 `visual_vae_reference_batch`。函数继续验证每个输出 latent 的顺序、角色、shape、字节数、seed 和 noise 公式。`model_load_seconds` 只在第一张结果记录一次，后续为 0，避免旧的逐图汇总误把共享加载累计四次；每行同时保留 `shared_model_load_seconds`。

CPU 合同测试 **5 项通过**，覆盖四图顺序、输入/输出约束、噪声种子、耗时字段和服务接线只调用一次 `_run`。AC922 上的候选使用生产冻结编译及链接身份编译链接成功，候选二进制 SHA-256 为 `4e0dd6c3…c091095e`。随后通过合成 CPU 输入检查了 C++ manifest parser，并在检查 VAE 文件缺失时按预期退出，发生在 CUDA backend 初始化之前。构建身份见 `evidence/build/ac922-build-batch-v2-identity.json`。

四张真实 latent 与单图基线的逐位比较尚未运行。部署前需使用相同四张准备图和 seed 对照 `.f32` SHA、元数据和 downstream bundle，确认编码器在同一个 runner 生命周期内连续处理不会改变结果或累积额外显存。
