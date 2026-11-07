# H3 V100 夜间算子研究：交付记录

记录时间：2026-11-05，上海时间。用户约定的设备测试截止时间为 08:00；重新接管时已过截止，因此未在截止后启动新设备实验。最后一条夜间实验台账为 04:21，之后本轮在 09:21 重新接管：**现有记录不能证明 04:21 到 08:00 持续运行了研究**。

## 已测结果

| 项目 | 已观察到的结果 | 结论边界 |
|---|---|---|
| Q 常驻 Attention | V100 GPU2、H56、Q4096/K44860，两个时间批次每边各两次；原 FA1 的两批中位数 95.554、93.565 ms，候选 88.315、90.389 ms，分别降低 7.58%、3.39%。Q3900 尾窗分别降低 4.86%、5.27%。 | 合成输入的组件级 CUDA event，含 FP32 输出恢复；全部测量输出 raw FP16 与恢复 FP32 均逐位一致。不是整层或完整视频收益。 |
| Q 常驻边界 | H56，16 组零值及随机输入；Q/K 长度覆盖 1、63、64、65、127、128、129、255。 | 输出逐位一致且输入未改写；不是穷尽全部输入。 |
| Q 常驻调用链 | 隔离进程调用真实 `fold_fa1_support.dispatch_flash`，验证 disabled、enabled、scale 不匹配回退、退出恢复。 | GPU 短测逐位一致；**没有改生产开关或运行完整视频**。 |
| Q 向量载入 | 两批 scalar-Q 常驻对 vector-Q；完整窗额外改善约 1.86%、0.66%，尾窗约 1.68%、4.42%。 | 位级一致但幅度接近波动，保留实验版本，不作为默认候选。 |
| Q4 pair2 解码折叠 | 真实 Ref2VA FC1 的 1638 行 tile 加 3 行尾块，K5376，实际 Larry rank64、scale1；两批 ABBA，原路径 0.64408→0.44861 ms、0.67419→0.45069 ms。 | 原始输出逐位一致；两次仅为单个权重块，不能外推整层/视频。接线默认关闭，未在真实 GPU 调用链验证。 |
| LightVAE RoPE 表 | 196 tiles×12 层的独立算子工作量，baseline 176.83 ms、冷缓存 85.47 ms；缓存表与原表 FP16 逐位一致。 | 不是完整 VAE 解码结果。显式几何的可选 wrapper 在小型 CPU decoder 验证；未部署。 |
| CTA 轴交换 | 生产形状窗口逐位一致，但 Q4096 慢约 39.83%、Q3900 慢约 36.25%。 | 不合入。 |
| FlashAttention-Legacy | H56 两个代表窗口有限，相对 L2 约 1.31e-4；比现有 FA1 慢约 49%–73%。 | 合成输入组件测试；不替换现有 FA1。 |

Q 常驻使用独立 SM70 扩展 `cc9a214b9f509a3d6f39a54c4498fcd290d521685b45a9f5116fe489dd45cff3`；Q4 pair2 扩展为 `9dcfe4bd10d31ebe765471a8d5c718217a9a2f555d201f35f8e0e902e4667a6f`。真实组件对照、SHA 和原始输出见各 trial 目录及 `NIGHT_LOG.md`。Q4 的生产 decoder 原件保持不变。

## 源码研究

Q 常驻将每个 query tile 在 key 循环外加载到共享内存。它保持 FP16 输入、FP32 累加和原 softmax/PV 源码，但更换了 MM0 的 shared-memory 读取实现；设备位级结果限定于上述测试。M128/K128 实例静态为 236 registers/thread、动态共享内存 84,992 B，0 spill；这些静态资源本身不证明整片加速。

现有 H3 分配使一个 PV warp 所需的部分 P 来自另一个 warp，不能只靠 warp shuffle 删除所有跨 warp 交接。独立 CuTe 16×128 布局探针说明单 warp 内坐标路由有可能，但完整 softmax 归约顺序和真实 kernel 尚未闭合，**没有可用新内核或性能结论**。见 `fa_p_register_research/`。

Peisuke SM70 D128 forward TU 已隔离编译；目标特化 255 registers、112 B stack、128 B spill loads/stores，未进行 GPU 性能对照。该资源数据不是实测运行速度。外部来源、许可证、固定源码和拒绝项见 `fa_external_research/`。

## 服务与记录

09:21 只读复核：五个生成 worker、统一 API、GPU2 前后处理均 ready，API active/queued 均为 0；GPU2 队列无 NEW/RUNNING，自建 private registry 项为空。六卡 39–40°C、功耗限制 300 W、不可纠正 ECC 均为 0。无本轮相关后台编译或测试进程。

夜间有三次独立入口问题：VAE 001 缺 Python import 路径、Q4 001 的测试守卫读错遥测字段、CTA 001 缺 `sys` import；各自失败记录保留，修正后的独立任务完成。另有两个初步 Q-resident CPU import JSON 被子任务误删且没有副本，事实记录在 `fa_cta_mapping/IMPORT_PREFLIGHT_HISTORY.md`；后续 executor 环境导入与设备结果仍在，不能把误删的记录称为完整保留。

候选包必须保持 default-off；真实 H3 形状、完整层、样片质量和端到端时延需在未来单独验证后才能决定生产启用。不得改变 LoRA、步数或精度来归因本轮组件收益。
