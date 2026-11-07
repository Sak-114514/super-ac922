# H3 算子迭代与生产接线，2026-11-07 下午

本轮按用户要求于上海时间16:00截止，已停止新增实验。收尾六卡均无模型进程、显存0MiB；API与共享服务保持停止，转正配置供下一次一键启动使用。

本轮保持步数、LoRA、权重与累加精度、Attention Q128/K128 配方。以真实 Ref768 四图输入作为提速基准，未重跑完整六步视频。四种 Larry 配方的共同算子 ABI 已核对，策略覆盖 Ref544、Ref768、T2V544、T2V768；其他三种配方没有各自的新 GPU 成片或速度成绩。

## 已测结果

| 优化 | 对照范围 | 原版 | 新版 | 时间减少 | 结论 |
|---|---|---:|---:|---:|---|
| LightVAE value-first SwiGLU 融合 | 124 帧完整 RGB 解码，实际生产 FA/Python | 15.051846 s | 14.833444 s | 1.451% | 冷基线、热基线、新版完整 RGB 位同；新 worker 全片 YUV 与已验收版本相同 |
| 主模型 SiLU＋FC2 输入缩放 | 实际生产 overlay，首块完整 MLP，含 FC2/就地残差 | 287.113312 ms | 282.384842 ms | 1.647% | 四个新版样本均快于四个旧版；FP32 完整输出位同 |
| 精确 RMSNorm＋分段 AdaLN | 实际生产 overlay，完整首层，基线已启用 SiLU | 1459.440552 ms | 1445.547607 ms | 0.952% | 四个新版样本均快于四个旧版；Attention/MLP norm 均命中、完整层输出位同 |
| AudioVAE 有效 tap 遍历 | T207 真实完整音频解码 | 2.430272 s | 2.318818 s | 4.586% | 新旧版及历史 FP32 波形 SHA 完全相同 |
| AudioVAE 有效 tap 遍历 | T405 真实完整音频解码 | 4.204986 s | 4.041428 s | 3.890% | 同上，覆盖约 10 秒端点 |

这些百分比分属不同阶段，不能相加当作整片提速。最近完整六步采样纪录仍是上午 P 指数版的 459.554 秒（准备好的同一条件，排除编码和解码）。本轮没有新的端到端生成耗时。独立 MLP 副本曾测得 2.35%，最终报告采用含生产 loader/校验开销的 1.647%；Norm 私有副本为 1.023%，最终采用实际生产接线的 0.952%。

Norm 单算子在真实 hidden、合成测试参数下为 0.306888→0.098552 ms；真实 norm2 权重、调制及四个 span 下为 0.551528→0.267864 ms（包括拼接）。这些局部倍数不是整层倍数。另补测 M=1/6/127/128/255/256/828/1024，覆盖 1024/256 线程分派边界，全部 F32 位同。

## 当前生产选择

- `config/larry_fastpath.json`：SiLU 和 exact-norm 两个独立开关，策略覆盖四种 Larry 配方；原 `projection_fp16`、Q-resident、pair2 与 P 指数版本保留。
- `optimizations/larry-silu-scaled-mlp-v1/`：同一 FP32 SiLU、门控乘法、1/128 缩放、RN 转 FP16；FC2 原 Tensor Core GEMM 和 FP32 写回保留。无 runtime LoRA/PDMD、shape、precision 或 route 不匹配则走原函数。
- `optimizations/larry-norm-adaln-exact-v1/`：复制原 CUB/线程归约和 FP32 RN 次序，保持原 counted wrapper；每个 job 退出后恢复原 callable。只在来源、形状和类型匹配时替换。
- GPU2 LightVAE pool 选择 `lightvae-swiglu-v1`，pool SHA 为 `6be323c0156692bb04302a06ca5167ae66e57874040bf224487c3c46a834a05a`。保留当前生产 SM70 FlashAttention 和 GPU YUV。旧 D64 去复制实验没有转正。
- GPU2 audio command 选择 `audio-vae-valid-taps-v1/bin/h3-audio-vae-serve-dynamic-valid-taps-v1`。只修改 canonical commands 的 audio command[0]，原 host/RPC 代码、模型、输入规格与线程数未变。原 runner 与原 GGML archive 保留。

四配方相同的 H5376/FFN14336、FP16 activation/FP32 output、chunk1024、route-B 折叠接口已从实际 sampler/launcher 源码核对。实机主模型速度和完整层位型证明来自 Ref768；其他三种依靠同一算子合同及运行时回退，不宣称各自已跑过新视频。

## 最终组合的实际接线验收

以最终已启用的生产 policy 再执行一次真实首层，未用试验函数替代生产入口：

- SiLU 融合实际命中 44 次；Norm 实际命中 116 个 span kernel、89,720 行，等于全部逻辑 norm 行数。
- 首层输出 SHA：`12f2880bacfb58a3790c32e754574629220279ecf2ffeb59b78b3ecc6c5b2fa7`，与原版完全相同。
- job 退出后 callable 恢复已检查；硬件 guard PASS。该冷启动单次只用于接线，不用作 A/B 提速分数。
- 原始回执：`evidence/final-stack/qk-layer.json` 与 `evidence/final-stack/guard/guard-result.json`。

这里的“转正”指源码、选择器和回滚已就绪。没有为本轮验收重新启动五卡完整常驻服务树；当前服务进程状态以收尾实时核查为准。

## 未合入与失败记录

- LightVAE 缩放残差在几个真实输入点位同且局部较快，但完整 RGB 位型未过，整段收益仅约 0.6%，不合入。
- 最初误用了未转正的 D64 实验副本作 LightVAE 发布基底，已隔离并改用实际 GPU-YUV 生产基底重新验收。D64 原验收的 115 个差异保留，未把它当作通过。
- 保留 SwiGLU 兼容临时分配，显存峰值没有下降；不以纯省显存原型的局部通过替代完整 RGB 门。
- 首次 MLP 重放不支持实际 in-place 残差而被夹具拒绝；后来使用 CPU 输入快照、每次还原、计时后独立 host 输出比对修正，原失败保留。
- Audio 原生进程退出时 NVML PID/显存两次查询有瞬态错位，首次完整夹具因此被 orphan 检查中断。最终夹具仅通过现有参数容忍这项瞬态，并逐子进程强制核到无 PID、≤4 MiB 后继续；温度/ECC/256 MiB/300W 未变。1280 MiB orphan 容忍没有改到生产守卫。
- 构建回执内部规范 JSON 摘要与整文件 SHA 不同，以及一处历史 SHA 文本少一字符，均在启动/发布门前被检出并按实际文件修正。没有修改原始测量输出或失败日志。

## 回滚

在 API 和相关 worker 空闲时，用现有 Python 环境分别运行下列版本目录的 `deploy.py rollback`；每项独立恢复，保留其他快路径：

```text
/home/debian/research/h3-service/optimizations/lightvae-swiglu-v1/deploy.py
/home/debian/research/h3-service/optimizations/audio-vae-valid-taps-v1/deploy.py
/home/debian/research/h3-service/optimizations/larry-silu-scaled-mlp-v1/deploy.py
/home/debian/research/h3-service/optimizations/larry-norm-adaln-exact-v1/deploy.py
```

原一键启动入口仍为 `/home/debian/research/h3-service/operations/start.sh`。版本二进制不可原路径热覆盖；换 PyTorch/CUDA 或 worker 并发模型时需重新验收。

## 额外源码发现

新条件 cache miss 时，当前统一 API 仍用请求级 probe/ClipProj/Refiner 子进程。旧 resident encoder 有潜在复用入口，但图片在启动时固定，历史只有 ping/ready，不能直接当作已验收的动态参考图服务。后续应先比较 tap、tags、token IDs、positions 和 ClipProj 输出，再处理动态 refs 与跨请求隔离。本轮保持当前前处理实现；尚无这项的实测节时估计。细节见 SOURCE_REVIEW.md。
