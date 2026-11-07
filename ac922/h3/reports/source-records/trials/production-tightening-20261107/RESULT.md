# 前处理常驻与融合收紧：生产转正

2026-11-07。统一服务已恢复为五张生成卡＋GPU2前后处理，API健康，5/5生成实例ready，无运行或排队视频。没有修改步数、采样精度、Larry LoRA、调度或四种配方的几何范围；没有重跑主模型整片采样。

## 生产接线

- GPU0/3/4/5：原Ref2VA参考图生成实例，各支持原已验收544p/768p配方。
- GPU1：原FL2VA纯文生实例，支持原544p/768p配方。
- GPU2：原LightVAE和AudioVAE，加动态Qwen3-VL-4B＋视觉塔编码器，以及ClipProj／两族Larry TokenRefiner worker。全部由原supervisor串行装载，由原executor顺序处理请求；没有另建控制器。
- `config/conditioning_backend.json` 已启用 `conditioning-resident-v1`。encoder每请求接收0–4张有序图片，清理计算工作区并保留参数；两族Refiner启动时分别预装，跨请求复用。两套底模不共用权重状态。
- 4B只编码导演提供的prompt和图，不撰写prompt。图角色、asset ID、图序号、tags、token IDs、四轴位置与参考VAE条件保留。新wrapper同时比对native实际返回的prompt＋有序F32图片＋sidecar指纹。
- 常驻代码复用历史Module A和encoder server的数学路径，修正旧server固定四图的接口；没有沿用旧官方8步LoRA。当前仍Larry v4-600 EMA、strength1、Simple12/3、cfg1，四配方默认6步且原允许步数范围不变。

## 融合转正与收紧

`config/larry_fastpath.json` 保留已转正SiLU＋FC2输入缩放及此前Attention、FP16 projection等组合；精确Norm/AdaLN切换至独立 `larry-norm-adaln-exact-v2`。

v2不改CUDA、算术或二进制。新loader把实际映射的模块与SHA绑定，拒绝同路径但缺失／不匹配loaded-SHA标记的缓存，避免磁盘文件更新后错误宣称执行新二进制。发布文件集合和资格状态在导入前核对。原v1、原算子和备份全部保留。

新设备验证用已捕获真实norm输入，9种row/span case与生产舍入逐位一致；实际production `_bind_exact_norm` 也执行了4个span、1024行，输出逐位相同，退出后恢复原closure。没有把宿主加载修复当成新增性能收益。

继承此前实际生产算子的局部测速：完整MLP 287.113→282.385ms（约1.65%）；完整第一层在SiLU基础上加精确Norm 1459.441→1445.548ms（约0.95%）。它们分别使用不同分母，不能直接相加成整片百分比。本轮未新增整片采样测速。

## 本轮真实设备结果

| 项目 | 实测 | 正确性与口径 |
|---|---:|---|
| Ref768独立进程Refiner | 5.7896s | 含导入、装载、前向，真实原条件 |
| 同条件常驻Refiner热请求 | 1.3142s | 输出与独立进程和历史生产F32逐位一致；本次单次路径比较减少4.4754s，约77.3% |
| 四图4B编码热请求 | 9.3846s | 四→零→四，tap/tags/token IDs/positions全逐位一致 |
| 四图ClipProj热请求 | 0.7075s | 5120维条件及sink处理与原版逐位一致 |
| 真实四图768p完整前处理队列 | 87.9631s | 包含四图VAE、CPU capture、校验和Refiner；非采样时间 |
| 真实T2V544完整前处理队列 | 15.3933s | 最终发布wrapper，零图指纹校验通过，全部主要payload与原版逐位一致 |
| 共驻LightVAE完整124帧解码 | 14.9593s | 原真实latent，已转正SwiGLU融合2352次，无fallback |
| 共驻AudioVAE | 2.3259s | 波形与原版SHA相同 |
| 共驻完整后处理 | 21.6725s | 包含搬运、视频/音频解码、编码和mux；队列外壳22.0961s |

前处理与采样分开。4B/ClipProj/Refiner常驻减少重复初始化与模型装载，不会消除参考图VAE编码或主模型计算。没有为87.96s完整前处理提供本轮严格匹配的旧全链基准，不宣称它比旧全链快某一百分比。

四图canonical验收核对了：context、tags、token IDs、位置、packed/model input、最终5376维Refiner条件及四张参考latent，全部与原生产样本逐位一致；图角色／asset ID／顺序也一致。随后仅补入额外RPC指纹检查，该检查已使用上述真实四图reply执行，最终wrapper的T2V canonical入口也实际通过。

## 共驻容量与服务健康

生产GPU2遥测261个样本的已观测峰值15140MiB、最低free987MiB、最高53°C、corrected/uncorrected ECC均0，power limit一直300W。当前GPU2常驻约9068MiB。保留65°C、256MiB free、ECC和物理DDR8GiB保护，没有全机drop-cache、驱动/风扇/功耗变更或设备reset。

闲时RPC核服务身份。executor忙时核supervisor所有的实际child和socket，避免同步worker忙于计算时不回答ping造成假故障。忙态的guardian PID也已通过回归与实机检查。

最终API健康为ready，5/5生成实例，active_jobs=0，queued_jobs=0。详见 `final-service-status.json`、`final-api-health.json`、`co-resident-memory.json`。

## 正确性边界与保留失败

本轮前处理与新Norm宿主绑定逐位通过。共驻视频导出与11月4日旧NumPy YUV导出不是逐字节相同：191,987,712个YUV采样中2390个相差1个码值（最大1/255），原因所在路径分别是旧NumPy与此前已转正的SM70 GPU YUV。当前GPU YUV代码本轮未改，保留既有验收；不能把这个比较写成全片YUV逐位一致。音频波形一致。

保留的初始失败包括：夹具漏v1协议版本、ClipProj的cuda/cuda:0别名重复转换、部署漏传payload_io.py模块。前两项已CPU/GPU重放，后一项补齐依赖后canonical prepare通过。冷Refiner的一次退出NVML残留误计保留；后续统一采用现有生产1024MiB进程退出容差，未降低温度／显存free／ECC保护。

CPU：服务suite共114项，113通过、1跳过；worker12、融合宿主10、Norm v1/v2各13项通过。发布后原“staged”状态测试改为独立未合格manifest夹具，保留负例拒绝断言，并新增当前v2与v1回滚资格正例。

## 文件与回滚

主要源码：`service/prepare_job.py`、`service/conditioning_backend.py`、`service/payload_io.py`、`service/operations.py`、`service/worker_runtime/profile_fastpath.py`；独立代码在 `optimizations/conditioning-resident-v1` 和 `optimizations/larry-norm-adaln-exact-v2`。没有新增依赖。

一键启动仍是 `/home/debian/research/h3-service/operations/start.sh`。API请求字段不变。常驻pipeline会记录实际发布、worker配置、native binary及源码到条件来源合同；更换发布会生成新的缓存身份，不冒用旧条件。

备份：本目录 `baseline/`；服务器自动registry备份 `runtime/operations/registry-backups/commands-a962ad5e3c831c162bfffdc0e4d2c04bbfc50fdd1562206cf668418c15450d8f.json`。关闭conditioning策略后，旧CLI入口保留，registry只移除两个本发布actor；运行中的GPU2需按原drain/stop/start流程切换，不能另起重复服务。关闭Norm开关可回到原精确Norm；若切回v1二进制路径，排空并重启对应生成worker，避免混用已映射的扩展模块。

完整索引：`EVIDENCE_INDEX.json`、`CPU_RESULTS.json`、`STATE.json`。所有原始数值大文件留服务器，关键回执、失败日志、发布和备份在Mac同步保存。
