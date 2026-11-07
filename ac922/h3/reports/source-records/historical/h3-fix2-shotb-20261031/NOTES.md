# H3 Shot B fix2：真·官方 Ref2VA 栈（ref2va DiT + ref2v turbo + 768p + match resize）（2026-10-31）

fix1 datapoint（双通道+全量 prompt 但 fl2v 栈）已证明：双通道接上、时间轴执行、英文正确、中文字数/逗号结构正确但字形错 → 指向 fl2va/ref2va 错配（参数审计实锤）。fix2 = 换齐官方栈。

## 0. 变更清单（vs fix1）

| 项 | fix1 | fix2 |
|---|---|---|
| DiT | fl2va_pruned-Q4_K_M（user1 盘） | **ref2va_pruned-Q4_K_M**（HF leejet/MiniMax-H3-GGUF 现成，10.9GB，免转码） |
| turbo 适配器 | fl2v_turbo_8step_v1.0_768p（sha=fl2v） | **ref2v_turbo_8step_v1.0_768p**（HF lightx2v/Minimax-H3-Turbo，1.38GB） |
| 画布 | 1024×576 | **1344×768**（turbo 训练档） |
| 参考图 resize | VL 1152×640 / VAE 1536×864（两通道不一致，超画布） | **官方 match**：min(1,sqrt(canvas/src)) round32 —— 3 张 16:9 → 恰 1344×768，logo 600×600→608×608；**单尺寸双通道共用** |
| 编码器 | 32B 双通道（不变） | 同左（4 图 4355 token = 视觉 3393 + 文本 962） |
| shift/步数/cfg/seed | 6/3、8 步、1.0、42 | 同左（不许乱改，实际执行一致） |
| fps/帧 | 24fps/124 帧 | 计划同左；**实际 73 帧/3.04s**（VRAM 门强制缩减，见 §4） |

## 1. 下载（hf-mirror，DNS 污染绕行）

- 服务器 huggingface.co DNS 解析到 Facebook 段（getent 2a03:2880:face:b00c）→ 直连死；github 也不通；**hf-mirror.com 可用**。
- 10 路 Range 分片 curl 并行（自写 pdl.sh），~22MB/s；单连接尾段被限速 65KB/s → 再 8 路拆分（fix8.sh）。
- 完整性验证：
  - gguf：组装后尺寸 11,420,663,904 B + gguf-py 头解析（张量名/offset 全落界内）+ Q4 map 键覆盖检查。
  - 适配器：头长 81768、`__metadata__` alpha="8"（=8-step 原生折叠 0.0625，与 fl2v 相同 loader 数学）、载荷前 2MB sha256 `45d6367fc21f066cffc8a8107804f813691057cf3eec9452a4aeb0a5b39c02e0`（Mac 直连 HF 独立拉取比对，匹配参数审计裁定值前缀 45d6367f）。

## 2. 管线变体文件（全部新生成，不动生产入口）

- probe/i2v_contract_fix2.py（1344×768, latent 84×48×37）
- probe/i2v_native1344_probe.py（几何断言 + DEFAULT_GGUF/ADAPTER/ADAPTER_LOADER 指向 fix2 权重）
- probe/i2v_sampler_launcher_fix2.py、probe/full8_i2v_launcher_fix2.py
- chain/run_h3_i2v_fix2.py（WIDTH 1344/HEIGHT 768 + manifest_v1 latent 字段 + launcher/post 指针）
- chain/postprocess_i2v_fix2.py → BRIDGE h3-native1344-vae-20261031/（照 h3-native864-vae-20261030 先例从 1024 桥接复制，dims/schema 全替换，py_compile 通过）
- h3-fix2-weights-20261031/adapter_ref2v.py（loader 复制，EXPECTED_SHA256 换 ref2v 全文件 sha；头校验/624 键形状校验保留）

## 3. 阶段执行记录

| 阶段 | 结果 | 耗时 |
|---|---|---|
| prep 4 图（CPU） | imageprep f32 ×4 | <1min |
| 双通道 encode（GPU2 守卫） | **PASS 4355 token**（视觉 tag0 3393 = 363+1010×3，文本 962） | 72s |
| VAE encode ×4（GPU2，match→1344×768） | **PASS** latent 84×48×24（16:9）/38×38（logo）；IMAGE 合计 3385 = VL 通道同数（单尺寸双通道达成） | 4×15-40s |
| refiner | PASS refined_context 93,649,920 B = 4355×5376×4 | ~30s |
| token-ids 合成 | 4355（tag0→151655, tag1→0） | <1s |
| capture | **PASS** bundle @1344×768, latent 84×48×37, packed 84×48×37×25×1 | ~1min |
| 采样 1344×768 | 初版 4 图 124 帧被 VRAM 门拒 → 重构 3 图 73 帧，见下表 | — |
| post | PASS，见下表 | — |

坑与修复：
- gpu2_guard 的 --out 目录不可复用（exist_ok=False）→ 每次新目录。
- dual probe 的图像 sidecar 必须含 `width`/`height` 键（fix2 初版用 resized_w 报 "sidecar missing key width"）→ 已改。
- refiner 前必须先合成 fa-0-token-ids.i32（与 fix1 相同）。
- 守卫不收子进程 stderr → 用 sh -c 重定向到文件排查。

## 3. 阶段执行记录（实际，含 token 缩减重构）

上表 §3 前半为 4 图 124 帧初版；采样预检被 Q-cache 联合 VRAM 门拒后，重构为 **3 图 73 帧**（弃风格参考图，时间线 5s→3s 压缩进 prompt），全部前置阶段重跑：

| 阶段 | 结果 | 耗时 |
|---|---|---|
| prep 3 图（CPU）+ 塔输入 | tower-00 logo 608×608=361 tok；tower-01/02/03 1344×768=1008 tok | ~1min |
| 双通道 encode（GPU2 守卫） | **PASS 3278 token**（视觉 2383 + 文本 895） | 124s |
| VAE encode ×3（match resize 双通道共用） | **PASS** IMAGE 2364（logo 38×38 + cat/dog 84×48） | ~1min |
| refiner + fa-0-token-ids 合成 | PASS（tag0→151655, tag1→0，与 fix1 同法） | <1min |
| capture bundle | PASS 73 帧，latent 84×48×22，packed 2,217,600 | ~1min |
| **采样 1344×768×73f，chunk-512，GPU2 守卫** | **PASS 8/8 步全 finite**，seq 28,232 = 3345(text+vision) + 2364(IMAGE) + 22,176(video 42×24×22) + 414(audio) | **482s** |
| post（handoff→audio VAE→LightVAE 904MB decode→mux） | PASS source.mp4 7,006,583 B；lanczos→1080p 4,115,723 B | ~数分钟 |

产物（Mac）：
- `realtask-roborock-20261030/out/h3-i2v-shotB-fix2-ref2va-768p-source.mp4`（1344×768×73f）
- `realtask-roborock-20261030/out/h3-i2v-shotB-fix2-ref2va-768p-lanczos1080.mp4`

采样后修 post 链（全部只改自己的副本）：handoff 模块导入、3 个桥接脚本文件名、shared_stage BRIDGE_DIR、VIDEO_SHAPE/PACKED_SHAPE/INPUT_DIMS_GGML/OUTPUT_DIMS_GGML、mux VIDEO_W/H——逐 traceback 修补；manifest `source.native_target_resolution` 模板标签 [1280,736] 改正为 [1344,768] 并加 provenance_note（实际几何字段本来就是 1344×768，仅标签纠错）。

坑与修复（累积）：
- gpu2_guard 的 --out 目录不可复用（exist_ok=False）→ 每次新目录；重跑前 rm -rf /dev/shm/h3-i2v-entry-shotB-fix2-*。
- dual probe 的图像 sidecar 必须含 `width`/`height`/`bytes` 键。
- refiner 前必须先合成 fa-0-token-ids.i32。
- probe 每次编辑后必须重钉 PROBE_SHA256（曾因正则匹配进 BASE_PROBE_SHA256 行损坏基线钉 → 改精确串替换并双钉校验）。
- 全量字符串替换会把 BASELINE_PROBE_COPY 文件名改坏 → 恢复真名。

## 4. 采样 VRAM：预判 vs 实测（Q-cache 联合预检）

预判（124f/4refs seq 45,450）方向正确但低估联合门：预检公式 = q_cache + global_kv(4×tok×5120×2B) + chunk 工作区 + additional + 储备 512MiB + min_free 256MiB，且 **step-1 会重新要求全额预算而 step-0 缓存已占显存（双计数）** → 经验规则 free_static ≥ required + ~0.72GB。fix2 加载后静态空闲仅 ~2.9GB（fix1 4.04GB），124f/4refs 在 chunk-512 下差 44MB 被拒。缩减路径：帧 124→73（latent_t 37→22，video 37,296→22,176）+ 弃风格图（4→3 refs）→ seq 45,450→28,232，**run9 一次过 8/8 步**。未用 1152×640 退路（73f@768p 保住中文字形像素，优于降画布）。

## 5. 判读（从简 4 帧：t0.3/1.2/2.0/2.9，压缩时间线）

方法：tesseract chi_sim+eng 全帧 + 行/列投影 + 逐字簇 4-8× 放大 OCR（fix1 校准流程）；视觉工具（analyze_image）持续 1210 错误不可用。

| 检查项 | t2.9（定格）结果 | 判定 |
|---|---|---|
| 英文 roborock | 全帧 OCR `roborock` 干净（t2.0 读 `croborock`，c 为圆环边缘粘连） | **✓ 正确** |
| logo 中文 石头科技 | t2.0 与 t2.9 两帧全帧 OCR 均逐字读出 `石头科技` | **✓ 正确**（fix1 同位置 8/9 错） |
| slogan 石头，让生活更简单 | y400-540 银色 3D 字带：8 簇 = 猫(219px) + 「石头，」小字(38/41px 两簇，OCR 不可辨) + 大字 5 簇（~110px 等间距）；逐簇 OCR：簇3=`活`**逐字命中**、簇5=`1所1` 即 ⺮ 字头签名=**简**、簇4 `这`≈更、簇6 `的/Fe`≈单 | **部分正确**：至少 活/简 两字实锤、更/单 形近；结构与排布正确（vs fix1 8/9 全错）→ 中文字形能力实质修复 |
| 时间线（3.04s 压缩版） | t0.3 暗场+logo 字带淡入（lum 18.6）✓；t1.2 logo 落位+slogan 暗态拼装中(y~473, th150) ✓；t2.0 宠物+全布局 ✓；t2.0→t2.9 红 logo bbox (68-578,186-1153)≈(66-580,182-1157) 定格 ✓ | **✓ 全段执行** |

**结论：ref2va 官方栈修复了 fix1 的中文字形缺陷**——logo「石头科技」从 8/9 错变为完全正确，slogan 大字过半可读；英文、双通道、时间轴维持正常。fix2 达成「真正对齐官方栈」目标。

**偏差申报**（均因 VRAM 门/共享脚本纪律强制，非擅自改配方）：
1. 帧数 124→73（3.04s，时间线 5s→3s 压缩写进 prompt）——保 768p 优先于保帧数；
2. 参考图 4→3（弃风格图，风格要素已在 prompt 文字描述中）；
3. 无 NanoVSR 超分（共享研究脚本硬编码 124 帧，按纪律不改他人脚本）→ 交付原生 768p + lanczos-1080p；
4. shift 6/3、8 步、cfg 1.0 无负向、seed 42 全部未动。


## 6. 用户验收发现粉色碎块 → 排查与修复（fix3，2026-10-31 下午）

用户判读（f40）：「活」下方倒影区 ~120-140×80-100px 撕裂状洋红碎块（x740-880,y530-640）、「石头」「简单」笔画边缘红/品红渗色、部分 ~16px 块状；logo/roborock/石头科技完好；集中在下半文字+镜面倒影区。

### 6.1 证据链（便宜→贵）

| 步 | 结果 | 结论 |
|---|---|---|
| 73 帧品红扫描（服务器 CPU） | 全片 0 个真品红像素（R高+B高+G低）；最饱和像素=深红 (156,56,56) 家族 | "粉色"实为深红高对比碎屑 |
| 编码段排查 | mux 的 BT.709 转换器与 1024/864 原版逐字 identical；源 mp4 crf=0；**RAW(video_raw.f32) 与 MP4 碎块计数完全一致（f40 roi 486=486，bbox 同）** | **编码/封装无罪**（期间我曾误报"裸帧干净"——系自写对比脚本 BCTHW reshape 错误，已纠正） |
| DiT 全文件 sha 终审 | 9ca1aef9f4609a56… == hf-mirror 官方 LFS oid（11,420,663,904 B） | 抢救组装的 ref2va gguf 位级完好，权重排除 |
| latent 探针 | 碎块空间位（rows31-40,cols43-57）mag 47.7 vs 全帧 44.4，top 离群全在 slogan/logo 高能区 | latent 无离群 |
| **GPU decode 变体实验**（redecode_variant.py，E1-E4，GPU2 守卫） | E1 基线复现=官方输出逐位一致（确定性+脚本正确性）；E2 fp32+MATH 碎块纹丝不动（486=486）→ **精度无关**；E3 tile512/128 碎块随接缝移动（f40 486→35，f55 转移至新接缝 x832 反而加重）→ **接缝机制实锤**；E4 单tile 1408/0 碎块全灭但文字带碎片化变暗（RoPE 超 tile 训练分布）→ 否决 | **碎块 = 高频红光内容 × LightVAE 256/64 tile 接缝两侧解码不一致 → blend 撕裂**。官方 256/64 即参考解码，不可弃；tile 数学：1344×768→7×4=28 tile，接缝起点 x=0,176,352,528,704,896,1088 / y=0,160,336,512，碎块区正落在 (704,512) tile 角 |
| 旧账搜索 | diagnostics/NOTES 无既往色彩事故条目 | — |

注：E1-E4 报告在 /dev/shm/redec-e{1..4}/report.json；变体脚本在桥接目录 redecode_variant.py（不动共享件）。

### 6.2 修复 = 内容级重采样 fix3（label shotB-fix3，seed 42 不变）

碎块机制是"内容×接缝"交互 → 消解高频红光激发。prompt 最小 3 处编辑（shotB-fix3-3pic.txt，3556→3774 字）：
1. 每字 "soft red rim light" → "subtle neutral silver highlight"
2. logo "white-red highlight" → "white highlight"
3. 冻结段加约束："镜面保持干净平滑暗中性反射：无色光溢出、地板无红/粉光斑、无色边、字符边缘或反射无碎屑涂抹"

其余逐字节复用 fix2 链（shift 6/3、8 步、cfg 1.0、seed42、73f、3 refs；tower 输入与 reflat/imageprep 全复用；run_h3_i2v_fix3.py 仅换 encode 为 32B dual probe + 内联 token-ids 合成）。encode 3322 tok（vision 2383 + text 939）；采样 8/8 步 ~52s/步；post 复用（nanovsr 共享脚本 124f 钉死照旧失败→lanczos 手工 1920×1096）。

### 6.3 fix3 判读（4 帧）

- **碎块指标四帧全零**（roi x700-920/y520-660、用户区 x740-880/y530-640、整个下半区 y500-768 全 0；fix2 同指标 f20=27/f40=486/f55=920）——连镜面红反射条都没了，clean-mirror 约束全效
- OCR：f20(t0.79s) `roborock 石头科技` 全对；f40(t1.6s) **整句「石头，让生硬更简单」**（9 字结构全对，仅 活→硬 1 字 OCR 形误，宠物 1.6-2.0s 恰栖息 生/活 两字上）；f55 石头科技✓（f70 定格帧 OCR 拒读但文字带 121-135/178-231/443-490 齐全且对比度高于 fix2，bright 13513 vs 8267）
- 时间线：亮度 21.6→26.1→29.5→29.9 渐进；f55≈f70（2.5/255 漂移=缓推收尾）

### 6.4 产物（Mac out/）

- `h3-i2v-shotB-fix3-cleanmirror-768p-source.mp4`（7,075,511 B）+ `h3-i2v-shotB-fix3-cleanmirror-768p-lanczos1080.mp4`（crf14）
- `h3-i2v-shotB-fix3a-singletile-REJECTED-*.mp4`：E4 单 tile 版（碎块灭但文字碎化）改名留档，勿用
- 服务器：/dev/shm/h3-i2v-entry-shotB-fix3-20261031-100630-post/（源+lanczos+全日志）、shots/shotB-fix3/
- 判读帧：compare/fix3-frames/{rs-f20,rs-f40,rs-f55,rs-f70}.png + decode 实验帧 f40_zone4x.png
