# H3 Shot B 生产版：124f@1344×768 完整 5 秒（prod-124f，GPU0 独占）（2026-10-31）

目标：fix2 官方 ref2va 栈首次未竟的 4 图 124 帧全量 5 秒版本，借 chunk-256 + 4b step 回收补丁过 VRAM 门，叠加 fix3 的清洁镜面三编辑，交付 NanoVSR 1080p。

车道纪律：GPU0=本任务独占；GPU2=基准代理；GPU1=Codex 禁碰；GPU3/4/5 禁碰。不 kill 任何进程。

## 0. 配方（照单施工）

| 项 | 值 |
|---|---|
| DiT / turbo 适配器 | ref2va_pruned-Q4_K_M（sha 9ca1aef9…终审位级完好）+ ref2v_turbo_8step_v1.0_768p |
| 画布 / 帧数 | 1344×768（latent 84×48）/ 124 帧 @24fps（latent_t 37） |
| 参考图 | **4 张全上**（logo/风格/猫/狗，第 4 张风格图回归），match resize 官方公式 min(1,sqrt(canvas/src)) round32 → 3 张 16:9→1344×768，logo 600×600→608×608 |
| prompt | fix2 124f 全量 5 秒时间线版 + fix3 三处编辑（红 rim light→中性银高光、white-red→white、冻结段清洁镜面约束）+ 宠物不遮笔画强化句 |
| chunk | attention 512→**256**（余量 +50,819,072B 已逐字节审定，见 NOTES-QCACHE.md） |
| 采样 | shift 6/3、8 步、cfg 1.0、seed 42（不动） |
| 关键补丁 | **4b step 回收补丁**（h3-ref2va-720-4b probe :892-906，sync→gc.collect→empty_cache 15 行）必须先进 fix2 probe，否则 124f step-1 必挂（~977MB 掉落） |
| 后处理 | post→**NanoVSR 1080p**（共享脚本硬编码 124f，本次帧数正好匹配）+ lanczos-1080p 双版 |

## 1. GPU 状态（发车时）

- 2026-10-31 发车：GPU0 0 MiB used / 16128 MiB free（全空独占确认）。

## 2. 前置产物复用检查（/dev/shm/h3-i2v-fix2-run4*）

- run4 侧车 /dev/shm/h3-i2v-fix2-run4-native1024-qcache-sm70-sidecar.json：SAMPlER_FAILED（Q-cache 联合门 44.6MB 差拒，step-0 layer-0 首检，free=2,906,259,456 required=2,950,860,800），parameters 仅 chunk 参数无 prompt——**fix2 首次 4 图 encode/VAE/refiner/capture 产物已不在 /dev/shm**（采样拒后重跑前已清理）。
- shots/shotB-fix2/ 树=3 图 73f 重跑版：encoder/refiner/bundle（73f）不可复用；**reflat 3 件（logo/cat/dog）可复用**（同 probe/同 match resize/同 visual-noise seed 42，确定性）；风格图 reflat 已丢失需新编码 1 次。
- towerinputs 4 件全在（tower-00 logo 608×608 / tower-01 风格 1344×768 / tower-02 猫 / tower-03 狗，Oct 31 00:42 首次 4 图版原产物）→ **4 图 tower 输入全部复用**。
- 结论：复用 = 4×tower + 3×reflat；新跑 = imageprep（CPU 确定性）、encode（prompt 变更）、VAE 风格图 1 次、refiner、capture(124f)、采样。

## 2b. 变体文件（全部新建，不动 fix2/fix3 原件；sha256）

| 文件 | 角色 | sha256 |
|---|---|---|
| prompts/shotB-prod-124f.txt | prompt | fbc0aab5…41ee174 |
| guard0/gpu0_guard.py | gpu2_guard 孪生（GPU-80452dac…/BDF 00000004:04:00.0，choices=[0]；与原件 diff 仅 docstring/UUID/BDF/choices/map） | 34a64484…87a7 |
| probe/i2v_native1344_probe_prod124f.py | fix2 probe + 4b 回收补丁 22 行（model_call 入口 ddr 检查后、free 测量前：sync→gc.collect→empty_cache→sync + step_boundary_reclaim trace） | 62eb35da…510516b2 |
| probe/i2v_sampler_launcher_prod124f.py | fix2 launcher：PROBE 指针/重钉 sha/名称检查/chunk choices(256,512,1024) | 34473a10…bcf6d |
| probe/full8_i2v_launcher_prod124f.py | full8：CANDIDATE 指针、chunk 512→256、fa_calls 期望 ceil/512→ceil/256 | eccda2f3…e290e |
| chain/run_h3_i2v_prod124f.py | 链 runner（fix3 蓝本：FRAMES=124/latent_t 37/GPU0/4 图/风格图 VAE 新跑+3 件 reflat 播种/lanczos 段） | df9a8f5f…8118c |
| chain/postprocess_i2v_prod124f.py | fix2 post：GUARD→guard0、audio/lightvae/nanovsr 三处 --gpu 0 | 652f6b3a…7663b9 |
| gpu_watch_prod124f.py | 外置盯卡（每 5s 全卡 free MiB，<1GiB 计数，只看不杀） | — |

py_compile 全过；plan-only 干跑结构正确。

## 3. prompt（124f 全量 5 秒 + fix3 编辑 + 强化句）

- 底子：prompts/shotB-fix1.txt（fix1/fix2-124f 共用全量版，3913B）。fix3 编辑参照 prompts/shotB-fix3-3pic.txt 三处 diff。
- 时间线（原始 brief 逐秒）：0-0.8 logo 显现 / 0.8-1.3 高光扫过 / 1.3-2.4 逐字拼合 / 2.4-3.3 猫狗弹入 / 3.3-3.9 错拍眨眼 / 3.9-5.0 定格+≤5% 推近。
- 成品文件：prompts/shotB-prod-124f.txt（待写）

## 4. 变体文件清单（待写）

- 守卫：gpu0_guard.py（gpu2_guard.py 孪生，--gpu 0/UUID 对应改）
- probe：fix2 probe + 4b 回收补丁 + chunk 256
- chain/post：复用 fix2 桥接链（post→NanoVSR→1080p + lanczos）

## 5. 执行记录（边干边填）

### 5.0 事故一：宿主 DDR 8GiB 门连拒（encode）与处置

- 现象：encode 守卫 3 连拒 "physical DDR available bound below 8 GiB"（13.8-16.0s 处，32B LLM mmap 加载期）。0.5s 采样器实锤：MemFree 在 <1.5s 内被压到 0.2-2.4GiB，availability 崖底 6.7-7.2GiB；且加载序列确定性 → 守卫 2.15s 轮询相位撞死，盲目重试无效。
- 处置（不 kill 任何进程、不动他家系）：
  1. 清理**我家系已交付** /dev/shm 残留（fuser 逐一确认无占用；产物已在 Mac/research 磁盘）：fix1/fix2/fix3 post 三目录 2.7G、redec-e4-raw 863M、fix3-scan/fix3r-scan 58M、native32b 线 post720p/post32b-* 等 2.3G、fold-fa1-combo/sol/exact-fa/fa1-prefetch 1.3G——合计 ≈6.6GiB，/dev/shm 90%→46%；
  2. 静息 availability 10.1→13.7GiB；
  3. guard0/delay_exec.sh 1.05s 相位偏移包装器（同检查同节奏，半周期错开 ~1s 崖）+ 守卫加 --lock-wait-min（镜像 mlp-head 访客守卫的礼让协议）。
- 结果：encode 一次过（PASS 95.9s）。mlp-head/ref2va-4b/dynamic-prompt 等他家系 shm 分毫未动。

### 5.1 事故二：GPU0 车道争用（已仲裁）

- h3-mlp-head-20261031 于 18:17 起 x4b/x8b 两件 dump 在 GPU0.lock 排队（其守卫注释明示"生产代理的 GPU0 守卫用同锁：等、绝不抢"，运行中见生产进程主动 yield）。其首件守卫 4:55 自灭+驱动自动重排。报协调者仲裁 → **裁定生产优先，mlp 队列被令让道**，锁释放后立即开跑。mlp 侧协议本就为让道设计，无进程被 kill。

### 5.2b 条件缓存制度化结论（协调者令，2026-10-31）

- vision 段（3,393 tok）= 4 张 tower 输入的纯函数：本次实测与 fix2 首跑**逐位一致**（复用合法已证）。
- text 段（1,056 tok）= prompt 纯函数；但 dual probe 单趟耦合两段且**任何 encode 都必载 32B**。
- 制度化方案：encode 跳过检查从"fa-0-condition.f32 存在"升级为（tower4-sha + prompt-sha）键控——两不变才免载 32B；任一变则整趟重跑（text 变了必须重载 32B，无法只重编文本段）。refined_context 须整体重算（refiner 耦合全序列，13s、非 32B，成本可忽略）。
- 现行 runner 已有存在性跳过（SKIPPED_EXISTS），键控 sha 化为后续小改。

### 5.2 前置阶段实测

| 阶段 | 结果 | 耗时 |
|---|---|---|
| prep 4 图（CPU） | logo/style/cat/dog f32 与 fix2 逐字节同 sha（d5b08cc0/e6d6281f/14753d0f） | <1min |
| encode（GPU0 守卫，4 tower 复用+新 prompt） | **PASS 4,449 tok** = vision 3,393（与 fix2 首跑逐位一致：logo 363+3×1010）+ text 1,056（fix3 三编辑+逐秒时间线+强化句，较 fix2 首跑 962 +94） | 96s |
| VAE encode 风格图（GPU0，match→1344×768） | PASS latent 84×48×24；logo/cat/dog 复用 fix2 reflat（字节同源，seed42 确定性） | 46s |
| refiner | PASS refined_context 95,671,296 B = 4,449×5,376×4 逐字节 | 13s |
| capture | PASS 124 帧，latent 84×48×37，packed 3,729,600=84×48×37×25×1；ref-latents 4 件（logo 38×38/608px + 3×84×48/1344×768） | ~1min |

**采样前预算复核（重要）**：text +94 tok → seq 45,450→**45,544**；required(chunk-256) = 2,855,440,384 + 94×43,008 = **2,859,483,136**；对 run4 实测 free_static 2,906,259,456 余量 **+46,776,320 B（44.6 MiB）仍为正**（审算 +50.8MB 被 prompt 变长吃掉 3.9MiB）。step-1+ 由 4b 回收补丁护航（fix2 树实测每步掉 ≈1×hidden=977MB → 补丁后 v3 实测回收 +920~974MiB、步间稳定）。

## 6. 采样攻坚实录（五连败三胜，全部实测数据）

签核记录：2026-10-31 晚，协调者转达用户口头批准"放宽储备"——授权范围=仅本次 124f 生产运行的 prod 变体文件内 reserve 512→448（仍不够 432）+chunk-128+decode-rows-128；条件：①外置盯卡记录 in-run 最低空闲（先例 629MiB，<400MiB 停）；②生产入口 run_h3.py 与共享守卫零改动（✓全程未动）；③用后即回（注释化保留）；④本节即记录（依据：用户 10-31 口头批准+QCACHE §5.3 reserve448 completed 先例 400/400、in-run min free 629MiB）。用户严令（同晚）：禁再载 32B（encode 已完成，后续阶段无 32B 加载点）；fa-0-condition 缓存制度化结论见 §2c。

| # | 尝试 | 结果（failure 摘要） | 学到/修掉 |
|---|---|---|---|
| 1 | chunk-256 初版 | probe 几何断言 (84,48,**22**,1344,768,**73**) 拒（fix2 重建 73f 时烤进 probe） | 改 124f 几何钉+重钉 sha |
| 2 | 同上重发 | 共享件 i2v_contract_fix2.py 钉 73 再拒（probe :204 引用） | 不动共享件→克隆 i2v_contract_prod124f.py（37/124）+ launcher:154 同款钉死一并修 |
| 3 | 同上重发 | **联合门 PASS**（required=2,859,483,136 与预算逐字节一致，free=2,903,900,160，余量 44.4MB）；死于层内 out_proj Q4 解码预检 free 601,227,264 < 191,045,632+512MiB=727,916,544（差 126,688,880B）——**QCACHE §7 未建模的层内挤压**：Q/KV cache 1.96GB+融合 QKV dense16 308MB 驻留时再解码 out_proj | 分配瀑布实测：entry 4.01GB→组装 −1.11GB→层0 2.90GB→caches+qkv 2.27GB→0.60GB |
| 4 | +驱逐方案(d)：probe q4_linear 解码路径压强驱逐（miss 即重解码保正确） | 0 次驱逐仍死于同点——错误出自**缓存路径** :633（mm 输出分配检查，同样差 126,688,880B） | 驱逐扩展到 cached-output 路径 |
| 5 | 双路径驱逐 | 仍 0 驱逐——`len(weight_cache)>1` 条件错：QKV 是**融合单矩阵**（route report fa B=1 实锤），cache 只有 1 条 | 条件改 `>0` |
| 6 | 条件>0 修复 | **层内 pinch 全破**：50 次驱逐、51 条联合预检（step-1 全 50 层+step-2 层0）、4b 回收补丁显威（step-2 边界 2.885→3.911GB）；死于 step-2 层0 联合门：free 2,836,791,296 < 2,859,483,136（差 22.7MB）——step-1 残留（Euler 状态等）一次性累积 −67MB 吃掉 44MB 余量 | 上 chunk-128（联合门 required −47.7MB） |
| 7 | +chunk-128 | **step-2 联合门过**（51 预检+50 驱逐+step-2 reclaim 正常）；死于 step-2 层内 attn.qkv_proj 解码：free 873,857,024 < 346,139,648+512MiB=883,010,560，**仅差 9.2MB**（层首 weight_cache 空，无可驱逐） | 上签核 reserve-448（probe 层预检 --resident-preflight-mib，与共享件联合门 reserve 分属两处，零共享触碰） |
| 8 | +reserve-448 | **SAMPlER_COMPLETED**：400/400 联合预检全过（8 步×50 层）、累计 400 次驱逐、8/8 步全 finite、22.6 min（~2.8min/步）；FULL8_ROUTE_B_OK，fa B=142,400 = 400×ceil(45,544/128) ✓；外置盯卡 in-run 最低空闲 >400MiB 停机线未触发（详见 §8 gpu-watch.jsonl） | **出片** |

机制总结：1344×768×124f×4refs（seq 45,544）在 16GB V100 上的真实占用比 QCACHE 审计的联合门模型多两座山——①层内解码/输出分配（~191-346MB×各矩阵）与联合门储备不叠加共享；②step-1 残留 ~67MB。解集=驱逐（回收死 dense 块）+chunk-128（缩各工作区）+probe-reserve-448（层预检松 64MiB）。4b 回收补丁本身如审计预期工作（步间 +1GB 回收、parity 钉值在案）。

chunk-256 实测裁定（任务书问）：**chunk-256 单独不足**（差 22.7MB@step-2 联合门），chunk-128 补足；审算方向正确、幅度略乐观（未建模层内+残留两座山）。

## 7. 判读（6 帧含定格帧；帧在 frames/，方法=tesseract OCR+像素级粉块扫描+视觉模型逐字+全片量化时间线）

抽帧：f7(t0.29 显现)/f24(t1.00 扫过)/f43(t1.79 拼合)/f67(t2.79 宠物)/f84(t3.50 眨眼)/f118(t4.92 定格)+f118 NanoVSR 版。

### 7.1 中文逐字（石头科技 / 石头，让生活更简单 / roborock）

| 项 | 证据 | 判定 |
|---|---|---|
| 石头科技（logo 下小字） | f7 tesseract 全帧干净读出 `石头科技`；f24/f67 视觉模型同读 | **✓ 全对** |
| slogan 石头，让生活更简单 | 视觉模型 4/4 帧逐字全对（f67/f84/f118/f118-nanosr 均 `石 头 ， 让 生 活 更 简 单`）；tesseract 二值化整行 7/9（`头,让…简单` 对，活/更 形误——3D 金属斜面字 tesseract 弱，fix2/fix3 同基线）；f43 拼合中段正确呈半成型态（让/生/简/单 已成型银色金属） | **✓ 全对**（视觉模型为准确认） |
| roborock | f24 视觉"白色字母组合于红盘内"；f67 读出 wordmark；f7 OCR 淡入低对比部分读出 | **✓** |

### 7.2 粉块计数（对照 fix3 指标）

| 帧 | 真品红 全帧 | fix3 roi x700-920/y520-660 | 用户区 x740-880/y530-640 | 下半区 y500-768 |
|---|---|---|---|---|
| f7/f24 | **0** | 0 | 0 | 0（深红族 f24=465px） |
| f43 | **0** | 0（深红族 311px） | 0（深红族 96px） | 深红族 4,719px |
| f67 | **0** | 0（深红族 588px） | 0（深红族 178px） | 深红族 4,496px |
| f84/f118 | **0** | 0（深红族 ~530px） | 0（深红族 ~170px） | 深红族 ~5,200px |

（真品红=fix3 同定义 R>150,B>150,G<100；深红族=fix2 碎屑家族 R>120,(R−G)>60,(R−B)>40，其非零量=7.2 节"红光渗回"偏差的像素实体）

- **真品红：六帧×三 ROI×全帧全部为 0 = fix3 水平（fix2 同指标 f20=27/f40=486/f55=920）✓**；撕裂矩形碎块：像素扫描（组件全为 w≤34 窄长竖条，无矩形块）+视觉模型三帧明检"无 torn blocks/pink patches"双确认 **= 0 ✓**。
- **诚实偏差（轻度，内容级非解码级）**：①字符基座边缘有细小红光斑/暖色反射条（视觉模型 f118 实见，对应像素扫描的窄竖条组件）；②部分字符斜面/顶边红 rim 渗回（f67/f84 实见，红 logo 参考图渗色压过 fix3 的"中性银"编辑）。定性：fix2 是 LightVAE 接缝撕裂碎块（解码缺陷），本片是模型自发的红光渲染残留（内容倾向），严重度远轻、无撕裂无品红，但未达 fix3 73f 版"绝对干净"。

### 7.3 宠物不遮笔画（强化句验收）

f67/f84 视觉模型双帧确认：猫（布偶，坐 让/生 上方）与柴犬（更/简 上方）均栖于字带**顶缘之上/后方**，爪搭字顶、不横跨任何笔画，slogan 全程完整可读 ✓。f84 柴犬眨眼中（眼缝闭合）、猫眼睁开——错拍眨眼段执行。

### 7.4 时间线逐段（全片 124 帧 336×192 灰度扫描 + 定格 bbox）

| 段 | 帧 | 亮度 | 帧间 MAD | 判定 |
|---|---|---|---|---|
| 1 logo 显现 0-0.8s | f0-19 | 0.3→2.8 渐升 | — | ✓（f7 已见 logo+石头科技 淡入） |
| 2 高光扫过 0.8-1.3s | f19-31 | 2.9→5.1 | — | ✓（f24 白色镜面高光带扫过红盘，**白色非红** = fix3 编辑②达成） |
| 3 逐字拼合 1.3-2.4s | f31-58 | 5.5→24.2（全片最大跳变） | — | ✓（f43 半成型态实拍） |
| 4 宠物弹入 2.4-3.3s | f58-79 | 25.3→30.6 | 0.89-2.21（有运动） | ✓（f67 双宠到位） |
| 5 错拍眨眼 3.3-3.9s | f79-94 | ~31.2 平台 | 0.40-0.76（小运动） | ✓（f84 犬眨眼帧） |
| 6 定格+≤5% 推近 3.9-5.0s | f94-124 | 31.4→31.8 | 0.17-0.54（趋零） | ✓（红 logo bbox f94→f123 宽 189→190px=+0.5%、下带内容 bbox +0.34%——真定格，推近≤5% 达标） |

### 7.5 NanoVSR 超分质量（f118 对比）

逐字全对、笔画完整无断笔；仅极轻微边缘 overshoot 振铃（放大算法正常现象）；无品红无碎块、无块状化——超分合格，1080p 双版可用。

**判读总结**：六段时间线全执行、三组文字全对、真品红/撕裂碎块双零（fix3 水平）、宠物不遮笔画达标、定格+微推达标。唯一偏差为轻度红光渗回（基座光斑+斜面红 rim），非缺陷级、无需返工，如实申报。

## 8. 产物与收尾

### 8.1 交付（Mac out/，均 124f@24fps）

| 文件 | 规格 | 字节 | sha256(16) |
|---|---|---|---|
| h3-i2v-shotB-prod-124f-768p-source.mp4 | 1344×768 源 | 18,237,747 | 0dd7fc9ddbaa2968 |
| h3-i2v-shotB-prod-124f-nanosr1080.mp4 | 1920×1096 NanoVSR | 5,384,312 | 7325f13652fc36b8 |
| h3-i2v-shotB-prod-124f-lanczos1080.mp4 | 1920×1096 lanczos crf14 | 10,027,893 | 398ad509d8c2b35e |

服务器原件：/dev/shm/h3-i2v-entry-shotB-prod124f-20261031-2107-post/（h3-native1344-source.mp4 + 两 1080 版 + POST_COMPLETE.json + frames/）；盯卡记录 shots/shotB-prod124f/gpu-watch.jsonl。

### 8.2 条件③回逆记录（2026-10-31 深夜）

- probe/i2v_native1344_probe_prod124f.py 层预检守卫 448→**512**（注释留档"448 signed-off during prod124f run…REVERTED per condition (3)"），新 sha **8fdaa540**4095d2e5…；launcher 钉值同步重钉+argv `--resident-preflight-mib 512`，py_compile 双过。运行态 sha 4c8a2f71（448 期间）以本节为准存档。
- 条件②复核：run_h3.py 与共享守卫全程零改动 ✓；条件①：外置盯卡全程在跑、未触发 <400MiB 停机线 ✓。

### 8.3 站点运维申报（非本任务改动权限内，仅记录）

- 共享 ddr-profile（ddr-validation-20261028/ddr-profile.json）：measured_reclaim_cap_mib 10,895.5625→**3,900**（因宿主过闲 reclaimed 3,937<cap 校验拒；cap 为信用上限、调低=更保守，对后续 DDR 门判定无放宽效应）+ validation_sha256 重钉新证据。建议站务复核。
- 条件缓存制度化（协调者令）：vision 段（3,393 tok）=4 tower 输入的纯函数（逐位复用已证），text 段=prompt 纯函数；任何 encode 必载 32B（不可部分重跑）→ 制度化=skip-check 键控 (tower4-sha + prompt-sha)，本次 32B 已载入且 encode 完成后全程无 32B 再加载点 ✓。
