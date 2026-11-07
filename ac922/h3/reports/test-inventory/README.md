# H3测试总台账：少参考图、完整采样、完整成片与组件

整理时间：2026-11-07T18:20:30.568029+08:00。共59条聚合测试记录，16条为完整成片/完整采样/旧栈短片，其余43条是组件、CPU、编译或服务验收。只读取既有文件，没有启动服务器或新增GPU测试。

覆盖当前H3服务路线2026-11-03至11-07的已落盘验收/性能记录，以及两条明确标为旧官方LoRA的10月31日参考图历史。附59份一手报告/回执的路径与SHA索引，原样保留有过时结论的历史报告；冲突以本文后续生产验收裁决为准。不是穷尽机器上所有旧方案或全部可能参数组合，也不包含第三方仓库自带基准和重复打包副本。

## 计时读法

- **完整成片**：确实完成采样、VAE、音视频导出，并有文件/解码证据。它不等于端到端时间已测全。
- **完整采样**：六步都完成并保存latent；没有重新解码时，不能称新成片。
- **采样+后处理合计**：排除前处理、装载和排队；API queued→done才是该请求的完整交付时延。
- **历史不同prompt/参考图/步数的记录不能当严格A/B**；“一个head”“一个窗”“完整首层”“整个视频”不能互换分母。
- null/—表示未在所索引一手记录中取得该项，不是0秒。纯文生0图不是“0图参考模式”。

## 少参考图覆盖结论

| 参考图数 | 当前Larry路线的真实成片 | 范围/缺口 |
|---|---|---|
| 0 | 有 | 544p六步、544p八步、768p六步；最新全部融合后尚无新的无图整片测速 |
| 1 | 有 | 544p竖屏124帧六步、544p横屏243帧四步；未找到当前Larry单图768p完整成片 |
| 2 | 未找到成功完整成片 | 不能用CPU校验或前处理成功替代整片 |
| 3 | 未找到当前Larry五秒完整成片 | 仅找到旧官方LoRA 768p/73帧/八步约3秒短片 |
| 4 | 有 | Larry544p横屏与768p竖屏五秒；四图768p是持续性能验收基准 |

## A. Larry实际完整成片

共同设置：Ref使用Ref2VA Q4_K_M，T2V使用FL2VA Q4_K_M；Larry v4-600 EMA、strength1、作者TurboSampler/Simple12/3、CFG1、24fps。表内步数/seed逐条列出。下面10条成功+1条8192质量未过都是实际成片；最新P指数459.554秒不混入这个表。

| 测试/成片 | 图数 | 尺寸 | 帧/步/seed | 采样s | 完整后处理s | 采样+后处理s | API总s | 结论 |
|---|---|---|---|---|---|---|---|---|
| 猫狗（视频不随源码再分发） | 4 | 960×544 | 124/6/42 | 242.422 | 31.544 | 273.966 | — | COMPLETE_AV_DECODE_PASS |
| Einstein单图（视频不随源码再分发） | 1 | 544×960 | 124/6/43 | 198.218 | 18.954 | 217.172 | — | COMPLETE_AV_DECODE_PASS |
| Kobe纯文生（视频不随源码再分发） | 0 | 544×960 | 124/6/44 | 175.901 | 18.041 | 193.943 | — | COMPLETE_AV_DECODE_PASS |
| t2v768-portrait-chef（视频不随源码再分发） | 0 | 768×1344 | 124/6/481 | 418.789 | 28.238 | 447.027 | 455.524 | COMPLETE_AV_DECODE_PASS |
| ref768-portrait-museum（视频不随源码再分发） | 4 | 768×1344 | 124/6/482 | 533.916 | 26.442 | 560.358 | 644.459 | COMPLETE_AV_DECODE_PASS |
| ref544-landscape-cat10s（视频不随源码再分发） | 1 | 960×544 | 243/4/483 | 294.931 | —（仅补跑8.796） | — | 1330.663 | COMPLETE_AV_DECODE_PASS |
| t2v544-landscape-astronaut（视频不随源码再分发） | 0 | 960×544 | 124/8/484 | 217.997 | 15.343 | 233.340 | 721.218 | COMPLETE_AV_DECODE_PASS |
| ref544-portrait-cat-window（视频不随源码再分发） | 1 | 544×960 | 124/6/485 | 209.471 | 16.545 | 226.016 | 250.029 | COMPLETE_AV_DECODE_PASS |
| combined-v2+FA4096（视频不随源码再分发） | 4 | 768×1344 | 124/6/482 | 501.734 | 27.274 | 529.009 | 646.670 | COMPLETE_AV_LATENT_BITEXACT |
| 导演mock+FA8192 | 4 | 768×1344 | 124/6/482 | 512.816 | 26.717 | 539.533 | — | AV_DECODE_PASS_VISUAL_BRAND_FAIL |
| FP16投影（视频不随源码再分发） | 4 | 768×1344 | 124/6/482 | 488.488 | 26.868 | 515.355 | — | COMPLETE_AV_LATENT_BITEXACT |

### 完整请求的排队与阶段差异

| 测试 | queued→prepare排队s | prepare→sample s | sampling阶段s | posting→done s | 总s |
|---|---|---|---|---|---|
| t2v768-portrait-chef | 0.539 | 3.517 | 422.234 | 29.234 | 455.524 |
| ref768-portrait-museum | 0.524 | 78.049 | 538.770 | 27.116 | 644.459 |
| ref544-landscape-cat10s | 1.044 | 100.058 | 296.678 | 932.883 | 1330.663 |
| t2v544-landscape-astronaut | 455.441 | 20.018 | 219.665 | 26.094 | 721.218 |
| ref544-portrait-cat-window | 0.040 | 19.514 | 212.864 | 17.611 | 250.029 |
| combined-v2+FA4096 | 0.174 | 111.080 | 506.786 | 28.630 | 646.670 |

上表sampling阶段包括采样外壳/交接；与sampler自身计时会有差异。T2V544八步总721.218s中有455.441s在前处理前排队。10秒单图视频先完成243帧采样/视频解码，AudioVAE旧服务拒绝405长度后再续跑音频与封装；1330.663s包含修复/等待约15分钟，不能当正常生成基准，8.796s也不能当整段后处理。

相同四图768p旧API基准总644.459s，combined-v2一次总646.670s；后者虽然采样533.916→501.734s变快，但前处理78.049→111.080s变慢，不能宣称那次API整体变快。它们来自不同时段，不能进一步把前处理差值归咎于某一单项修改。

三个同名旧job在data/jobs里可能只是准备缓存；其实际完整采样、成片和SHA位于trials/larry-ref544-20261103/RESULTS.json、trials/larry-t2v544-20261103/RESULTS.json及data/media。不能只看准备目录就判定没有生成。

所有本地成片的本次存在性、字节数与SHA已写入JSON/CSV。这次没有重新视觉审片；质量栏沿用原始验收。8192片虽已导出124帧和AAC，但历史审查记口号被两侧裁切，不算品牌质量通过。

## B. 同一四图768p六步样本的完整采样优化链

| 版本 | 完整采样s | 比上项少s | 是否重新导出 | 数值证据 |
|---|---|---|---|---|
| 原API基准 | 533.916 | — | 有 | 后续对照基准 |
| combined-v2 + FA4096 | 501.734 | 32.182 | 有 | 六步状态及最终latent逐位 |
| Qresident + pair2 | 497.628 | 4.106 | 无本轮新导出 | 六状态/最终latent逐位 |
| FP16投影接口 | 488.488 | 9.140 | 有 | 六状态及各latent逐位；导出像素少量1码差 |
| Q/PV固定分组 | 465.374 | 23.113 | 无本轮新导出 | 六状态/最终latent逐位，3300次命中 |
| P指数 | 459.554 | 5.821 | 无本轮新导出 | 六状态/最终latent逐位，3300次命中 |

共同基准768×1344、124帧、24fps、四图、六步、seed482。各版是不同时间单次实测，不能当作多种子统计；Q/PV那一段同时包含Q与PV两项，不能全部归给PV。最新SiLU/Norm及前处理常驻没有重新跑一次完整采样。

## C. 当前组合的阶段实测及估算

四图完整前处理87.963s、最近完整采样459.554s、完整后处理21.673s相加为569.189s（9分29秒）。**这是分阶段估算，不是一次新请求端到端实测**；不含排队、模型首次装载，额外融合只能按局部结果判断，不能再填一个实测整片数字。

## D. 组件/CPU/编译/共驻测试（含失败）

| 编号 | 测试 | 原s | 新s | 范围 | 最终状态 | 限制/关键证据 |
|---|---|---|---|---|---|---|
| C01 | FA1 K/V按头连续：producer+FA | 0.097 | 0.102 | GPU_COMPONENT | NOT_PROMOTED_SLOWER | 生产形状合成输入；多producer重排；不可当整片 |
| C02 | MLP1536 初始局部 | 0.052 | 0.052 | GPU_COMPONENT | NOT_PROMOTED_WEAK_EVIDENCE | 样本2；峰值allocated1.172→1.387GB |
| C03 | MLP1536 修正局部 | 0.039 | 0.038 | GPU_COMPONENT | NOT_PROMOTED_NOT_BITEXACT | 5897行合成激活，真实Q4；相对L2=1.381e-6，maxAbs=.503906；非生产完整MLP |
| C04 | Qresident完整窗 第一批 | 0.096 | 0.088 | GPU_COMPONENT | LATER_QUALIFIED_IN_FULL_SAMPLER | 合成组件，逐位；第二批93.565→90.389ms，不能取最好批外推 |
| C05 | Q向量载入 | — | — | GPU_COMPONENT | NOT_PROMOTED_NO_STABLE_GAIN | 完整窗两批额外1.86%/0.66%，尾窗1.68%/4.42%；仅组件 |
| C06 | Q4 pair2解码折叠 tile | 0.001 | 0.000 | GPU_COMPONENT | LATER_QUALIFIED_IN_FULL_SAMPLER | 真实FC1行tile1638+尾3行，rank64；第二批.67419→.45069ms；逐位 |
| C07 | CTA轴交换 | — | — | GPU_COMPONENT | REJECTED_SLOWER | 完整/尾窗慢39.83%/36.25%；逐位 |
| C08 | flash-attention-legacy | — | — | GPU_COMPONENT | REJECTED_SLOWER_NON_BITEXACT | 慢49–73%；相对L2约1.31e-4；不替换生产FA |
| C09 | LightVAE RoPE缓存工作量 | 0.177 | 0.085 | GPU_COMPONENT | COMPONENT_ONLY_NOT_FULL_DECODE | 196tiles×12层纯RoPE；表FP16逐位，不是VAE提速50% |
| C10 | SOL全层T44860 合成操作数 | 1.027 | 0.972 | GPU_COMPONENT | REJECTED_QUALITY | 约5.31%速度改善，但输出相对L2约.7497；keep统计复用组件，不启用稀疏主体 |
| C11 | SOL统计复用T44860 | 0.014 | 0.005 | GPU_COMPONENT | PREPARATION_BITEXACT_ONLY | threshold/route逐位；不能把3.09倍预处理当Attention倍数 |
| C12 | Q/K直写真实首层 | 1.563 | 1.566 | REAL_LAYER | NOT_PROMOTED_NO_GAIN | 修复夹具释放次序后guardPASS但无收益；早期1.82%未复现 |
| C13 | Attention双CTA真实首层 | 1.565 | 1.627 | REAL_LAYER | REJECTED_SLOWER | Q64，逐位；活跃块1→2但warp总量不增，KV重复读 |
| C14 | 双CTA+K/V接力真实首层 | 1.565 | 1.740 | REAL_LAYER | REJECTED_SLOWER_SPILL | 逐位；255reg/88B本地栈，等待/重复KV增多 |
| C15 | softmax共享概率写回重排首层 | 1.569 | 1.578 | REAL_LAYER | REJECTED_SLOWER | 逐位；写P额外wavefront归零，但HMMA50.46→49.58% |
| C16 | QK固定分组真实首层 | 1.571 | 1.532 | REAL_LAYER | PROMOTED_THEN_FULL_SAMPLER | 10次首层SHA相同；QK SEL29→3，峰值228→227reg，无spill |
| C17 | PV固定分组 Q4096窗 | 0.086 | 0.082 | GPU_COMPONENT | PROMOTED_THEN_FULL_SAMPLER | Q3900窗81.7002→78.9165ms；交错两轮均过1%且逐位 |
| C18 | K首片预取/softmax单遍/完整块mask | — | — | COMPILE_SASS | REJECTED_AT_SASS_BEFORE_GPU_TIMING | 分别有32B本地栈、ISETP增139→374、加载不变/指令增加；未包装为GPU速度结果 |
| C19 | K预取按值传递 Q4096 | 0.082 | 0.083 | GPU_COMPONENT | REJECTED_SLOWER | 尾窗78.991→80.346ms；零栈但238reg与代码膨胀，逐位 |
| C20 | P指数Q4096窗 | 0.083 | 0.080 | GPU_COMPONENT | PROMOTED_AFTER_FULL_SAMPLER | 尾窗79.548→77.595ms；真实六状态/latent后续通过；不是全域位型定理 |
| C21 | Q128/Q160/Q192等独立版本 | — | — | GPU_COMPONENT | SEE_RAW_PER_VARIANT_DEVICE_RESULTS | 完整编译+组件，含spill剔除与packed/no-spill版；不把COMPLETED解释为全部速度/质量通过 |
| C22 | LightVAE D64 stride-aware抽点 | 0.002 | 0.002 | GPU_COMPONENT | NOT_PROMOTED_LATER_FULL_RGB_FAILED | 另两抽点1.896→1.807、1.887→1.813ms；早期组合曾记逐位，后来生产基底115差异，须按后续失败裁决 |
| C23 | GPU YUV打包+搬运+同x264 | 7.137 | 1.846 | FULL_EXPORT_ONLY | PROMOTED_WITH_FIXTURE_LIMIT | 同解码RGB本夹具YUV/MP4相同；其他latent旧NumPy vsGPU可能少量1码差，不能声称全域bitexact |
| C24 | LightVAE SwiGLU完整124f RGB解码 | 15.052 | 14.833 | FULL_DECODE | PROMOTED | 真实原生产FA；全RGB逐位，实际新workerYUV逐位；非主DiT整片 |
| C25 | LightVAE缩放残差 | — | — | FULL_DECODE | REJECTED_FULL_RGB_BITS | 抽点曾逐位，完整RGB失败且收益仅约.6%；未合入 |
| C26 | SiLU+FC2缩放生产完整MLP | 0.287 | 0.282 | REAL_MLP | PROMOTED | 实际就地残差/输出FP32，四对计时全部更快且逐位；原型2.35%不作最终成绩 |
| C27 | Norm+AdaLN 真实权重四span | 0.001 | 0.000 | GPU_COMPONENT | PROMOTED | 含拼接；M1/6/127/128/255/256/828/1024逐位；不是整层翻倍 |
| C28 | Norm+AdaLN实际完整首层 | 1.459 | 1.446 | REAL_LAYER | PROMOTED | 对照已含SiLU；116kernel/89720行；与MLP的不同分母不能直接相加 |
| C29 | Norm v2宿主装载收紧 | — | — | GPU_COMPONENT | PROMOTED_NO_NEW_SPEED_CLAIM | 同CUDA binary；真实4span1024行、9种shape、SHA/cache/restore通过；不新增性能百分比 |
| C30 | AudioVAE valid-taps T207 | 2.430 | 2.319 | FULL_AUDIO_DECODE | PROMOTED | 全FP32波形SHA与baseline/archive相同 |
| C31 | AudioVAE valid-taps T405 | 4.205 | 4.041 | FULL_AUDIO_DECODE | PROMOTED | 覆盖10秒音频端点，逐位 |
| C32 | CPU音频22核T207 | 2.567 | 55.453 | CPU_FULL_AUDIO | REJECTED_SLOWER_NON_BITEXACT | vsGPU331189/331200 FP32位型不同；未做CPU/GPU并行整片 |
| C33 | CPU音频22核T405 | 4.363 | 106.896 | CPU_FULL_AUDIO | REJECTED_SLOWER_NON_BITEXACT | vsGPU647996/648000位型不同 |
| C34 | CPU Python单head Attention | — | 5.384 | CPU_SINGLE_HEAD | REFERENCE_ONLY_NOT_PRODUCTION | 真实Q4096/K44860/D128；转换3.182s、softmax1.596s；277913/524288半精度位型不同 |
| C35 | CPU POWER9 VSX/OpenBLAS单head | 5.384 | 2.034 | CPU_SINGLE_HEAD | REJECTED_FOR_PRODUCTION_ATTENTION | 22核，softmax1.5437s、QK.1720、PV.1780；与GPU277898位不同；GPU约.086s计算全部56heads，非单头 |
| C36 | Refiner冷进程→常驻热 | 5.790 | 1.314 | PREPROCESS_STAGE | PROMOTED_BITEXACT | Ref→FL→Ref隔离通过；单次冷热路径，非整片77% |
| C37 | 四图4B常驻编码 | — | 9.385 | PREPROCESS_STAGE | PROMOTED_BITEXACT | 四图→零图→四图；tap+三sidecar与归档全部逐位 |
| C38 | 四图ClipProj常驻 | — | 0.707 | PREPROCESS_STAGE | PROMOTED_BITEXACT | 与原5120维条件逐位；首token sink保留 |
| C39 | 完整四图768p前处理队列 | — | 87.963 | FULL_PREPROCESS | PROMOTED_PAYLOADS_BITEXACT | 包括4图VAE、CPUcapture与校验；无DiT；主要payload和4latents逐位 |
| C40 | 完整T2V544前处理队列 | — | 15.393 | FULL_PREPROCESS | PROMOTED_PAYLOADS_BITEXACT | 最终零图指纹wrapper；无DiT |
| C41 | 共驻完整音视频后处理 | — | 21.673 | FULL_POST_ONLY | CO_RESIDENT_POST_PASS | LightVAE14.959s、audio2.326s，含搬运/编码/mux；无DiT；旧NumPy vs现GPU YUV2390/191987712点差1码 |
| C42 | 共驻显存/温度/ECC | — | — | RESIDENCY | PASS_FOR_TESTED_WORKLOAD | GPU2 peak15140MiB/free最低987MiB/最高53C/ECC0；idle9068MiB；非所有未来请求不OOM保证 |
| C43 | Nsight Attention/FC1/FC2 | — | — | PROFILER | MEASUREMENT_NOT_SPEEDUP | 代表形状合成操作数：90.405/3.487/1.894ms；HMMA50.43/83.40/76.35%；HBM9.74/19.81/26.20% |

### 不能沿用的历史PASS

LightVAE D64去复制早期抽点与组合报告曾写逐位通过；后续以真实生产基底复核发现完整RGB115处不同，因此未转正。当前保留原flash_attn_v100和已验收SwiGLU/GPU-YUV；原历史报告仍附在包内，但不得再把16.635秒D64组合当已转正速度。

GPU YUV某一夹具与NumPy输出逐位相同，不代表所有latent全域相同。共驻新回放对11月4日旧NumPy导出，191987712个YUV采样有2390个相差1个8-bit码值，音频波形相同；本轮没有改导出算法。

## E. 旧官方LoRA历史（不与Larry合并）

| 测试 | 图数 | 尺寸/帧 | 步数 | 采样 | 注意 |
|---|---|---|---|---|---|
| 官方栈三图短片 | 3 | 1344×768/73帧 | 8 | 482.000s | 旧官方LoRA与旧条件栈；73帧约3.04秒，不与Larry五秒成片混算。 |
| 官方四图五秒生产片 | 4 | 1344×768/124帧 | 8 | 约1356.000s | 原记录22.6min近似折算；encode96/VAE46/refiner13/capture约60；复用部分latent，不作为严格全新请求基准 |

## F. 失败、未测、接口与保护

- 无2图当前完整成片；无当前Larry3图五秒完整成片；最新组合的少图整片未补测。配置支持不等于每种组合已实测。
- 默认6步、允许4–8步与544p5–10秒的接口检查/CPU/dryrun不计GPU整片。024232开头的两条dryrun虽status=done，但executed_gpu=false。
- API首次验收保留六条准备失败、243帧音频长度拒绝、下载截断和修复记录，不当成六次真实采样。
- 本轮保留夹具漏v=1、ClipProj cuda/cuda:0设备别名错误、漏传payload_io模块；修正后的CPU/GPU/canonical条件回放通过。
- CPU Attention从5.384→2.034s是单head，不与GPU约.086s计算全部56heads混比；CPU音频55/107s未过速度/逐位门，未合入。
- 最新服务验收快照为五张生成卡0/1/3/4/5＋GPU2。GPU2共驻peak15140MiB、free最低987MiB、最高53C、ECC0；不是任意未来输入都不会OOM的保证。
- CPU服务suite114项：113过、1跳过；worker12、融合宿主10、Norm v1/v2各13过。历史CPU计数不相加冒充新增覆盖。
- 保护沿用65C、256MiB GPU free、ECC、300W及8GiB物理DDR。历史退出NVML残留误计不删除，生产使用已有1024MiB退出容差，不改变上述保护。

## G. 每条完整记录的一手来源与成片

- **ref544-cats-001**：[来源](../source-records/trials/larry-ref544-20261103/RESULTS.json)；历史10帧预览；原回执当时待用户验收；对白逐字未认证。 成片（视频不随源码再分发）
- **ref544-einstein-001**：[来源](../source-records/trials/larry-ref544-20261103/RESULTS.json)；历史10帧预览；原回执当时待用户验收；对白逐字未认证。 成片（视频不随源码再分发）
- **t2v544-kobe-001**：[来源](../source-records/trials/larry-t2v544-20261103/RESULTS.json)；历史10帧预览；ASR/精确口型未认证。 成片（视频不随源码再分发）
- **h3-20261104T014026-1a9adced**：[来源](../source-records/acceptance/20261104/FINAL_RESULTS.json)；五条均有历史10点预览/全音视频解码/SHA；台词/商业细字未自动认证。 成片（视频不随源码再分发）
- **h3-20261104T015213-cdad3643**：[来源](../source-records/acceptance/20261104/FINAL_RESULTS.json)；五条均有历史10点预览/全音视频解码/SHA；台词/商业细字未自动认证。 成片（视频不随源码再分发）
- **h3-20261104T015213-f995b491**：[来源](../source-records/acceptance/20261104/FINAL_RESULTS.json)；五条均有历史10点预览/全音视频解码/SHA；台词/商业细字未自动认证。 成片（视频不随源码再分发）
- **h3-20261104T014026-4a1f8e0e**：[来源](../source-records/acceptance/20261104/FINAL_RESULTS.json)；五条均有历史10点预览/全音视频解码/SHA；台词/商业细字未自动认证。 成片（视频不随源码再分发）
- **h3-20261104T015152-ebf5a4ed**：[来源](../source-records/acceptance/20261104/FINAL_RESULTS.json)；五条均有历史10点预览/全音视频解码/SHA；台词/商业细字未自动认证。 成片（视频不随源码再分发）
- **h3-20261104T121425-dab89aa6**：[来源](../source-records/trials/larry-buffer-writeback-20261104/live-integration/evidence/result.json)；六步状态及latent相同；导出像素微差，PSNR97.138dB。 成片（视频不随源码再分发）
- **h3-20261104T144943-c83f1a4d**：[来源](../source-records/trials/director-8192-20261104/evidence/result.json)；At 4.4 s brand wordmark and Chinese brand name are visible; the wide slogan is clipped by both side edges. Brand delivery quality not passed.。 产物索引：`/home/debian/research/h3-service/data/jobs/h3-20261104T144943-c83f1a4d/post/native-audio.mp4`
- **combined-v3-gpu4-20261105T072721**：[来源](../source-records/trials/combined-qresident-pair2-runner-20261105/evidence/combined-v3-gpu4-20261105T072721/RESULT.md)；六步/最终latent逐位；不冒充新成片。
- **fp16proj-20261106T055335**：[来源](../source-records/trials/fp16-projection-promote-20261106/RESULT.md)；六状态/视频音频latent逐位；全解码，9114个YUV采样差1码值。 成片（视频不随源码再分发）
- **h3-pvgroup-fullsample-20261107**：[来源](../source-records/trials/h3-pvgroup-fullsample-20261107/SUMMARY.json)；六步状态和最终latent逐位；3300/3300命中，guardPASS。
- **h3-pexp-fullsample-20261107**：[来源](../source-records/trials/h3-pexp-fullsample-20261107/SUMMARY.json)；六步状态和最终latent逐位；3300/3300命中，guardPASS。
- **official-fix2-shotB**：[来源](../source-records/historical/h3-fix2-shotb-20261031/NOTES.md)；历史中文修复样片；约3.04秒，不可当124帧。
- **official-prod124f**：[来源](../source-records/historical/h3-prod124f-20261031/NOTES.md)；历史用户验收，官方旧LoRA，非现生产速度。

## H. 原始报告索引

下列59份报告/回执原样收录；SOURCE_INDEX.json给出文件字节数和SHA。这里只归档文档和小JSON，不复制权重、latent或大视频，也没有改生产。

- [<LOCAL_SOURCE>/20261028/h3-three-gpu-replica/diagnostics/h3-fix2-shotb-20261031/NOTES.md](../source-records/historical/h3-fix2-shotb-20261031/NOTES.md)
- [<LOCAL_SOURCE>/20261028/h3-three-gpu-replica/diagnostics/h3-prod124f-20261031/NOTES.md](../source-records/historical/h3-prod124f-20261031/NOTES.md)
- [acceptance/20261104/FINAL_RESULTS.json](../source-records/acceptance/20261104/FINAL_RESULTS.json)
- [acceptance/20261104/status-t2v544-landscape-astronaut.json](../source-records/acceptance/20261104/status-t2v544-landscape-astronaut.json)
- [acceptance/20261104/status-t2v768-portrait-chef.json](../source-records/acceptance/20261104/status-t2v768-portrait-chef.json)
- [acceptance/20261104/status-v3-ref544-portrait-cat-window.json](../source-records/acceptance/20261104/status-v3-ref544-portrait-cat-window.json)
- [acceptance/20261104/status-v3-ref768-portrait-museum.json](../source-records/acceptance/20261104/status-v3-ref768-portrait-museum.json)
- [data/jobs/h3-20261104T014026-1a9adced/status.json](../source-records/data/jobs/h3-20261104T014026-1a9adced/status.json)
- [data/jobs/h3-20261104T014026-4a1f8e0e/status.json](../source-records/data/jobs/h3-20261104T014026-4a1f8e0e/status.json)
- [data/jobs/h3-20261104T015152-ebf5a4ed/status.json](../source-records/data/jobs/h3-20261104T015152-ebf5a4ed/status.json)
- [data/jobs/h3-20261104T015213-cdad3643/status.json](../source-records/data/jobs/h3-20261104T015213-cdad3643/status.json)
- [data/jobs/h3-20261104T015213-f995b491/status.json](../source-records/data/jobs/h3-20261104T015213-f995b491/status.json)
- [trials/audio-vae-cpu-overlap-20261106/RESULT.md](../source-records/trials/audio-vae-cpu-overlap-20261106/RESULT.md)
- [trials/combined-qresident-pair2-runner-20261105/evidence/combined-v3-gpu4-20261105T072721/RESULT.md](../source-records/trials/combined-qresident-pair2-runner-20261105/evidence/combined-v3-gpu4-20261105T072721/RESULT.md)
- [trials/director-8192-20261104/evidence/post-result.json](../source-records/trials/director-8192-20261104/evidence/post-result.json)
- [trials/director-8192-20261104/evidence/result.json](../source-records/trials/director-8192-20261104/evidence/result.json)
- [trials/director-8192-20261104/evidence/sampling/manifest.json](../source-records/trials/director-8192-20261104/evidence/sampling/manifest.json)
- [trials/dit-nsight-qk-device-20261106/PROFILE_RESULT.md](../source-records/trials/dit-nsight-qk-device-20261106/PROFILE_RESULT.md)
- [trials/dit-nsight-qk-device-20261106/QK_RESULT.md](../source-records/trials/dit-nsight-qk-device-20261106/QK_RESULT.md)
- [trials/fp16-projection-promote-20261106/RESULT.md](../source-records/trials/fp16-projection-promote-20261106/RESULT.md)
- [trials/h3-attn-core-audit-20261107/DEVICE_RESULT.md](../source-records/trials/h3-attn-core-audit-20261107/DEVICE_RESULT.md)
- [trials/h3-attn-next-20261107/softmax_domain/RESULT.md](../source-records/trials/h3-attn-next-20261107/softmax_domain/RESULT.md)
- [trials/h3-attn-noon-20261106/RESULT.md](../source-records/trials/h3-attn-noon-20261106/RESULT.md)
- [trials/h3-attn-noon-20261106/device_evidence/device_validation/results.json](../source-records/trials/h3-attn-noon-20261106/device_evidence/device_validation/results.json)
- [trials/h3-attn-q128-softmax-20261106/RESULT.md](../source-records/trials/h3-attn-q128-softmax-20261106/RESULT.md)
- [trials/h3-attn-qk-lifetime-20261106/RESULT.md](../source-records/trials/h3-attn-qk-lifetime-20261106/RESULT.md)
- [trials/h3-attn-two-cta-20261106/RESULT.md](../source-records/trials/h3-attn-two-cta-20261106/RESULT.md)
- [trials/h3-cpu-head-20261106/native/results/REPORT.md](../source-records/trials/h3-cpu-head-20261106/native/results/REPORT.md)
- [trials/h3-cpu-head-20261106/python-breakdown/RESULT.md](../source-records/trials/h3-cpu-head-20261106/python-breakdown/RESULT.md)
- [trials/h3-op-round2-20261107T1230/RESULT.md](../source-records/trials/h3-op-round2-20261107T1230/RESULT.md)
- [trials/h3-pexp-fullsample-20261107/RESULT.md](../source-records/trials/h3-pexp-fullsample-20261107/RESULT.md)
- [trials/h3-pexp-fullsample-20261107/SUMMARY.json](../source-records/trials/h3-pexp-fullsample-20261107/SUMMARY.json)
- [trials/h3-pvgroup-fullsample-20261107/RESULT.md](../source-records/trials/h3-pvgroup-fullsample-20261107/RESULT.md)
- [trials/h3-pvgroup-fullsample-20261107/SUMMARY.json](../source-records/trials/h3-pvgroup-fullsample-20261107/SUMMARY.json)
- [trials/h3-sol-sm70-integration-20261105/evidence/EXPERIMENT_SUMMARY.json](../source-records/trials/h3-sol-sm70-integration-20261105/evidence/EXPERIMENT_SUMMARY.json)
- [trials/larry-buffer-writeback-20261104/live-integration/REPORT.md](../source-records/trials/larry-buffer-writeback-20261104/live-integration/REPORT.md)
- [trials/larry-buffer-writeback-20261104/live-integration/evidence/post-result.json](../source-records/trials/larry-buffer-writeback-20261104/live-integration/evidence/post-result.json)
- [trials/larry-buffer-writeback-20261104/live-integration/evidence/result.json](../source-records/trials/larry-buffer-writeback-20261104/live-integration/evidence/result.json)
- [trials/larry-ref544-20261103/RESULTS.json](../source-records/trials/larry-ref544-20261103/RESULTS.json)
- [trials/larry-t2v544-20261103/RESULTS.json](../source-records/trials/larry-t2v544-20261103/RESULTS.json)
- [trials/local-speed-20261104/benchmark/FINAL_COMPONENT_REPORT.md](../source-records/trials/local-speed-20261104/benchmark/FINAL_COMPONENT_REPORT.md)
- [trials/local-speed-20261104/mlp-profile/evidence/corrected-summary.json](../source-records/trials/local-speed-20261104/mlp-profile/evidence/corrected-summary.json)
- [trials/local-speed-20261104/vae/REPORT.md](../source-records/trials/local-speed-20261104/vae/REPORT.md)
- [trials/local-speed-20261104/vae/evidence/gpu2-integration-smoke-005/REPORT.md](../source-records/trials/local-speed-20261104/vae/evidence/gpu2-integration-smoke-005/REPORT.md)
- [trials/local-speed-20261104/vae/evidence/gpu2-pair-001-failure/REPORT.md](../source-records/trials/local-speed-20261104/vae/evidence/gpu2-pair-001-failure/REPORT.md)
- [trials/local-speed-20261104/vae/evidence/gpu2-pair-002/REPORT.md](../source-records/trials/local-speed-20261104/vae/evidence/gpu2-pair-002/REPORT.md)
- [trials/next-3-candidates-20261104/NIGHT_FINAL_REPORT.md](../source-records/trials/next-3-candidates-20261104/NIGHT_FINAL_REPORT.md)
- [trials/operator-loop-20261107/RESULT.md](../source-records/trials/operator-loop-20261107/RESULT.md)
- [trials/operator-loop-20261107/SUMMARY.json](../source-records/trials/operator-loop-20261107/SUMMARY.json)
- [trials/production-tightening-20261107/RESULT.md](../source-records/trials/production-tightening-20261107/RESULT.md)
- [trials/production-tightening-20261107/canonical-prepare-result.json](../source-records/trials/production-tightening-20261107/canonical-prepare-result.json)
- [trials/production-tightening-20261107/canonical-t2v-result.json](../source-records/trials/production-tightening-20261107/canonical-t2v-result.json)
- [trials/production-tightening-20261107/co-resident-memory.json](../source-records/trials/production-tightening-20261107/co-resident-memory.json)
- [trials/production-tightening-20261107/co-resident-post-result.json](../source-records/trials/production-tightening-20261107/co-resident-post-result.json)
- [trials/production-tightening-20261107/encoder-replay-v3/receipt.json](../source-records/trials/production-tightening-20261107/encoder-replay-v3/receipt.json)
- [trials/production-tightening-20261107/fusion/hook-result.json](../source-records/trials/production-tightening-20261107/fusion/hook-result.json)
- [trials/production-tightening-20261107/resident-replay-v1/receipt.json](../source-records/trials/production-tightening-20261107/resident-replay-v1/receipt.json)
- [trials/ref-unified-rollout-20261105/evidence/live-20261105/RESULT.md](../source-records/trials/ref-unified-rollout-20261105/evidence/live-20261105/RESULT.md)
- [trials/vae-component-replay-20261106/RESULT.md](../source-records/trials/vae-component-replay-20261106/RESULT.md)

## Source publication note

This is a sanitized source/evidence export. Original and published report hashes are kept separately in SOURCE_INDEX.json. Private prompts/media, credentials and model weights are not redistributed. This historical ledger is not a claim of current server availability.
