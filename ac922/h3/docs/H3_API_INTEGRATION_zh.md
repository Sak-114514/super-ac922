# H3 视频生成 API 接入手册（最终版）

版本日期为 2026-11-07。适用范围为当前 AC922 上的 MiniMax H3 统一服务。本文给调用方使用。公开 HTTPS 入口为 [H3 服务](https://your-host.example/h3)。实际可用配方和状态以 `/v1/profiles`、`/healthz` 的返回为准。

## 1. 鉴权与最短调用链

由接入后端配置 `H3_API_KEY`，请求附带 `Authorization: Bearer <API key>`。也支持 `X-API-Key`。以下路径均相对于包含 `/h3` 的基址。

```bash
export H3_BASE='https://your-host.example/h3'
# H3_API_KEY 由业务后端的凭据配置注入
: "${H3_API_KEY:?请先配置 H3_API_KEY}"
h3() { curl -fsS -H "Authorization: Bearer $H3_API_KEY" "$@"; }

h3 "$H3_BASE/healthz"
h3 "$H3_BASE/v1/profiles"
```

健康检查需要读取返回体中的 `ready`。`HTTP 200` 表示状态查询成功，`ready: true` 才表示服务已就绪。已有批准的 Mac SSH 隧道时，也可用 `http://127.0.0.1:8765/h3`，鉴权方式相同。

常规链路是**上传参考图 → 推理导演写成稿 → 提交任务 → 查询状态 → 下载 MP4**。纯文生跳过上传。

| 方法和路径 | 用途 | 关键返回 |
|---|---|---|
| `GET /healthz` | 查看服务就绪及排队 | `ready`、`ready_workers`、`requested_workers`、`active_jobs`、`queued_jobs` |
| `GET /v1/profiles` | 查看可用配方、默认值和尺寸范围 | 以 profile ID 为键的对象。筛选 `enabled: true` |
| `POST /v1/assets` | 上传一张参考图 | `201`，返回 `asset_id`、`sha256`、`bytes`、`content_type` |
| `POST /v1/director/preview` | CPU 校验并编译结构化计划 | `200`，返回 `prompt`、`prompt_sha256`、实际几何、图号绑定和文字清单 |
| `POST /v1/jobs` | 异步创建视频任务 | `201`，返回 `job_id`、`stage`、`reused`。幂等复用时为 `200` |
| `GET /v1/jobs/{job_id}` | 查询进度、实际参数和结果 | `stage`、`effective_params`、`stage_times`、`error` 等 |
| `GET /v1/jobs/{job_id}/artifact` | 下载完成的成片 | `video/mp4`，HTTPS 网关支持 Range |
| `POST /v1/jobs/{job_id}/abort` | 请求取消 | 返回取消请求状态。已进入采样或导出时按服务安全阶段处理 |
| `POST /v1/jobs/{job_id}/retry-post` | 对满足条件的失败单续跑后处理 | `202`。仅限服务器已验证的后处理现场，且每单最多一次 |

## 2. 选择配方和时长

| `profile` | 内容模式 | 原生画布预设 | 时长 |
|---|---|---|---|
| `larry-ref544` | 参考图，1–4 张 | 960×544 或 544×960 | 请求 5–10 秒 |
| `larry-ref768` | 参考图，1–4 张 | 1344×768 或 768×1344 | 固定 124 帧 |
| `larry-t2v544` | 纯文生 | 960×544 或 544×960 | 请求 5–10 秒 |
| `larry-t2v768` | 纯文生 | 1344×768 或 768×1344 | 固定 124 帧 |

调用方最好显式传入 `profile` 和 `width`、`height`。其他 32 对齐画布按配方返回的尺寸范围校验。帧率固定 24，默认 6 步，允许整数 4–8。底模、LoRA、CFG、采样器和精度由配方管理。请求可以指定 `steps` 和 `seed`。省略 seed 时服务器随机生成。JavaScript 客户端需要逐单复现时，建议显式使用小于 `2^53` 的 seed。

544p 的实际时长按原生 `17k+5` 帧对齐。请求 5 秒对应 124 帧，10 秒对应 243 帧。页面时长和预览应读取实际 `effective_params.frames`、`fps`，成片时长以文件为准。实测 124 帧视频约 5.167 秒，带音频的 MP4 约 5.175 秒。使用 `frames` 时，导演计划也要覆盖同样的实际帧数。

## 3. 上传参考图

每次 POST 一张 PNG、JPEG 或 WebP 原始文件，最大 20 MiB。`Content-Type` 须和文件实际格式一致。

```bash
h3 -X POST "$H3_BASE/v1/assets" \
  -H 'Content-Type: image/png' \
  --data-binary @logo.png
```

保存响应里的 `asset_id`，提交时放在有序的 `refs` 数组中。数组第一张对应 `<Picture 1>`，第二张对应 `<Picture 2>`。`role` 用于描述用途，例如 `brand`、`style`、`cat`。导演计划内的资产 ID、角色和零基 `asset_order` 要与上传数组一致。素材可用于多条新任务。

## 4. 提交视频

### 推理导演直出提示词

将系统提示词文件原样交给支持图像输入的推理模型。一次调用提供用户需求、实际画布、帧数与帧率或实际时长，以及按 `refs` 排序的原图与角色。思考预算由调用方设置，响应格式选纯文本。将响应中的**最终正文**填入 `POST /v1/jobs` 的 `prompt` 字段，参考图仍通过同序 `refs` 提交。 [可复制的导演系统提示词](H3_DIRECTOR_SYSTEM_PROMPT.txt)

参考图成稿使用官方六段，纯文生成稿使用官方三段。描述用英文，屏幕文字和对白保留原文。提交前由调用方核对段落顺序、图号、动作顺序和锁字。H3 直出入口保存这份成稿供 4B 编码。 [MiniMax 官方提示词规范](https://github.com/MiniMax-AI/MiniMax-H3/blob/main/skills/h3-prompt-writing/SKILL.md)

将以下保存为 `t2v.json`。`prompt` 会作为最终提示词编码。

```json
{
  "profile": "larry-t2v544",
  "width": 960,
  "height": 544,
  "duration_seconds": 5,
  "steps": 6,
  "seed": 20261104,
  "refs": [],
  "prompt": "integrated_multimodal_description: [Shot 1] A low-angle view of a small brass robot taking one slow step across a dark tabletop under a warm desk lamp. The camera stays fixed.\n\noverall_soundscape: Quiet indoor room tone and one soft metallic footstep.\n\nnon_diegetic_music: N/A"
}
```

```bash
h3 -X POST "$H3_BASE/v1/jobs" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: your-unique-t2v-job-001' \
  --data-binary @t2v.json
```

### 可选的结构化导演计划入口

`director_plan.schema` 使用 `h3-director-plan-v1`。服务确定性编译参考图六段式或纯文生三段式。调用方负责提供计划。目前服务的线上端点执行校验和编译，短需求到计划的外部导演模型接入留在调用方。试验验证使用了一次模拟导演调用。

以下保存为 `ref-plan.json`，把两处 `REPLACE_WITH_ASSET_ID` 换成同一个实际上传 ID。计划中的区间是零基、左闭右开的帧区间。文本的字面内容来自 `locked_text`，在 `text_elements` 中要逐字相同。

```json
{
  "profile": "larry-ref768",
  "width": 768,
  "height": 1344,
  "frames": 124,
  "steps": 6,
  "seed": 482,
  "refs": [
    {"asset_id": "REPLACE_WITH_ASSET_ID", "role": "brand"}
  ],
  "director_plan": {
    "schema": "h3-director-plan-v1",
    "summary": "A quiet portrait brand display in one continuous shot.",
    "references": [
      {
        "asset_order": 0,
        "asset_id": "REPLACE_WITH_ASSET_ID",
        "role": "brand",
        "use": "the original brand emblem and letterforms",
        "description": "A centered red emblem above the brand name",
        "retention": "fully_preserved"
      }
    ],
    "subjects": [
      {
        "id": "brand",
        "asset_orders": [0],
        "description": "the original brand lockup",
        "retention": "fully_preserved",
        "preserve": ["emblem geometry", "exact lettering and line order"]
      }
    ],
    "locked_text": [{"id": "brand_zh", "text": "石头科技"}],
    "text_elements": [
      {"id": "brand_zh", "text": "石头科技", "placement": "the center line below the emblem with wide side margins", "start_frame": 0, "end_frame": 124}
    ],
    "shots": [
      {
        "start_frame": 0,
        "end_frame": 124,
        "subject_ids": ["brand"],
        "text_ids": ["brand_zh"],
        "description": "A fixed frontal portrait composition centers the emblem and the complete inscription on a black stage. Keep wide margins on both sides.",
        "beats": [
          {"start_frame": 24, "end_frame": 60, "action": "A restrained highlight moves across the dark floor while the emblem and lettering stay fixed."}
        ]
      }
    ],
    "dialogue": [],
    "soundscape": "Quiet showroom ambience.",
    "music": "N/A"
  }
}
```

```bash
# 预览只做 CPU 编译，不产生排队任务
h3 -X POST "$H3_BASE/v1/director/preview" \
  -H 'Content-Type: application/json' --data-binary @ref-plan.json

# 确定预览后提交同一份请求，服务以该计划编译 prompt
h3 -X POST "$H3_BASE/v1/jobs" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: your-unique-ref-job-001' \
  --data-binary @ref-plan.json
```

关键约束如下：

- `references` 要逐张绑定已上传图，`subjects` 用 `asset_orders` 引用。相同文件如需不同用途，也要按当前上传顺序明确对应。
- `shots` 按顺序覆盖 `[0, frames)`，镜头之间连续。`beats` 位于所属镜头内，顺序不能重叠。`subject_ids` 和 `text_ids` 都应引用已定义记录。
- 对白记录用 `subject_id`、`start_frame`、`end_frame`、`language`、`line`，可选 `delivery`。一句话须位于说话主体可见的一个镜头中。编译器生成 H3 的说话人和对白标签。
- 自由描述字段只写内容。`<Picture N>`、`[Shot N]`、`<d>`、段落标题由编译器生成。保留文字用 `locked_text`，不要把待替换占位符留在描述里。
- 纯文生计划的 `refs` 和 `director_plan.references` 为 `[]`，主体不带图源，其他镜头和锁字约束相同。编译后为 `integrated_multimodal_description`、`overall_soundscape`、`non_diegetic_music` 三段。
- 提交结构化计划时可省略 `prompt`。同时传入时，内容必须和编译结果相同。旧的普通 `director_plan` 元数据依然可存档，只有带上述 schema 的计划进入编译。

## 5. 轮询、下载和重试

```bash
JOB_ID='replace-with-returned-job-id'
h3 "$H3_BASE/v1/jobs/$JOB_ID"
# stage=done 且存在 artifact 时下载
h3 "$H3_BASE/v1/jobs/$JOB_ID/artifact" -o output.mp4
```

建议每 3–5 秒轮询一次，进入终态后停止。`stage` 的常规过程为 `queued`、`preparing`、`sampling`、`posting`、`done`。失败或终止态为 `failed`、`cancelled`、`interrupted`。保留返回的 `error` 和 `error_class` 便于排查。状态中的 `artifact` 是服务内部定位，客户端应使用 `/artifact` 路径下载。可用 `artifact_sha256` 校验下载。当前生产输出是原生 H.264 MP4 和 32 kHz 双声道 AAC。

`dryrun: true` 会保存一个 CPU 请求回执，任务可显示 `done`，同时 `executed_gpu: false` 且没有成片。只想看提示词时用 `/v1/director/preview`，这个接口连任务也不创建。

**幂等键应在发送前持久保存。** 网络超时后，用相同键和相同请求体查询或重提。服务返回同一任务。相同键改了提示词、素材或参数会返回 `409`。确实要重新生成时才用新键。服务器重启后，中断状态的采样不会自动重新执行。

`abort` 接收取消请求，具体停止点取决于任务阶段。`retry-post` 只用于已经采样成功、视频已解码、音频尚未写出的特定失败单。服务会验证该现场，接受时也不会重新采样或解码视频。普通失败请先处理错误原因，避免无条件重试。

| HTTP 状态 | 处理方式 |
|---|---|
| `400` | 修正配方、参数、参考图或请求格式 |
| `401` | 检查业务后端配置的 API key |
| `404` | 核对任务 ID。成片尚未完成时继续轮询 |
| `409` | 检查幂等键或当前任务是否允许所请求的状态变更 |
| `413` / `415` | 检查上传体积和图片类型 |
| `422` | 修正结构化导演计划，或者让 `prompt` 和编译结果一致 |
| `503` | 服务暂未就绪或正在排空。读取健康状态后再决定是否重试 |

## 6. 前后处理现状和耗时

五张生成卡常驻主 DiT/LoRA。GPU2 的 LightVAE、AudioVAE、4B语言塔／视觉塔、ClipProj，以及分开的 Ref2VA/FL2VA Larry TokenRefiner 均已常驻。它们由同一个 supervisor 串行装载，由同一个 executor 顺序处理前后处理任务。参考图 VAE 采用一次装载、按序编码本请求的参考图，完成后释放；CPU capture 和 FFmpeg 封装仍按请求执行。导演模型直接提供最终 `prompt`；4B 不改写提示词。

| 生产模块 | 当前状态 |
|---|---|
| 四个配方的 DiT | 保留已验收的 Attention、FP16 projection、写回、SiLU/FC2缩放及精确Norm/AdaLN组合；步数、精度和LoRA未改 |
| 4B 图文编码 | resident权重；每请求0–4张有序图片，tap24及图号/tags/位置重新生成，数学与原路径逐位一致 |
| ClipProj／TokenRefiner | 常驻；Ref2VA/FL2VA分别加载和校验；原始5120维条件投影仍为FP32 |
| 参考图 VAE | 四图一次装载依次编码；`--fa`不等于编码图含FlashAttention，既有图未发现该节点 |
| LightVAE | 常驻 `flash_attn_v100` D64路径，已转正SwiGLU融合和GPU YUV；本次124帧解码各有2352次attention/融合调用 |
| AudioVAE | 常驻已转正valid-taps CUDA卷积／转置卷积路径 |

2026-11-07共驻实机观察如下。表内为不同局部验收和请求，不能把各行机械相加当成新整片计时。队列负载、prompt长度、图片与缓存会影响等待时间。

| 项目 | 本次观察值 |
|---|---:|
| 四图768p完整前处理队列（含参考图VAE、CPU准备与校验） | 87.96秒 |
| 四图4B编码热请求 | 9.38秒 |
| 四图ClipProj热请求 | 0.71秒 |
| 同条件Refiner：独立进程 → 常驻热请求 | 5.79 → 1.31秒 |
| T2V544完整前处理队列 | 15.39秒 |
| 共驻LightVAE完整124帧解码 | 14.96秒 |
| 共驻AudioVAE | 2.33秒 |
| 共驻完整后处理（含搬运、编码和封装） | 21.67秒；executor外壳22.10秒 |

此次没有重跑完整主模型采样，不新增“提交到成片”速度承诺。前处理全部主要数值payload、四张参考latent及Refiner条件已对照原生产样本逐位验证，常驻编码器四图→无图→四图亦通过。Norm v2只收紧宿主装载与发布校验，沿用同一CUDA二进制，不作为新的算术提速。

GPU2本次已观察到的共驻峰值15140MiB、最低free987MiB、最高53°C，ECC无变化；保留65°C、256MiB free、300W和DDR8GiB保护。更长prompt、不同画幅和时长的峰值仍以实际请求保护及配方限制为准，没有放大已验收范围。

历史4B语言塔融合候选将K/V改为FP16，曾有0.90%的条件相对L2误差，未转正。当前常驻编码器保留原已验收语言塔数学，不使用该候选。8192-token FA窗口等历史试验也没有因此自动启用。

当前GPU YUV沿用此前验收版本。本次与11月4日旧NumPy YUV导出的比较中，约1.92亿采样有2390个相差一个码值；音频波形相同。不能把它写成全片YUV逐字节一致。本轮没有新增导出算法改动。

接口 `done` 代表文件生成及机器检查完成。品牌字形、遮挡和对白仍需检查关键帧和声音。详细回执和回滚见[生产转正记录](../trials/production-tightening-20261107/RESULT.md)。
