# GPU2已有latent的解码接口

准备入口在 post_existing_native_samples.py。新manifest依据其generation recipe读取canonical recipes.json；只要是已启用配方、符合该配方像素范围的32对齐宽高，即按manifest中video/packed/audio latent shape生成VideoVAE请求，不锁死在544/768三个尺寸。基座SHA、实际LoRA文件SHA、任务、NFE、shift和图数都必须与配方一致。没有profile ID的历史run仍走三个旧shape bridge兼容路径。准备阶段只处理CPU文件和校验，不联系GPU。

## 三段调用

在AC922的私有树里使用同一个任务目录。每个输出目录只能用一次：

    PY=/home/user1/ac922-video-a14b-research-20261024/venv/bin/python
    RUN=/dev/shm/m3-resident-<job-id>
    GUARD=/home/debian/research/resident-sampler-20261101/guards/<matching-run>
    OUT=/home/debian/research/h3-fleet-20261102/post/prepared/<job-id>

    $PY /home/debian/research/h3-fleet-20261102/post/post_existing_native_samples.py       --run "$RUN" --guard "$GUARD" --output "$OUT"       --lightvae-sock /dev/shm/h3-fleet-lightvae.sock       --audio-sock /dev/shm/h3-fleet-audio.sock --prepare-only

    $PY /home/debian/research/h3-fleet-20261102/post/post_existing_native_samples.py       --prepared-json "$OUT/prepared.json" --decode-only

    $PY /home/debian/research/h3-fleet-20261102/post/post_existing_native_samples.py       --decoded-json "$OUT/decoded.json" --mux-only

第一步会从本次任务的manifest和PASS guard生成VideoVAE输入、LightVAE请求、AudioVAE条件和SHA记录。第二步只调用已启动的GPU2 resident LightVAE与AudioVAE服务，持有共享锁；解码完成即释放锁并写decoded.json。第三步只用CPU把native视频与声音封装，验证尺寸、帧数、FPS、采样率和声道，写最终结果。

视频使用H264 CRF0 all-intra作为lossless native输出，不resize、不超分；AudioVAE输出AAC 32kHz stereo。不另开一个LightVAE权重副本。准备阶段的目录和文件SHA都由任务ID唯一绑定，失败后保留文件并换新目录，不覆盖原样本。

## GPU2服务的归属

private_pool.py是现有LightVAE pool的独立副本，D64 decoder与权重SHA检查相同。它按下面路径作为GPU2守卫树中的一个子服务启动；AudioVAE也由同一守卫树持有：

    CUDA_VISIBLE_DEVICES=$GPU2_UUID       $PY /home/debian/research/h3-fleet-20261102/post/private_pool.py       --sock /dev/shm/h3-fleet-lightvae.sock       --log-dir /home/debian/research/h3-fleet-20261102/post/logs

    /home/debian/research/resident-services-20261102/bin/build-audio-serve/h3-audio-vae-probe-serve       --audio-vae /home/user1/ac922-h3-sdcpp-20261024/models/minimax_h3_audio_vae_fp32.safetensors       --latent-prefix /dev/shm/not-a-job --output-prefix /dev/shm/not-a-job       --threads 4 --sock /dev/shm/h3-fleet-audio.sock

这两条只表示守卫树中的子进程参数；启动门、DDR检查、UUID绑定和看护由主代理集成进统一GPU2 supervisor。不要从交互终端分别启动它们。请求解码错误会返回给当前任务并保留现场；worker进程崩溃最多重启一次供后续请求，不会用同一个输入自动重试。mux不持GPU2锁，可以进入独立CPU队列。

目前这三种旧样本已完成CPU prepare-only。尚无GPU2解码峰值数据。GPU2 CPU-bound门为node0+8不低于8192MiB，启动DDR门为11000MiB，根守卫还维持256MiB显存线；先测544p，再测已有768横和竖latent，出现decode OOM本任务立即停止并记录。
