# GPU2后处理接线界面（候选）

状态：静态规划，没改在线服务、没跑GPU。可供主代理与输入条件/采样代理共用。

## 输入/输出

GPU sampler提交一条immutable post job，至少包含：

```json
{
  "job_id": "stable-id",
  "recipe_id": "ref2va-768-landscape-v1",
  "sampler_manifest": "/dev/shm/.../manifest.json",
  "sampler_guard": "/.../guard-result.json",
  "post_dir": "/dev/shm/...-post",
  "delivery_path": "/home/debian/research/h3-videos/...mp4"
}
```

worker从manifest/guard回读真实宽高、帧数、FPS、latent路径与SHA，不从job传参复写尺寸。检查frame tensor、audio latent的shape/bytes/hash与manifest一致后才解码。按实际manifest选择已实现且已验证shape的native LightVAE入口，声音走同一个GPU2队列；结束后以源封装、ffprobe帧数/宽高/fps、音频codec/声道/时长和完整decode作为done门，复制成片并原子写状态。失败留下job专属日志和中间结果，不覆盖同名产物。

## GPU2排队规则

encoder/refiner和视频/音频VAE都可能在GPU2产生大峰值，争同一把工作锁。只有当前持锁的工作可以向GPU2服务提交新的算子；收到最终回复后才释放。server tree/pools继续常驻，这把锁只串行重活，不能杀encoder root或全树，也不能因为worker请求失败就让watchdog重装GPU2树。

最初只把已经过完整manifest/guard的544样本提交GPU2，量出基准峰值；GPU2对该样本确认完整124帧和音轨后，再查有无现成768 latent。有768中间tensor就复用它测GPU2；否则GPU2的768解码暂列blocked-by-input-artifact，不能拿源MP4当成VAE输入复测。

## 目前确认的实现边界

- LightVAE resident worker的JSONL请求接受`expected_output_wh_t=[W,H,T]`，并以实际latent tensor shape报告输出；模型D64注意力及权重可复用。
- 现有544/landscape/portrait的request-prep bridge分别固定latent和RGB shape、哈希合同及输出几何。**只把尺寸写进worker JSON还不能让768完整接线。** GPU2旧的post executor也绑定544 bridge脚本。
- portrait/landscape各自的旧cold-post使用另一条GPU guard/load过程，表示以前通过停掉sampler腾空间；此阶段如保留仅作为单独fallback标识，不能悄悄挡住生成卡。计划的常驻路径应由GPU2 post executor收件。
- 本次盘点找到一条完整544 latent中间结果及其guard；没有在已检查的`/dev/shm`名称或持久视频目录找到可重用的768 latent tensor。MP4不是VAE latent，不能代替。

主代码owner：C GPU2解码/队列；A维护enc/refiner队列。`/dev/shm/h3-fleet-gpu2.lock`需由root在两个接口真正汇合后确定，不能各自实现一把名字相同但lock inode不同的临时锁。
