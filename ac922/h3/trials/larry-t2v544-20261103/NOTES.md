# Larry纯文生视频最小验收样本

2026-11-03T23:48:30.819447+08:00

本次只使用文字，无图片、无参考音频。FL2VA Q4底模（不是Ref2VA），Larry v4-600 EMA strength1，作者Simple/TurboSampler，6步/shift12/3/CFG1，seed44，544×960，124帧24fps。4B只编码主代理拟定的导演prompt。台词按用户原拼写保留：“man what can i say, manba out.”。这是AI合成科比形象/说话动画，不是历史录像或历史原声。

真实GPU1完成300层主DiT调用、300次主动态AdaLN和6次FinalLayer更新；零参考只有video/audio时间行。Q4和LoRA常驻，静态折叠、chunk1024、query128、SM70 FA1均生效，fallback0。采样175.901秒。后处理prepare0.557秒、GPU2视频/音频decode14.596秒、mux2.888秒，合计18.041秒；其中LightVAE解码/像素映射8.175秒，含YUV/H264视频输出11.802秒。分项不包含装载、文本条件准备、接线调试及人工间隔，不是完整请求端到端时延。

完整124帧音视频在Mac解码通过，SHA同服务器。十个不重复时刻可见稳定人像、正面说话口型及最后表情，未见粉块。没有做逐字ASR或帧精确音画同步认证，最终请用户听看成片。无超分；输出原生544×960、H264全I帧、AAC32kHz双声道，仍用已验证NumPy BT709转换绕开PPC64旧编码路径。

守卫PASS，采样窗口峰值53°C、最低空闲显存2621MiB，ECC无新增。结束GPU1常驻ready。GPU0/3两条544参考图版本已获用户验收，已单独建立larry-ref544-v1正式源码release；768版本保留。当前统一API尚未切换，不能将三个residentready当成整套API生产上线。

修复与历史：初次queue envelope漏values（未执行GPU）；首次采样在进入主层前因无参考构造器缺audio_model_scale_override被拒绝，已仅在trial副本增加与作者F32比例一致的参数并保留原无参考布局；复用同一已准备bundle完成六步。首次post引用旧Ref2VA receipt导致拒绝，改用实际FL2VA/Larry启动凭据，仅重做post，不重新采样。所有失败和latent完整保留。后续生产post入口已接选择正确receipt，不覆盖共享原源码。

结果见RESULTS.json，原始证据见data/jobs/t2v544-kobe-001，成片及本机校验见data/media/t2v544-kobe-001。
