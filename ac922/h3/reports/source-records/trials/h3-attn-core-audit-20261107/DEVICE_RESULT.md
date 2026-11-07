# 2026-11-07 SM70 核内候选实机结果

AC922 物理 GPU4，UUID GPU-760ce501-32f6-69b6-215b-1020da68bbfc，BDF 00000035:04:00.0，V100-SXM2-16GB，300 W。模型采样步数、LoRA 和数值精度沿用现有配方。编译过程隐藏 CUDA 设备，性能测量沿用现有 fleet_guard。测试范围为保存的同一首层 Attention 输入的两个查询窗口，没有执行整段采样。

## 完整 CUDA 编译与 SASS

| 候选 | 静态指令 | 寄存器/线程 | 栈 | 处置 |
| --- | ---: | ---: | ---: | --- |
| 已发布 fixed-Q | 4098 | 234 | 0 B | 对照 |
| 下一块 K 首片预取 | 4144 | 232 | 32 B | 出现三处 STL.128；虽然 ptxas 报告 0 bytes spill，携带的片段产生了新的本地访问，剔除 |
| Softmax 单遍 | 4432 | 234 | 0 B | softmax/PV 准备段 ISETP 由 139 增至 374，剔除 |
| 完整块掩码 | 4104 | 232 | 0 B | QK 加载指令统计不变、增加静态指令，寄存器减少未改变单 CTA 驻留，剔除 |
| PV 固定分组 | 3992 | 234 | 0 B | PV SEL 由 35 降至 3，零栈/本地访问，保留 |

四个候选均有完整 nvcc/ptxas、资源和 SASS 原件。只有 PV 固定分组进入设备执行，因此本轮无需再编一个多项组合。

## 配对窗口实验

基线二进制 SHA 为 484caa3b…9824，候选为 2c972c77…af4873。加载的首层 Q/K/V 捕获 SHA 为 7d927fcb…e3121d，K/V 长度 44,860、H56、D128。Q4096 使用原捕获窗口。Q3900 取同一捕获 Q 的前 3900 行，用于验证该查询长度；它不是新捕获的最后一个窗口。两臂始终接收相同张量。

每窗先预热 A/B，然后测 ABBA 和 BAAB。所有计时调用的实际输出均与基线比较原始 FP16 位型。

| 查询长度 | 基线中位数 | PV 固定分组中位数 | 窗口时间减少 | 两轮配对改善 |
| --- | ---: | ---: | ---: | --- |
| 4096 | 85.5125 ms | 82.1427 ms | 3.9408% | 4.1141% / 3.6219% |
| 3900 | 81.7002 ms | 78.9165 ms | 3.4072% | 3.1324% / 3.7047% |

所有输出逐位一致；两窗中候选最慢样本仍快于基线最快样本。A/B 都是 256 线程、234 寄存器/线程、84,992 B 动态共享内存、0 local bytes。守卫 PASS，运行约 11.10 秒，记录的主机 DDR 最低约 29,450 MiB。两组均通过本次至少 1% 的门。此结果不能直接当作完整层或六步视频的加速百分比。

## 合入与回滚

已将通过测试的二进制合入服务器和 Mac 生产镜像。仅替换现有 Ref768 K44860、Q4096/Q3900 固定分组分支中的模块名、二进制路径和摘要，并更新 manifest、policy 的 manifest 摘要；其余 policy 字段不变。原 fixed-Q 和 fullv2 二进制保留。

服务器回滚命令为：

```sh
/home/user1/ac922-video-a14b-research-20261024/venv/bin/python -B /home/debian/research/h3-service/trials/h3-attn-core-device-20261107T1122/promote_pv.py rollback
```

它要求 API 和 GPU 空闲，并核对生产文件仍与本次合入版本一致。回滚只恢复本次保存的三份元数据，保留全部二进制和证据。

开机时监控曾遇到 nvidia-smi 初始化查询超时。连续三次恢复到约 0.06 秒后，已归档 root 故障文件，摘要 510d3441…aeb9ed，恢复原安全监控。GPU 试验前后均 healthy/ready，未改温度、显存、ECC 或功耗设置。收尾六卡显存均为 0 MiB，GPU 模型进程为空。服务器保持开机空闲，没有启动生产常驻模型。

## 原始证据

- [SASS 筛选](device-20261107T1122/logs/SASS_SELECTION.json)
- [全部窗口样本](device-20261107T1122/windows.json)
- [守卫回执](device-20261107T1122/window-run/guard/guard-result.json)
- [合入回执](device-20261107T1122/deployment-enable.json)
- [读回核对](device-20261107T1122/deployment-readback.json)
- [收尾 GPU](device-20261107T1122/logs/gpu-after.csv)
- [回滚脚本](device-20261107T1122/promote_pv.py)

后续完整采样已验证六步状态及最终 latent 逐位一致，采样 465.374 秒，新核命中 3300/3300 次。完整记录见 [采样验收](../h3-pvgroup-fullsample-20261107/RESULT.md)。
