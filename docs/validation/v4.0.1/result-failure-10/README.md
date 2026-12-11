# GPU 结果校验失败后的回收验证（2026-12-10）

冻结候选 `4.0.1-dev.20261209.10` 的产品源码未变。本轮新增开发侧 Runner，在 Windows x64、RTX 3060 Laptop、驱动 576.02、CUDA 12.9、TensorRT 10.11.0.33、net8.0 上从源码快照构建，使用没有故障注入导出的生产 Bridge。它补充计划 `05` §7 第 6、9、11 项的结果解析失败路径，不替代原版本的故障注入、Linux、包消费者或七任务精度证据。

合成 Detect 合同图将 UInt8 图像均值扩展为 400 个框坐标，声明结果数为零。直接 Core GPU/D2H 控制确认黑图坐标全零、像素 1/255 的坐标分别全为 1/255；公共 `Yolo26Session.Run` 随后对非零填充抛出 `OutputContractMismatch: Box padding must be zero.`。错误来自真实 GPU 输出的校验，不是测试代码主动抛出的模拟异常。该合成图不证明官方 YOLO 正确率。

| 验证 | 实际结果 |
| --- | --- |
| 最终 5 个独立进程，每进程 64 轮、H/W=32/64/128 切换 | Host 320 次、caller-owned Device/Stream 320 次预期失败，之后 640 次同 Session 成功恢复 |
| 每次失败后的 native callback 与输出分配 | 每个输出真实回调递增；预热后 allocation count、live bytes、peak bytes 不增长，failure/in-flight 均为零 |
| 借用资源与结果 | 失败后可继续复制并同步原 Device 内存/Stream；后续 Run、Dispose 不改变保留的原始输出和公共结果；新 Session 可运行 |
| GPU 阻塞期间释放调用方包装对象并并发 Dispose | 5 个进程均等待真实 GPU 依赖解除，得到预期结果校验错误，再完成释放；输出 live count/bytes 为零 |
| 进程退出后的整卡显存补测 | 711 MiB 基线，5 轮分别 632/628/634/655/679 MiB；每轮首次连续三次采样均通过原 64 MiB 阈值，最长采样耗时约 1.047 秒 |
| 采样与清理负向控制 | 6 项通过：三次样本全部达标、阈值边界、截止时间、错误 owner、错误父目录与未核验子目录保护 |

首轮立即采样矩阵仍记录为失败：5 个功能进程全部通过，但后两轮整卡显存为 4438/5791 MiB，超过 714 MiB 基线及预设阈值。随后显存恢复约 715 MiB，原进程均已退出；瞬态来源无法确定，不能声称由外部进程引起。后续独立矩阵预先明确最多 30 秒的退出后收敛期限，保留首次及全部采样，继续使用同一 64 MiB 阈值；实际 5 轮均首次采样达标。两个矩阵分别保留，后续通过不覆盖首轮失败。

输出 owner 计数不包含 TensorRT 内部 Engine/Context 分配，整卡 `nvidia-smi` 采样包含桌面应用，也不是精确的分配高水位。第二物理 GPU 负向测试继续按用户决定 pending。正式机器门禁没有晋级。

本轮没有下载模型。ONNX、Engine、构建/包缓存和日志都位于 E 盘任务根，分阶段核对绝对路径、owner、链接和进程后删除；证据保留在本目录。最终两次临时根清理完成，`.codex-tmp` 为空。共享 SDK、缓存、原有验收文件和六个用户副本保留。

关键记录：[阶段汇总](stage-summary.json)、[原始立即采样失败](process-repeat.json)、[后续独立进程矩阵](bounded-exit-convergence/process-repeat.json)、[采样独立复核](process-sample-policy-verification.json)、[最终负向控制](process-driver-controls-final.txt)、[构建指纹](build-verification.json)、[临时根清理](final-cleanup.json)、[补充清理](final-guard-tests-cleanup.json)、[最终保全复核](final-preservation-audit.json)。
