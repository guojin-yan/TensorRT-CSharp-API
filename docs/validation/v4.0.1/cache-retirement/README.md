# 缓存旧条目回收：4.0.1-dev.20261209.7

本轮复现并修复 WP2 缓存重建留下 `.replaced-*` 的资源增长。原实现对一个 1 MiB 合成载荷连续重建四次，留下四个旧条目、4196212 字节；修复后的相同实验每次均为零。原始前后报告及首次失败的 20 项测试都保留。

新条目保留 `.owner`，读写策略在同一 key 锁内回收属于本库的旧条目和 staging，成功发布后立即释放旧 Engine。可完整验证的旧版条目在重建时取得归属标记；无法确认归属或包含未知文件的旧目录保留供调用方审查。ReadOnly 不清理、不修复，也不接受未列入 manifest 的资产。公开 API 和 identity schema 2 保留。

| 验收 | 实际结果 |
| --- | --- |
| 源码缓存单测 | 修改前 12 失败、8 通过；修改后 20 项全部通过，含连续重建、损坏修复、发布前后文件状态、ReadOnly、不明文件及旧版条目 |
| Windows 实际包 | 按 Tools CI 的筛选执行 78 项，全部通过；CI 同时补入上一轮缓存指纹回归 |
| Linux 实际包 | 已有 Ubuntu 22.04 镜像、SDK 8.0.428/runtime 8.0.34、禁网、只读根文件系统，缓存/指纹/合同解析共 67 项通过，无跳过 |
| 真实 GPU 缓存 | Windows、TensorRT 10.11/CUDA 12.9、RTX 3060 Laptop；16 项检查、19 个独立进程，15 次 GPU 推理与 4 次预期拒绝；连续三次真实重建无旧 Engine 残留 |
| 独立 Core | `.7` 空包缓存、本地 Feed、两个 PackageReference、无 Tools；命名 Add/Sub 在 L=1、2、8、1 全部元素精确，锁页 Float32 复制保持零中间分配 |
| 包与来源 | Core 15 框架、Tools net8.0、XML/README/符号及精确依赖通过；940 个产品文件与打包快照一致，托管打包与 Windows 消费者零警告 |

GPU 夹具是 4182 字节、依赖图像输入的合成 ONNX，经过真实 Parser/Builder/Serialize/Reload/Run；不代表官方 YOLO 精度验收。恢复测试重建发布中断后的文件状态，没有宣称在两次 rename 之间实际终止进程。七任务/精度/长测仍按 `.5` 版本证据，完整 ProjectQuality 按 `.6` 的完整轮次和环境补验记录；本轮没有重复这些矩阵，也没有把旧结果当作 `.7` 实测。Linux 本轮是纯托管测试，不扩大计划 Ubuntu 24.04 GPU 基线的声明。

Linux 首次启动因 .NET Named Mutex 尝试创建 `/root/.dotnet` 失败。系统调用记录定位为只读根上的 EROFS，在 `/root` 与 `/tmp` 提供有上限的 RAM tmpfs 后通过，没有修改 HOME 或安装到系统盘。SDK、NuGet、构建及日志都在 E: 挂载目录；Docker 的 20480 字节挂载点目录元数据随容器删除。invariant globalization 产生 65 行测试宿主 NETSDK1188 locale 警告，未隐瞒为零警告；原生桥的既有警告另见来源审计。

每批验证后核对绝对路径、归属和链接再清理；原始用户文件、六个副本和验收 JSON/TRX 保留。清理汇总见 `final-cleanup-and-git-recheck.json`。未创建 Tag、上传正式包或对外发布，24 个机器门禁没有晋级。第二设备测试遵循用户确认继续 pending，许可处置评审和正式发布授权仍待维护者。

后续根 README 的开发说明属于文档更新，没有改变 `.7` 的运行时代码。已打包 `.7` 的 README 保留其历史内容；下一次打包须纳入新文档。差异见 `../completion-audit/documentation-delta-after-candidate7.json`，不重新解释本轮打包来源。
