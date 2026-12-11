# 候选 .8：离线消费、文档与 TF32 调查

本轮 `4.0.1-dev.20261209.8` 的 WP9 两类负载及文档验证通过。TF32 独立实测失败，发布门禁保持 pending。没有创建 Tag 或上传正式包。

- Core 保留 15 个目标框架，Tools 仅 net8.0；核心包嵌入更新的根 README，Tools 嵌入其专用 README，均逐字节匹配源文件。四个程序集 XML 与 DocFX 站点验证通过。见 `candidate-build.json`、`embedded-readme-and-frameworks.json`、`documentation-and-cleanup.json`。
- Windows/Linux 独立 Core 包消费者均完成命名双输入双输出 Add/Sub，L=1、2、8、1 全元素精确；锁页 Float32 四种载荷均为零临时托管分配。核心消费者只引用 Core 与 Bridge。
- 官方固定 Detect 重新导出完整 UInt8 NHWC ONNX，九组 Profile、零图、横竖与噪声输入均生成 ORT 和直接 `.pt` 参考。两平台各完成冷构建、独立进程命中、损坏重建三批，每批验证 Host、Device 与行填充；旧结果跨 Run/Dispose 保持独立。见 [运行汇总](runtime-summary.json)。
- Linux 正向恢复、构建与 GPU 运行都在 `--network none`、只读根的容器中，仅有 lo 接口；两个 NuGet 缓存从不存在开始，唯一源为 E: 绑定的本地 Feed，没有源码项目引用。实际环境是 Ubuntu 22.04.5 / .NET 8.0.34 / SDK 8.0.428。Linux Bridge 用 g++11.4 编译，本地开发包使用现有带 `ubuntu24.04` 的包 ID；这不构成 Ubuntu 24.04 实测。托管 DLL 与 Windows 消费者完全一致。
- 两平台只读损坏与配置指纹变化均拒绝且不改缓存，读写重建后无退休目录。另用隔离的复制部署区分缺 Bridge、ABI999 和缺厂商库；这些负向部署与 PackageReference 消费证明分别记录。
- TF32 使用独立 key，Inspector 的 71 个层选择了含 TF32 的 tactic。Detect opt 输入对 ORT 的 score 最大误差 `0.002459287643432617`，超过 `0.001`，box IoU 约 `0.9990983`。该运行在失败处停止，没有完成九组 TF32 用例，也没有完成该失败输入的直接 `.pt` 比较。阈值保持原值，见 [TF32 失败证据](tf32-qualification-failure.json)。默认 FP32 仍禁用 TF32。

本轮产品运行时代码与 `.7` 一致，新增的是验证入口和按任务生成 `.pt` 参考的选项；没有把 `.5` 的七任务或 `.6` 的完整质量测试说成本轮重跑。完整七任务 FP32/混合 FP16 仍以 `.5` 的原始证据为准。

下载、SDK、编译/包缓存、模型、Engine 和日志均在 E: 的唯一任务根内分批回收。绝对路径、归属、链接检查和最终清理记录见 `final-cleanup-audit.json` 与 `final-cleanup-and-git-recheck.json`。保留代码、验收报告和六个用户副本。

后续仍需处理 TF32 的公开支持边界或独立精度资格、第二物理 GPU 的亲和性负向测试、资产许可维护者评审及正式发布授权；第二设备按用户确认保留 pending。
