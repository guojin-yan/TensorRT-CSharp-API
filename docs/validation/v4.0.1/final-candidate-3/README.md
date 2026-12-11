# 本地候选 4.0.1-dev.20261209.3

本候选保留实际打包、隔离消费与失败历史，不是正式发布证明。Core 保留 15 个框架；Tools 完整 XML 与实际包内容已审计。完整 ProjectQuality 为 2357 通过、2 个 opt-in GPU 测试跳过、0 失败；运行结果及临时联接移除见 `project-quality-final-summary.json`。

Windows/Linux 的 FP32、混合 FP16 Profile 各 35 例均通过直接 ORT 和固定 `.pt` 比较。扩展输入每平台、每精度各 28 例：Linux 两精度与 Windows FP32 通过；Windows FP16 Classify 失败，其余六项通过。`windows-seven-extended-direct-fp16.json` 必须保持 failed。

`windows-classification-policy-sweep.json` 与 `candidate3-classification-policy-sweep.json` 定位到默认首卷积 Half 的平台敏感误差。Windows 的最大分类 score 误差为 0.0054713786，超出原阈值 0.005；固定 n 最终特征卷积 `/model.10/conv/conv/Conv` 在 Windows/Linux 分别为 0.00090393424 / 0.0006543398，九个 Profile/扩展输入均满足阈值。源码据此修正默认策略，后续 `.4` 候选仍须重新验收，不用本报告替代。

生命周期报告验证真实 foreign Context、借用输入和 Stream、预算拒绝、并发 Run 拒绝及阻塞执行中的 Dispose 等待。另一物理 GPU 的亲和性负向仍为 `pending-single-gpu`。Windows public Session 长测含 Detect 10000 次及 Semantic/Depth/Segment 各 1000 次，输出 allocator 的存活分配在 Dispose 后归零；这些计数不涵盖 TensorRT 内部全部分配。

`legacy-core-400-application-compatibility.json` 证明当前应用源码可只消费旧 Core 4.0.0 与两个 OpenCV 包：零 ProjectReference，编译零警告，两个托管自检通过，缺少 Tools 的 YOLO26 入口明确拒绝。它不是旧模型 GPU 运行证据；其临时消费目录已清理。YoloVision `.3` 的七任务 GPU 复验因前述精度失败未执行，包隔离报告的 runtimeValidated 保持 false。

六个用户副本文件保留。24 项计划发布门禁未因本候选晋级；未创建 Tag 或对外发布。
