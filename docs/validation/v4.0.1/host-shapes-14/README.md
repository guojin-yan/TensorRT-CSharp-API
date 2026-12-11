# .14 通用 Host shape 输入验证

候选 `4.0.1-dev.20261210.14` 为 `TensorRtDynamicOutputSession` 补齐 Int32 Host shape-inference 输入。标量或一维、最多 64 个值的控制张量可经 `Run` 或 `RunMixed` 的 Host 列表提交；Session 校验 Engine Profile 值域，将载荷计入合计输入预算，并持有私有 CUDA 锁页缓冲直到执行完成。完成失败时保留缓冲供 Dispose 重试。现有 API、15 个托管目标框架和原类型化 Device 绑定语义保留。

本轮使用 Windows x64、RTX 3060 Laptop、驱动 576.02、TensorRT 10.11.0.33、CUDA 12.9.41。[候选指纹](candidate14/candidate-build.json)冻结 941 个产品文件。新增 native ABI 只接受安全句柄和有界 Int32 shape 输入，不公开 Host 指针；生产和测试 Bridge 分开编译，生产包不含故障注入入口。

| 验证 | 结果 | 证据 |
| --- | --- | --- |
| 真实 Parser / Build / Reload / GPU | 合成 Reshape 的 legacy Int32 与 V2 Int64 两种 Profile；形状 `[1,6]`、`[2,3]`、`[3,2]`、`[1,6]`，Host 数据和借用 Device 数据共 16 组逐项精确 | [实际 Core 包运行](package-core-host-shapes.json) |
| 边界和预算 | 值域、错误 Device 来源、缺名、native 名称/容量/值个数拒绝；合计 32 B 边界通过、31 B 上限在分配前拒绝，预检失败后可恢复 | [运行](package-core-host-shapes.json)、[专项测试](focused-quality-summary.json) |
| 故障生命周期 | 分配、D2H、完成等待和 detach 四类调用边界；完成失败及首次 Dispose 失败后锁页内容仍有效，重试释放后不可再读；独立结果保持不变 | [134 项实际 GPU/fault 测试](focused-quality-summary.json) |
| 既有通用路径 | 命名动态 Add/Sub、两个混合方向、caller Device/Stream、foreign context、GPU 阻塞并发 Dispose；NonZero 稳态 1,000 次、实际异步回调 1,005 次；四载荷 pinned 临时分配零 | [混合输入](package-core-mixed.json)、[动态输出](package-core-dynamic.json)、[数值传输](package-core-numeric.json) |
| Tools 原路径 | 12 条严格预算诊断，128 次公共结果失败及 128 次恢复，GPU 阻塞时并发 Dispose | [预算](package-budget-diagnostics.json)、[恢复](package-result-validation-recovery.json) |
| API 和包消费 | 15 框架 / 45 程序集与真实 4.0.0 比较通过，删除属性负向控制通过；Core/Tools 空缓存本地 Feed 独立消费；13 项运行二进制与包字节完全匹配 | [API](api/public-api-compatibility.json)、[来源核验](package-binary-provenance.json) |

TensorRT 10.11 的 legacy/V2 shape-value setter 与 getter 必须配对；实现读取 V2，必要时读取 legacy。Host tensor 的可选 component 元数据可以为零，按现有标量约定回退。这些发现已由两种 Profile 的真实运行覆盖，见[开发记录](development-findings.json)。

本机运行显式使用任务私有启动夹具注册已安装厂商库的 bin/lib 搜索目录；完整代码及 SHA 记录在二进制来源报告。未修改产品 loader，未捆绑厂商 DLL，不声称未配置目录的裸启动已通过。

这是 Tools 合同控制输入的通用基础。Tools Builder/Session 对已声明 `target_size`、`score_threshold`、`requested_max_detections`、`mask_threshold` 和 `top_k` 的接入仍未完成；需要继续实现控制 Profile、值校验、图内执行及有效控制结果校验。本轮没有 Linux 运行或官方七任务精度重跑，`.12` Linux 与 `.10` 完整精度矩阵继续保持各自版本范围。

[清理报告](final-cleanup.json)确认任务根删除 9,211 文件 / 2,562,709,358 logical bytes；API 检查目录此前已删除 4,626 文件 / 1,445,992,530 logical bytes，合计约 4.01 GB。清理前核对 E 盘绝对路径、owner、零链接和零活动任务进程；941 产品文件、2,281 原验收文件及六个用户副本哈希通过。下载、Engine、包缓存、构建、日志和启动夹具均已删除，`.codex-tmp` 为空，共享缓存及 SDK 未动。

24 个正式门禁保持 pending，第二物理 GPU 项按用户决定保留 pending，额外人工资产评审按“无需评审”记录。未创建 Tag、上传正式包或对外发布。
