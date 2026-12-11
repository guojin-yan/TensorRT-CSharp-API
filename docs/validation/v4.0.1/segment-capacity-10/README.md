# Segment 容量、输出内存与 D2H 补验

本轮补齐 R-005 的容量 50/100/300 测量。固定官方 `yolo26n-seg.pt`、Ultralytics 8.4.120 和既有图语义；产品源码仍匹配 `.10`，默认导出容量 100、最大源图 2048 和 512 MiB 输出预算均保持不变。

九组 CPU ORT/直接 `.pt` 参考和九组真实 TensorRT FP32（禁用 TF32）运行全部通过原阈值。每组预热 16、测量 256 次，使用固定的 pinned Host/Device 缓冲和同一 CUDA Stream，分别用 CUDA Event 测 H2D、执行、最终结果 D2H。

| 容量 | 实际源图尺寸 | 全部最终输出字节 | D2H P99（ms） |
| --- | --- | ---: | ---: |
| 50 | 32×32 | 52,404 | 0.137 |
| 50 | 640×640 | 20,481,204 | 3.254 |
| 50 | 2048×2048 | 209,716,404 | 32.006 |
| 100 | 32×32 | 104,804 | 0.155 |
| 100 | 640×640 | 40,962,404 | 6.341 |
| 100 | 2048×2048 | 419,432,804 | 63.798 |
| 300 | 32×32 | 314,404 | 0.165 |
| 300 | 640×640 | 122,887,204 | 18.767 |
| 300 | 1280×1280（额外有界 Profile） | 491,527,204 | 74.763 |

测量来自 Windows x64、RTX 3060 Laptop 6 GiB、驱动 576.02、TensorRT 10.11.0.33、CUDA 12.9。它们是同一机器的观测，不承诺固定延迟或跨平台速度。

容量 300 在原 2048 最大 Profile 下需 1,258,298,404 字节最终输出。当前 C# Inspector 在 native Parser/输出分配前以 `ResourceLimitExceeded: MaxTensorElements exceeded for masks` 拒绝；其元素数和总字节也都超过默认上限。该项是实际拒绝证据，没有冒充原 Profile 实跑通过。容量 300 的额外 Profile 最大为 1280，单独命名、哈希并运行，未放宽默认资源限制。

保留容量 100 作为默认的决定依据是：2048 最大源图下的最终输出仍在预算内，并有此前 C# Session 动态 Shape/资源长测，以及 `.10` 的实际包精度证据。部署模型若提高容量，应重新限定 Profile 并验收精度与资源；容量和最大源图不能独立无限增加。

Device/pinned Host 传输缓冲字节与释放计数按本次拥有的对象精确统计，九组结束后均为零。构建及执行期间的设备使用量以固定容量统计器每 10 ms 采样：它包括厂商内部和其他进程，报告的是观察到的峰值，不是精确分配 high-water mark。Python 原生测量补充 C# Session/包消费证据，不替代它们。

证据：[汇总与来源](stage-summary.json)、[完整时序/内存样本](native-runtime-summary.json)、[CPU 直接参考](export-summary.json)、[当前 C# Inspector](csharp-inspector-capacity.json)、[容量/预算原始网格](planned-capacity-budget-grid.json)。开发侧脚本位于 `eng/yolo26/segment_capacity_export.py` 与 `segment_capacity_runtime.py`，默认七任务导出未改。

依赖首次下载多次重试并超时；随后从镜像获取相同发行文件，严格匹配原锁文件 SHA256 后离线安装，见 [依赖来源](dependency-mirror-downloads.json)。版本、参考阈值和产品代码未因下载变化而改变。

所有新增文件在 E 盘任务根。已分阶段清理下载缓存/安装包、模型/图片、中间图及 Inspector 编译目录；每项测量后清理使用完的参考压缩包和 Engine；最后核对 owner、绝对路径、无链接及无运行进程后删除剩余 27,697 个文件（约 1.85 GB 逻辑文件量）。见 [最终清理](final-cleanup.json) 和 [本轮总复查](final-preservation-audit.json)。小型 JSON/测试证据、代码和六个用户副本保留。

第二物理 CUDA device 的负向亲和性测试继续按用户确认保留 pending；正式门禁未晋级，未创建 Tag 或发布包。
