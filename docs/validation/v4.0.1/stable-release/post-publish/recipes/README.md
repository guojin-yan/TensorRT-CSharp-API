# 4.0.1 发布后验证复现

这些脚本使用任务专属 E 盘目录，执行前核对 `owner.txt`。所有缓存、下载、Engine 和构建输出均定向该目录。源码、固定上游清单和锁定依赖仍来自正式仓库；脚本不会安装 NVIDIA 厂商运行库。

本次任务目录已完成归并，原路径不再存在。重放时须先在 E 盘建立新的任务目录及其归属标记，并同步调整脚本内的绝对路径、Attempt 和本机厂商运行库目录，不能直接重复执行已清理的旧路径。

- `prepare-public-consumer-assets.ps1`：从固定上游及依赖哈希准备七任务 ONNX 与 direct `.pt` 原始图像参考。本次导出实际完成后，direct `.pt` 步骤另行执行；脚本随后合并了这一步，不能把合并后的文本当作旧进程的执行记录。实际结果见上一层 `asset-preparation.json`、`exports` 和 `direct-pytorch-reference.json`。
- `test-public-consumers.ps1 -Kind core -Attempt 2`：独立 Core 公开包 GPU 消费。该次已通过；原目录已用完并移入手动删除目录，不直接在同一目录重复运行。
- `test-public-consumers.ps1 -Kind tools`：Tools 发布后从空缓存恢复 Core、Bridge、Tools，先运行通用数值回归，再运行七任务 FP32-no-TF32 与显式 mixed-FP16 图像验证。数值及两种精度的七任务均已通过，本次新建 14 个 Engine，并验证其缓存重载。
- `audit-publication.ps1`：只读查询公开 Release、Tag 及 20 个预期 NuGet 包的 nuspec，保存版本、源码提交与附件清单。全部 20 包已公开；没有下载整个包矩阵。
- `wait-tools-public-and-test.ps1`：依据公共源的 nuspec 与实际 Range GET 下载可用性等待 Tools，然后启动独立消费者。首次 HEAD 探针产生的误判及修正过程另有原始记录。
- `preserve-public-tools-evidence.ps1`：两种精度全部通过后核对 Engine、ONNX、Inspector 哈希和精度，保留 14 份缓存元数据及图像路径、参考比较、负向检查汇总，不保留 Engine/ONNX 二进制。
- `write-post-publish-gates.ps1`：根据完整的公开包消费、数值回归、七任务、来源和历史发布门禁证据生成两个发布后门禁的独立记录。
- `finalize-local-cleanup.ps1`：公开消费、七任务及文档部署均完成后，再次核对绝对路径、归属、活动进程及六份副本，把最终任务目录移入同一 E 盘手动删除目录；同盘移动不释放磁盘空间。

Core 与 Tools 消费脚本使用上一层 `consumer-loader-fixture.json` 中核对哈希的原始 fixture bytes，显式设置本机既有 TensorRT/CUDA/cuDNN DLL 搜索目录；这不构成裸启动资格，也不覆盖产品 Bridge。复现时需相应安装目录可用，并选择新的消费者 Attempt 编号及专属临时目录。
