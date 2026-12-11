namespace JYPPX.TensorRtSharp;

/// <summary>Counts the actual TensorRT allocation callback methods independently of the last diagnostic. 独立于最后诊断记录实际 TensorRT 分配回调方法次数。</summary>
public readonly struct TensorRtDynamicOutputCallbackCounts
{
    internal TensorRtDynamicOutputCallbackCounts(ulong synchronous, ulong asynchronous, ulong nondefaultStreams)
    {
        Synchronous = synchronous;
        Asynchronous = asynchronous;
        NondefaultAsyncStreams = nondefaultStreams;
    }
    /// <summary>Gets calls to reallocateOutput. 获取 reallocateOutput 调用次数。</summary>
    public ulong Synchronous { get; }
    /// <summary>Gets calls to reallocateOutputAsync, including null/default streams. 获取包含空或默认 Stream 的 reallocateOutputAsync 调用次数。</summary>
    public ulong Asynchronous { get; }
    /// <summary>Gets async callbacks carrying a nondefault stream. 获取带非默认 Stream 的异步回调次数。</summary>
    public ulong NondefaultAsyncStreams { get; }
}
