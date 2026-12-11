#if NETCOREAPP3_1_OR_GREATER
using System;

namespace JYPPX.TensorRtSharp;

public sealed partial class TensorRtInferenceBindings
{
    /// <summary>Synchronously copies a complete typed input span, validating dtype, layout and shape. 同步复制完整类型化输入 Span。</summary>
    /// <param name="tensorName">The engine input name. 引擎输入名称。</param>
    /// <param name="values">The caller-owned input span. 调用方拥有的输入 Span。</param>
    /// <param name="runtimeShape">Optional concrete input shape. 可选的实际输入 Shape。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    /// <returns>The binding set. 当前绑定集。</returns>
    public TensorRtInferenceBindings CopyInputFromHost<T>(string tensorName, ReadOnlySpan<T> values, TensorRtDims? runtimeShape = null) where T : unmanaged
    {
        ThrowIfDisposed();
        TensorRtEngineTensorBinding tensor = GetTensor(tensorName);
        ValidateTypedTensor<T>(tensor, TensorRtIOMode.Input);
        TensorRtDims shape = runtimeShape ?? _context.GetTensorShape(tensorName);
        int bytes = ValidateTypedShape(tensor, shape);
        if (values.Length != bytes / GetTypedElementSize<T>()) throw new ArgumentOutOfRangeException(nameof(values), $"Tensor '{tensorName}' payload does not match shape {shape}.");
        if (_buffers.TryGetValue(tensorName, out TensorRtInferenceBuffer? existing) &&
            !existing.OwnsMemory && existing.Memory.SizeInBytes < bytes)
        {
            throw new InvalidOperationException($"Caller-owned buffer for tensor '{tensorName}' is too small ({bytes} bytes required).");
        }
        if (runtimeShape != null && HasDynamicDimensions(tensor.EngineShape)) SetInputShape(tensorName, shape);
        EnsureTypedBuffer(tensor, shape, bytes).Memory.CopyFrom(values);
        return this;
    }

    /// <summary>Reads active output elements into a reusable span; unused tail elements remain unchanged. 将有效输出读入 Span，保留尾部。</summary>
    /// <param name="tensorName">The engine output name. 引擎输出名称。</param>
    /// <param name="destination">The caller-owned destination span. 调用方拥有的目标 Span。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    /// <returns>The number of elements copied. 已复制的有效元素数。</returns>
    /// <remarks>Complete any explicit asynchronous enqueue before reading. 读取前须完成显式异步 Enqueue。</remarks>
    public int ReadOutput<T>(string tensorName, Span<T> destination) where T : unmanaged
    {
        TensorRtInferenceBuffer buffer = GetTypedOutputBuffer<T>(tensorName);
        int count = buffer.SizeInBytes / GetTypedElementSize<T>();
        if (destination.Length < count) throw new ArgumentOutOfRangeException(nameof(destination), $"Tensor '{tensorName}' requires {count} elements.");
        buffer.Memory.CopyTo(destination.Slice(0, count));
        return count;
    }
}
#endif
