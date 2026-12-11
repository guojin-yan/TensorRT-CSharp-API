using System;

namespace JYPPX.TensorRtSharp;

public sealed partial class TensorRtInferenceBindings
{
    /// <summary>
    /// Copies a complete UInt8, Int32, or Float32 input tensor synchronously, validating its type and concrete shape.
    /// 同步复制完整 UInt8、Int32 或 Float32 输入，校验类型与实际 Shape，复用容量足够的设备缓冲。
    /// </summary>
    /// <param name="tensorName">The engine input name. 引擎输入名称。</param>
    /// <param name="values">The caller-owned input array. 调用方拥有的输入数组。</param>
    /// <param name="runtimeShape">Optional input shape, applied before copying. 复制前设置的可选输入 Shape。</param>
    /// <typeparam name="T">Byte, Int32, or Single; other types are rejected. Byte、Int32 或 Single，其余类型拒绝。</typeparam>
    /// <returns>The binding set. 当前绑定集。</returns>
    /// <remarks>
    /// Use an explicit type argument for byte and float arrays to select the typed contract instead of the existing raw/legacy overloads.
    /// 对 byte 和 float 数组显式指定泛型参数，以选择类型化合同；原有非泛型重载保持既有语义。
    /// </remarks>
    public TensorRtInferenceBindings CopyInputFromHost<T>(string tensorName, T[] values, TensorRtDims? runtimeShape = null) where T : unmanaged
    {
        ThrowIfDisposed();
        if (values == null) throw new ArgumentNullException(nameof(values));
        return CopyInputFromHost(tensorName, values, values.Length, runtimeShape);
    }

    /// <summary>
    /// Copies the active input prefix of a reusable array; the element count must match the concrete tensor shape.
    /// 复制可复用数组的有效前缀；元素数量必须匹配输入的实际 Shape。
    /// </summary>
    /// <param name="tensorName">The engine input name. 引擎输入名称。</param>
    /// <param name="values">The caller-owned input array. 调用方拥有的输入数组。</param>
    /// <param name="elementCount">The active element count. 有效元素数。</param>
    /// <param name="runtimeShape">Optional input shape. 可选输入 Shape。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    /// <returns>The binding set. 当前绑定集。</returns>
    public TensorRtInferenceBindings CopyInputFromHost<T>(string tensorName, T[] values, int elementCount, TensorRtDims? runtimeShape = null) where T : unmanaged
    {
        ThrowIfDisposed();
        if (values == null) throw new ArgumentNullException(nameof(values));
        TensorRtEngineTensorBinding tensor = GetTensor(tensorName);
        ValidateTypedTensor<T>(tensor, TensorRtIOMode.Input);
        TensorRtDims shape = runtimeShape ?? _context.GetTensorShape(tensorName);
        int bytes = ValidateTypedShape(tensor, shape);
        int expectedCount = bytes / GetTypedElementSize<T>();
        if (elementCount < 0 || elementCount > values.Length || elementCount != expectedCount)
        {
            throw new ArgumentOutOfRangeException(nameof(elementCount),
                $"Tensor '{tensorName}' requires {expectedCount} elements for shape {shape}.");
        }
        // Validate borrowed capacity before changing the context or writing caller memory.
        if (_buffers.TryGetValue(tensorName, out TensorRtInferenceBuffer? existing) &&
            !existing.OwnsMemory && existing.Memory.SizeInBytes < bytes)
        {
            throw new InvalidOperationException($"Caller-owned buffer for tensor '{tensorName}' is too small ({bytes} bytes required).");
        }
        if (runtimeShape != null && HasDynamicDimensions(tensor.EngineShape)) SetInputShape(tensorName, shape);
        TensorRtInferenceBuffer buffer = EnsureTypedBuffer(tensor, shape, bytes);
        buffer.Memory.CopyFrom(values, elementCount);
        return this;
    }

    /// <summary>
    /// Ensures capacity for an output whose concrete shape is inferred from current inputs, retaining larger allocations.
    /// 根据当前输入推断的实际 Shape 准备输出缓冲，容量足够时保留已有分配。
    /// </summary>
    /// <param name="tensorName">The engine output name. 引擎输出名称。</param>
    /// <returns>The output buffer and its active shape/byte count. 输出缓冲及其有效 Shape、字节数。</returns>
    /// <remarks>Data-dependent unresolved outputs require an output allocator. 数据相关且尚未确定的输出需要 OutputAllocator。</remarks>
    public TensorRtInferenceBuffer EnsureOutputBuffer(string tensorName)
    {
        ThrowIfDisposed();
        TensorRtEngineTensorBinding tensor = GetTensor(tensorName);
        if (tensor.IOMode != TensorRtIOMode.Output) throw new ArgumentException("Expected an output tensor.", nameof(tensorName));
        ValidateLinearDeviceTensor(tensor);
        TensorRtDims shape = _context.GetTensorShape(tensorName);
        int bytes = ValidateTypedShape(tensor, shape);
        return EnsureTypedBuffer(tensor, shape, bytes);
    }

    /// <summary>
    /// Reads exactly the active UInt8, Int32, or Float32 output, using its actual context shape.
    /// 根据 Context 的实际 Shape 读取完整有效输出，支持 UInt8、Int32、Float32。
    /// </summary>
    /// <param name="tensorName">The engine output name. 引擎输出名称。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    /// <returns>A new array of the active elements. 包含有效元素的新数组。</returns>
    /// <remarks>The caller must complete any explicitly asynchronous enqueue before reading. 调用方须在读取前完成显式异步 Enqueue。</remarks>
    public T[] ReadOutput<T>(string tensorName) where T : unmanaged
    {
        TensorRtInferenceBuffer buffer = GetTypedOutputBuffer<T>(tensorName);
        int count = buffer.SizeInBytes / GetTypedElementSize<T>();
        T[] values = new T[count];
        buffer.Memory.CopyTo(values, count);
        return values;
    }

    /// <summary>
    /// Reads the active output into a reusable destination, leaving the unused tail unchanged.
    /// 将有效输出读入可复用目标数组，未使用的尾部保持不变。
    /// </summary>
    /// <param name="tensorName">The engine output name. 引擎输出名称。</param>
    /// <param name="destination">Caller-owned storage with at least the active element count. 容量不小于有效元素数的调用方存储。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    /// <returns>The number of elements copied. 已复制的有效元素数。</returns>
    /// <remarks>The caller must complete any explicitly asynchronous enqueue before reading. 调用方须在读取前完成显式异步 Enqueue。</remarks>
    public int ReadOutput<T>(string tensorName, T[] destination) where T : unmanaged
    {
        ThrowIfDisposed();
        if (destination == null) throw new ArgumentNullException(nameof(destination));
        TensorRtInferenceBuffer buffer = GetTypedOutputBuffer<T>(tensorName);
        int count = buffer.SizeInBytes / GetTypedElementSize<T>();
        if (destination.Length < count) throw new ArgumentOutOfRangeException(nameof(destination), $"Tensor '{tensorName}' requires {count} destination elements.");
        buffer.Memory.CopyTo(destination, count);
        return count;
    }

    private TensorRtInferenceBuffer GetTypedOutputBuffer<T>(string tensorName) where T : unmanaged
    {
        ThrowIfDisposed();
        TensorRtEngineTensorBinding tensor = GetTensor(tensorName);
        ValidateTypedTensor<T>(tensor, TensorRtIOMode.Output);
        TensorRtInferenceBuffer buffer = GetOutputBuffer(tensorName);
        TensorRtDims shape = _context.GetTensorShape(tensorName);
        int bytes = ValidateTypedShape(tensor, shape);
        if (buffer.Memory.SizeInBytes < bytes) throw new InvalidOperationException($"Output buffer for tensor '{tensorName}' is too small for its actual shape.");
        buffer.RuntimeShape = shape;
        buffer.SizeInBytes = bytes;
        return buffer;
    }

    private TensorRtInferenceBuffer EnsureTypedBuffer(TensorRtEngineTensorBinding tensor, TensorRtDims shape, int bytes)
    {
        if (_buffers.TryGetValue(tensor.Name, out TensorRtInferenceBuffer? existing))
        {
            if (existing.Memory.SizeInBytes >= bytes)
            {
                existing.RuntimeShape = shape;
                existing.SizeInBytes = bytes;
                return existing;
            }
            if (!existing.OwnsMemory) throw new InvalidOperationException($"Caller-owned buffer for tensor '{tensor.Name}' is too small ({bytes} bytes required).");
        }
        return AllocateDeviceBuffer(tensor.Name, shape, bytes);
    }

    internal static void ValidateTypedTensor<T>(TensorRtEngineTensorBinding tensor, TensorRtIOMode mode) where T : unmanaged
    {
        int size = GetTypedElementSize<T>();
        TensorRtDataType expected = typeof(T) == typeof(byte) ? TensorRtDataType.UInt8 :
            typeof(T) == typeof(int) ? TensorRtDataType.Int32 : TensorRtDataType.Float;
        if (!BitConverter.IsLittleEndian) throw new PlatformNotSupportedException("Typed tensor I/O requires little-endian host memory.");
        if (tensor.IOMode != mode) throw new ArgumentException($"Tensor '{tensor.Name}' is not an {mode} tensor.", nameof(tensor));
        if (tensor.DataType != expected) throw new NotSupportedException($"Tensor '{tensor.Name}' is {tensor.DataType}; typed {typeof(T).Name} I/O requires {expected}.");
        ValidateLinearDeviceTensor(tensor);
        if (tensor.EffectiveBytesPerComponent != size) throw new NotSupportedException($"Tensor '{tensor.Name}' component size does not match {typeof(T).Name}.");
    }

    private static void ValidateLinearDeviceTensor(TensorRtEngineTensorBinding tensor)
    {
        if (tensor.Location != TensorRtTensorLocation.Device || tensor.Format != TensorRtTensorFormat.Linear ||
            tensor.VectorizedDimension >= 0 || tensor.EffectiveComponentsPerElement != 1)
        {
            throw new NotSupportedException($"Tensor '{tensor.Name}' requires scalar linear device storage for typed I/O.");
        }
    }

    private static int GetTypedElementSize<T>() where T : unmanaged
    {
        if (typeof(T) == typeof(byte)) return sizeof(byte);
        if (typeof(T) == typeof(int)) return sizeof(int);
        if (typeof(T) == typeof(float)) return sizeof(float);
        throw new NotSupportedException("Typed tensor I/O supports only UInt8, Int32, and Float32. Half and BFloat16 require the existing raw-byte API.");
    }

    private static bool HasDynamicDimensions(TensorRtDims shape)
    {
        foreach (int value in shape.Values) if (value < 0) return true;
        return false;
    }

    internal static int ValidateTypedShape(TensorRtEngineTensorBinding tensor, TensorRtDims shape)
    {
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        if (shape.Values.Length != tensor.EngineShape.Values.Length) throw new ArgumentException($"Tensor '{tensor.Name}' rank differs from its engine shape.", nameof(shape));
        for (int i = 0; i < shape.Values.Length; i++)
        {
            int value = shape.Values[i];
            if (value <= 0 || (tensor.EngineShape.Values[i] >= 0 && tensor.EngineShape.Values[i] != value) ||
                (tensor.IOMode == TensorRtIOMode.Input &&
                ((tensor.ProfileMinShape != null && value < tensor.ProfileMinShape.Values[i]) ||
                 (tensor.ProfileMaxShape != null && value > tensor.ProfileMaxShape.Values[i]))))
            {
                throw new ArgumentOutOfRangeException(nameof(shape), $"Tensor '{tensor.Name}' shape {shape} is unresolved or outside its engine/profile range.");
            }
        }
        return shape.Values.Length == 0 ? tensor.EffectiveBytesPerComponent : EstimateTensorByteSize(tensor, shape);
    }
}
