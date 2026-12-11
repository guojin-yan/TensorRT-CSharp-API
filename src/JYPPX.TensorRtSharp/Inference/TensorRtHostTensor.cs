using System;

namespace JYPPX.TensorRtSharp;

/// <summary>A named typed host tensor with a concrete shape and active length. 带名称、实际 Shape 和有效长度的类型化主机张量。</summary>
public sealed class TensorRtHostTensor
{
    private readonly Array _values;
    private readonly int[] _shape;

    private TensorRtHostTensor(string name, Array values, TensorRtDims shape, int elementCount, TensorRtDataType dataType)
    {
        Name = name;
        _values = values;
        _shape = (int[])shape.Values.Clone();
        ElementCount = elementCount;
        DataType = dataType;
    }

    /// <summary>Gets the engine tensor name. 获取引擎张量名称。</summary>
    public string Name { get; }
    /// <summary>Gets a copy of the concrete shape. 获取实际 Shape 的副本。</summary>
    public TensorRtDims Shape => new TensorRtDims(_shape);
    /// <summary>Gets the active element count. 获取有效元素数。</summary>
    public int ElementCount { get; }
    /// <summary>Gets the scalar data type. 获取标量数据类型。</summary>
    public TensorRtDataType DataType { get; }
    /// <summary>Gets the active payload size in bytes. 获取有效载荷字节数。</summary>
    public long SizeInBytes => checked((long)ElementCount * (DataType == TensorRtDataType.UInt8 ? 1 : 4));

    /// <summary>Wraps a caller-owned UInt8, Int32, or Float32 input array without copying its payload. 包装调用方拥有的输入数组，不复制载荷。</summary>
    /// <param name="name">The engine input name. 引擎输入名称。</param>
    /// <param name="values">The array retained until synchronous Run returns. 保持有效至同步 Run 返回的数组。</param>
    /// <param name="shape">The concrete input shape. 实际输入 Shape。</param>
    /// <param name="elementCount">Optional active prefix length. 可选有效前缀长度。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    /// <returns>The named input descriptor. 命名输入描述。</returns>
    public static TensorRtHostTensor FromArray<T>(string name, T[] values, TensorRtDims shape, int? elementCount = null) where T : unmanaged
    {
        if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("Tensor name is required.", nameof(name));
        if (values == null) throw new ArgumentNullException(nameof(values));
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        TensorRtDataType type = TypeOf<T>();
        int count = elementCount ?? values.Length;
        if (count < 0 || count > values.Length || count != CountElements(shape, allowZero: false))
            throw new ArgumentOutOfRangeException(nameof(elementCount), "The active prefix must match the concrete input shape.");
        return new TensorRtHostTensor(name, values, shape, count, type);
    }

    /// <summary>Gets the typed managed storage; only the active prefix belongs to this tensor. 获取类型化托管存储，仅有效前缀属于本张量。</summary>
    /// <typeparam name="T">The tensor's scalar type. 张量的标量类型。</typeparam>
    /// <returns>The underlying managed array. 底层托管数组。</returns>
    /// <remarks>Session output arrays are independent of later runs and session disposal. Session 输出数组独立于后续运行及 Session 释放。</remarks>
    public T[] GetValues<T>() where T : unmanaged
    {
        if (TypeOf<T>() != DataType) throw new NotSupportedException($"Tensor '{Name}' is {DataType}, not {typeof(T).Name}.");
        return (T[])_values;
    }

    internal void Upload(TensorRtInferenceBindings bindings)
    {
        switch (DataType)
        {
            case TensorRtDataType.UInt8: bindings.CopyInputFromHost<byte>(Name, (byte[])_values, ElementCount, Shape); break;
            case TensorRtDataType.Int32: bindings.CopyInputFromHost<int>(Name, (int[])_values, ElementCount, Shape); break;
            case TensorRtDataType.Float: bindings.CopyInputFromHost<float>(Name, (float[])_values, ElementCount, Shape); break;
            default: throw new NotSupportedException("Unsupported typed input.");
        }
    }

    internal static TensorRtHostTensor Output(string name, Array values, TensorRtDims shape, TensorRtDataType type) =>
        new TensorRtHostTensor(name, values, shape, values.Length, type);

    internal static TensorRtDataType TypeOf<T>() where T : unmanaged
    {
        if (typeof(T) == typeof(byte)) return TensorRtDataType.UInt8;
        if (typeof(T) == typeof(int)) return TensorRtDataType.Int32;
        if (typeof(T) == typeof(float)) return TensorRtDataType.Float;
        throw new NotSupportedException("Host tensors support UInt8, Int32 and Float32 only.");
    }

    internal static int CountElements(TensorRtDims shape, bool allowZero)
    {
        long count = 1;
        foreach (int dimension in shape.Values)
        {
            if (dimension < 0 || (!allowZero && dimension == 0)) throw new ArgumentOutOfRangeException(nameof(shape), "A concrete shape is required.");
            count = checked(count * dimension);
        }
        if (count > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(shape), "Tensor exceeds the managed array element limit.");
        return (int)count;
    }
}
