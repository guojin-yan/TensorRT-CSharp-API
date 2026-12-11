using System;
using JYPPX.CudaSharp;

namespace JYPPX.TensorRtSharp;

/// <summary>Describes a named caller-owned device input with an explicit scalar type and shape. 描述具有显式标量类型和 Shape 的命名调用方 Device 输入。</summary>
public sealed class TensorRtDeviceTensor
{
    private readonly int[] _shape;
    private TensorRtDeviceTensor(string name, CudaMemory memory, TensorRtDims shape, TensorRtDataType type, int count)
    {
        Name = name;
        Memory = memory;
        _shape = (int[])shape.Values.Clone();
        DataType = type;
        ElementCount = count;
    }

    /// <summary>Gets the engine input name. 获取引擎输入名称。</summary>
    public string Name { get; }
    /// <summary>Gets the caller-owned CUDA allocation. 获取调用方拥有的 CUDA 分配。</summary>
    public CudaMemory Memory { get; }
    /// <summary>Gets a copy of the concrete shape. 获取实际 Shape 的副本。</summary>
    public TensorRtDims Shape => new TensorRtDims(_shape);
    /// <summary>Gets the declared scalar dtype. 获取声明的标量 dtype。</summary>
    public TensorRtDataType DataType { get; }
    /// <summary>Gets the active element count. 获取有效元素数。</summary>
    public int ElementCount { get; }
    /// <summary>Gets the active input bytes. 获取有效输入字节数。</summary>
    public long SizeInBytes => checked((long)ElementCount * (DataType == TensorRtDataType.UInt8 ? 1 : 4));

    /// <summary>Describes a caller-owned typed device input without taking ownership. 描述调用方类型化 Device 输入，不转移所有权。</summary>
    /// <param name="name">The engine input name. 引擎输入名称。</param>
    /// <param name="memory">Device storage retained through synchronous RunDevice; other streams must finish producing the data first. 保持有效至同步 RunDevice 完成的 Device 存储，其他 Stream 须先完成数据生产。</param>
    /// <param name="shape">The active concrete input shape. 有效实际输入 Shape。</param>
    /// <typeparam name="T">Byte, Int32, or Single describing the stored data. 描述存储数据的 Byte、Int32 或 Single。</typeparam>
    /// <returns>A named input descriptor. 命名输入描述。</returns>
    /// <remarks>The caller guarantees dtype and content; native checks capacity, device and CUDA context before execution. 调用方保证 dtype 和内容，native 在执行前检查容量、设备及 CUDA Context。</remarks>
    public static TensorRtDeviceTensor FromMemory<T>(string name, CudaMemory memory, TensorRtDims shape) where T : unmanaged
    {
        if (string.IsNullOrWhiteSpace(name)) throw new ArgumentException("Tensor name is required.", nameof(name));
        if (memory == null) throw new ArgumentNullException(nameof(memory));
        if (shape == null) throw new ArgumentNullException(nameof(shape));
        TensorRtDataType type = TensorRtHostTensor.TypeOf<T>();
        int count = TensorRtHostTensor.CountElements(shape, allowZero: false);
        long bytes = checked((long)count * (type == TensorRtDataType.UInt8 ? 1 : 4));
        if (bytes > memory.SizeInBytes) throw new ArgumentOutOfRangeException(nameof(memory), "Device allocation is smaller than the active tensor payload.");
        return new TensorRtDeviceTensor(name, memory, shape, type, count);
    }
}
