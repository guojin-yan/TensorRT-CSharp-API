using System;
using JYPPX.TensorRtSharp.Internal.Interop;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp;

public sealed partial class TensorRtLayer
{
    /// <summary>Copies TensorRT 10 Float32 convolution weights into caller storage. 将 TensorRT 10 Float32 卷积权重复制到调用方存储。</summary>
    /// <param name="destination">Array with exactly the kernel or bias element count. 元素数恰好等于核或偏置数量的数组。</param>
    /// <param name="bias">True copies bias, false copies kernel weights. true 复制偏置，false 复制卷积核。</param>
    /// <remarks>Call only while the parsed network is alive and no build or graph mutation is active. 仅在解析网络存活且没有构建或图修改时调用。</remarks>
    public void CopyConvolutionWeightsTo(float[] destination, bool bias = false)
    {
        if (Line != TensorRtApiLine.TensorRt10) throw new NotSupportedException("Convolution weight copying currently requires TensorRT 10.");
        if (destination == null) throw new ArgumentNullException(nameof(destination));
        TensorRtWeightsInfo info = bias ? GetConvolutionBiasWeightsInfo() : GetConvolutionKernelWeightsInfo();
        if (info.DataType != TensorRtDataType.Float || info.ElementCount != destination.LongLength || destination.LongLength > 536870912L / sizeof(float))
            throw new ArgumentException("Destination must exactly match bounded Float32 convolution weights.", nameof(destination));
        NativeBridgeApi.CopyConvolutionWeights(Line, _handle, bias, destination);
    }

    /// <summary>Replaces TensorRT 10 convolution kernel and bias with independently copied Float32 or Float16 storage. 使用独立复制的 Float32 或 Float16 存储替换 TensorRT 10 卷积核与偏置。</summary>
    /// <param name="kernel">Nonempty kernel with the original count. 与原始数量一致的非空卷积核。</param>
    /// <param name="bias">Bias with the original count, or null when the original bias is empty. 与原始数量一致的偏置；原偏置为空时可为 null。</param>
    /// <remarks>Keep this layer wrapper alive until every build using these weights completes. Do not mutate weights during a build. 保持此层包装器存活至所有使用权重的构建结束；构建期间不得修改权重。</remarks>
    public void SetConvolutionWeights(TensorRtWeights kernel, TensorRtWeights? bias = null)
    {
        if (Line != TensorRtApiLine.TensorRt10) throw new NotSupportedException("Convolution weight replacement currently requires TensorRT 10.");
        if (kernel == null) throw new ArgumentNullException(nameof(kernel));
        if ((kernel.DataType != TensorRtDataType.Float && kernel.DataType != TensorRtDataType.Half) ||
            kernel.ElementCount != GetConvolutionKernelWeightsInfo().ElementCount || kernel.ElementCount == 0 ||
            (bias?.ElementCount ?? 0) != GetConvolutionBiasWeightsInfo().ElementCount ||
            (bias != null && bias.ElementCount != 0 && bias.DataType != kernel.DataType) ||
            checked((long)kernel.Bytes.Length + (bias?.Bytes.Length ?? 0)) > 536870912L)
            throw new ArgumentException("Replacement weights must preserve bounded kernel/bias counts and use one Float32/Float16 type.");
        NativeBridgeApi.SetConvolutionWeights(Line, _handle, kernel, bias);
    }
}
