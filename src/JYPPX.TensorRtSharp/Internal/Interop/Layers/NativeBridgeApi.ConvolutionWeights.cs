using System;
using System.Runtime.InteropServices;
using JYPPX.TensorRtSharp.Internal.Handles;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Internal.Interop;

internal static partial class NativeBridgeApi
{
    public static void CopyConvolutionWeights(TensorRtApiLine line, SafeTensorRtObjectHandle layer, bool bias, float[] destination)
    {
        GCHandle pinned = default;
        try
        {
            if (destination.Length != 0) pinned = GCHandle.Alloc(destination, GCHandleType.Pinned);
            NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_convolution_layer_copy_weights(layer, bias ? 1 : 0,
                (int)TensorRtDataType.Float, pinned.IsAllocated ? pinned.AddrOfPinnedObject() : IntPtr.Zero, new UIntPtr((uint)destination.Length)));
        }
        finally { if (pinned.IsAllocated) pinned.Free(); }
    }

    public static void SetConvolutionWeights(TensorRtApiLine line, SafeTensorRtObjectHandle layer, TensorRtWeights kernel, TensorRtWeights? bias)
    {
        using TensorRtWeights.PinnedScope kernelPinned = kernel.Pin();
        using TensorRtWeights.PinnedScope? biasPinned = PinOptionalWeights(bias);
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_convolution_layer_set_weights(layer, (int)kernel.DataType,
            kernelPinned.Pointer, new UIntPtr((uint)kernel.ElementCount), biasPinned?.Pointer ?? IntPtr.Zero, new UIntPtr((uint)(bias?.ElementCount ?? 0))));
    }
}
