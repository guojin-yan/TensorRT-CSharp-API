using System;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Internal.Handles;

namespace JYPPX.TensorRtSharp.Internal.Interop;

internal static partial class NativeBridgeApi
{
    internal static void ConfigureDynamicReadback(SafeTensorRtObjectHandle owner, long maximumBytes) =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_configure_readback(owner, checked((ulong)maximumBytes)));

    internal static void BeginDynamicReadback(SafeTensorRtObjectHandle owner, CudaStream stream) =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_begin_readback_run(owner, stream.Handle));

    internal static void ValidateDynamicReadbackStream(SafeTensorRtObjectHandle owner, CudaStream stream) =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_validate_readback_stream(owner, stream.Handle));

    internal static void ValidateDynamicReadbackInput(SafeTensorRtObjectHandle owner, TensorRtDeviceTensor tensor) =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_validate_readback_input(owner, tensor.Memory.Handle, checked((ulong)tensor.SizeInBytes)));

    internal static void CompleteDynamicReadback(SafeTensorRtObjectHandle owner) =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_complete_readback_run(owner));

    internal static TensorRtDynamicOutputCallbackCounts GetDynamicCallbackCounts(SafeTensorRtObjectHandle owner)
    {
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_get_readback_callback_counts(owner,
            out ulong synchronous, out ulong asynchronous, out ulong nondefaultStreams));
        return new TensorRtDynamicOutputCallbackCounts(synchronous, asynchronous, nondefaultStreams);
    }

    internal static TensorRtDims GetDynamicReadbackShape(SafeTensorRtObjectHandle owner, out ulong generation)
    {
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_get_readback_shape(owner, out var shape, out generation));
        return TensorRtDims.FromNative(shape);
    }

    internal static unsafe void CopyDynamicReadback<T>(SafeTensorRtObjectHandle owner, ulong generation, T[] destination) where T : unmanaged
    {
        fixed (T* pointer = destination)
            NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_copy_readback(owner, generation,
                (IntPtr)pointer, (UIntPtr)checked((ulong)destination.Length * (ulong)sizeof(T))));
    }

    internal static void PushDynamicReadbackContext(SafeTensorRtObjectHandle owner) =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_push_readback_context(owner));

    internal static void PopDynamicReadbackContext() =>
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_output_allocator_owner_pop_readback_context());
}
