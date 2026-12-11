using System;
using JYPPX.CudaSharp.Internal.Handles;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.CudaSharp.Internal.Interop;

internal static partial class NativeCudaApi
{
    public static void CopyFromHost(SafeCudaMemoryHandle memory, IntPtr source, int size)
    {
        CudaNativeStatus.ThrowIfFailed(NativeMethodsCuda.jyppx_cuda_memory_copy_from_host(memory, source, (UIntPtr)size));
    }

    public static void CopyToHost(SafeCudaMemoryHandle memory, IntPtr destination, int size)
    {
        CudaNativeStatus.ThrowIfFailed(NativeMethodsCuda.jyppx_cuda_memory_copy_to_host(memory, destination, (UIntPtr)size));
    }
}
