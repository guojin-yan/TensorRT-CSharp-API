#if NETCOREAPP3_1_OR_GREATER
using System;
using JYPPX.CudaSharp.Internal.Interop;

namespace JYPPX.CudaSharp;

public partial class CudaMemory
{
    /// <summary>Synchronously copies a UInt8, Int32, or Float32 span to device memory. 将类型化 Span 同步复制到设备。</summary>
    /// <param name="source">The caller-owned source span. 调用方拥有的源 Span。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    public unsafe void CopyFrom<T>(ReadOnlySpan<T> source) where T : unmanaged
    {
        ValidateTypedCount<T>(source.Length, source.Length);
        fixed (T* pointer = source)
        {
            T empty = default;
            NativeCudaApi.CopyFromHost(_handle, pointer == null ? (IntPtr)(&empty) : (IntPtr)pointer, checked(source.Length * sizeof(T)));
        }
    }

    /// <summary>Synchronously copies device memory into a UInt8, Int32, or Float32 span. 将设备数据同步复制到类型化 Span。</summary>
    /// <param name="destination">The caller-owned destination span. 调用方拥有的目标 Span。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    public unsafe void CopyTo<T>(Span<T> destination) where T : unmanaged
    {
        ValidateTypedCount<T>(destination.Length, destination.Length);
        fixed (T* pointer = destination)
        {
            T empty = default;
            NativeCudaApi.CopyToHost(_handle, pointer == null ? (IntPtr)(&empty) : (IntPtr)pointer, checked(destination.Length * sizeof(T)));
        }
    }
}
#endif
