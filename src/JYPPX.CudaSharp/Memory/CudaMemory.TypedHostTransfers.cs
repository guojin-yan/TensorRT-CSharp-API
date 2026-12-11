using System;
using JYPPX.CudaSharp.Internal.Interop;

namespace JYPPX.CudaSharp;

public partial class CudaMemory
{
    /// <summary>
    /// Synchronously copies the requested prefix of a UInt8, Int32, or Float32 array to device memory.
    /// 将 UInt8、Int32 或 Float32 数组的指定前缀同步复制到设备内存，无中间数组。
    /// </summary>
    /// <param name="source">The caller-owned source array. 调用方拥有的源数组。</param>
    /// <param name="elementCount">The number of elements to copy. 要复制的元素数。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    public unsafe void CopyFrom<T>(T[] source, int elementCount) where T : unmanaged
    {
        if (source == null) throw new ArgumentNullException(nameof(source));
        ValidateTypedCount<T>(elementCount, source.Length);
        fixed (T* pointer = source)
        {
            T empty = default;
            NativeCudaApi.CopyFromHost(_handle, pointer == null ? (IntPtr)(&empty) : (IntPtr)pointer, checked(elementCount * sizeof(T)));
        }
    }

    /// <summary>
    /// Synchronously copies device memory into the requested prefix of a UInt8, Int32, or Float32 array.
    /// 将设备内存同步复制到 UInt8、Int32 或 Float32 目标数组的指定前缀，其余元素不变。
    /// </summary>
    /// <param name="destination">The caller-owned destination array. 调用方拥有的目标数组。</param>
    /// <param name="elementCount">The number of elements to copy. 要复制的元素数。</param>
    /// <typeparam name="T">Byte, Int32, or Single. Byte、Int32 或 Single。</typeparam>
    public unsafe void CopyTo<T>(T[] destination, int elementCount) where T : unmanaged
    {
        if (destination == null) throw new ArgumentNullException(nameof(destination));
        ValidateTypedCount<T>(elementCount, destination.Length);
        fixed (T* pointer = destination)
        {
            T empty = default;
            NativeCudaApi.CopyToHost(_handle, pointer == null ? (IntPtr)(&empty) : (IntPtr)pointer, checked(elementCount * sizeof(T)));
        }
    }

    private unsafe void ValidateTypedCount<T>(int elementCount, int arrayLength) where T : unmanaged
    {
        if (typeof(T) != typeof(byte) && typeof(T) != typeof(int) && typeof(T) != typeof(float))
        {
            throw new NotSupportedException("Typed CUDA transfers support only UInt8, Int32, and Float32 in native byte order.");
        }
        if (!BitConverter.IsLittleEndian)
        {
            throw new PlatformNotSupportedException("Typed CUDA transfers require little-endian host memory.");
        }
        if (elementCount < 0 || elementCount > arrayLength)
        {
            throw new ArgumentOutOfRangeException(nameof(elementCount));
        }
        ValidateCount(checked(elementCount * sizeof(T)), nameof(elementCount));
    }
}
