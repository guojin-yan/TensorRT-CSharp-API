using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Internal.Handles;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Internal.Interop;

internal static partial class NativeBridgeApi
{
    internal static void SetHostShapeInput(SafeTensorRtObjectHandle context, string name, CudaPinnedMemory memory, int count)
    {
        ValidateTensorName(name);
        using Utf8Interop.Utf8StringScope nameUtf8 = Utf8Interop.ToNativeString(name);
        NativeStatus.ThrowIfFailed(NativeMethodsTensorRt.jyppx_trt10_execution_context_set_host_shape_input(
            context, nameUtf8.Pointer, memory.Handle, new System.UIntPtr(checked((uint)count))));
    }
}
