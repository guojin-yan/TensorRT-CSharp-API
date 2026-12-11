using System.Collections.Generic;
using JYPPX.CudaSharp;

namespace JYPPX.TensorRtSharp;

public sealed partial class TensorRtInferenceBindings
{
    internal void AttachBorrowedInput(TensorRtEngineTensorBinding tensor, CudaMemory memory, TensorRtDims shape, int bytes)
    {
        RemoveOwnedBuffer(tensor.Name);
        _buffers[tensor.Name] = new TensorRtInferenceBuffer(tensor, memory, shape, bytes, ownsMemory: false);
    }

    internal void ForgetBorrowedInputs()
    {
        var names = new List<string>();
        foreach (KeyValuePair<string, TensorRtInferenceBuffer> pair in _buffers)
            if (!pair.Value.OwnsMemory && pair.Value.Tensor.IOMode == TensorRtIOMode.Input) names.Add(pair.Key);
        foreach (string name in names) _buffers.Remove(name);
    }
}
