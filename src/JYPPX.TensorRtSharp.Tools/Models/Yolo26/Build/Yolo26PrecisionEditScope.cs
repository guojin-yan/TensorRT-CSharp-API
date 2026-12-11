using System;
using System.Collections.Generic;
using System.Linq;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

// Owns copied replacement weights until the general build service returns.
internal sealed class Yolo26PrecisionEditScope : IDisposable
{
    private readonly List<TensorRtLayer> layers = new List<TensorRtLayer>();
    internal IReadOnlyList<string> Selected { get; private set; } = Array.Empty<string>();

    internal static Yolo26PrecisionEditScope Apply(TensorRtNetworkDefinition network, string[] exactLayers)
    {
        var scope = new Yolo26PrecisionEditScope();
        try
        {
            for (int index = 0; index < network.LayerCount; index++) scope.layers.Add(network.GetLayer(index));
            var convolutions = scope.layers.Where(layer => layer.Type == TensorRtLayerType.Convolution && !layer.Name.StartsWith("jyppx/", StringComparison.Ordinal)).ToArray();
            var selected = exactLayers.Length == 0 ? convolutions.Take(1).ToArray() : convolutions.Where(x => exactLayers.Contains(x.Name, StringComparer.Ordinal)).ToArray();
            if (selected.Length == 0 || exactLayers.Length != 0 && selected.Length != exactLayers.Length)
                throw new EngineArtifactCacheException("OutputContractMismatch", "Requested FP16 convolution names are missing or ambiguous.");
            var consumers = new Dictionary<string, List<(TensorRtLayer Layer, int Input)>>(StringComparer.Ordinal);
            foreach (var layer in scope.layers)
                for (int index = 0; index < layer.InputCount; index++)
                {
                    if (!layer.HasInputTensor(index)) continue;
                    using var input = layer.GetInput(index);
                    if (!consumers.TryGetValue(input.Name, out var entries)) consumers.Add(input.Name, entries = new List<(TensorRtLayer, int)>());
                    entries.Add((layer, index));
                }
            foreach (var layer in selected)
            {
                using var output = layer.GetOutput(0);
                if (layer.OutputCount != 1 || output.DataType != TensorRtDataType.Float || output.IsNetworkOutput)
                    throw new EngineArtifactCacheException("OutputContractMismatch", "FP16 editing requires an internal Float32 convolution output: " + layer.Name);
                string originalName = output.Name;
                var kernelInfo = layer.GetConvolutionKernelWeightsInfo();
                var biasInfo = layer.GetConvolutionBiasWeightsInfo();
                if (kernelInfo.ElementCount <= 0 || kernelInfo.ElementCount > 134217728 || biasInfo.ElementCount < 0 ||
                    biasInfo.ElementCount > 134217728 - kernelInfo.ElementCount)
                    throw new EngineArtifactCacheException("ResourceLimitExceeded", "Convolution coefficient payload exceeds 512 MiB.");
                var kernel = new float[checked((int)kernelInfo.ElementCount)];
                var bias = new float[checked((int)biasInfo.ElementCount)];
                layer.CopyConvolutionWeightsTo(kernel); layer.CopyConvolutionWeightsTo(bias, true);
                layer.SetConvolutionWeights(TensorRtWeights.FromHalfBitArray(HalfBits(kernel)), TensorRtWeights.FromHalfBitArray(HalfBits(bias)));
                for (int index = 0; index < layer.InputCount; index++)
                {
                    if (!layer.HasInputTensor(index)) continue;
                    using var input = layer.GetInput(index);
                    if (input.DataType != TensorRtDataType.Float) continue;
                    using var cast = network.AddCast(input, TensorRtDataType.Half);
                    cast.Name = layer.Name + "/precision/input-" + index + "-fp16";
                    using var half = cast.GetOutput(0);
                    layer.SetInput(index, half);
                }
                using var restore = network.AddCast(output, TensorRtDataType.Float);
                restore.Name = layer.Name + "/precision/output-fp32";
                using var restored = restore.GetOutput(0);
                if (consumers.TryGetValue(originalName, out var following))
                    foreach (var consumer in following) consumer.Layer.SetInput(consumer.Input, restored);
            }
            scope.Selected = Array.AsReadOnly(selected.Select(x => x.Name).ToArray());
            return scope;
        }
        catch { scope.Dispose(); throw; }
    }

    private static ushort[] HalfBits(float[] values)
    {
        var bits = new ushort[values.Length];
        for (int index = 0; index < values.Length; index++)
        {
            Half value = (Half)values[index];
            if (!Half.IsFinite(value)) throw new EngineArtifactCacheException("NonFiniteOutput", "Convolution coefficient cannot be represented by finite FP16.");
            bits[index] = BitConverter.HalfToUInt16Bits(value);
        }
        return bits;
    }

    public void Dispose()
    {
        for (int index = layers.Count - 1; index >= 0; index--) layers[index].Dispose();
        layers.Clear();
    }
}
