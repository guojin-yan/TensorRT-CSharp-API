using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Contains copied runtime inputs, outputs, timing samples and reference comparisons.</summary>
public sealed class OnnxEngineRuntimeArtifactData
{
    /// <summary>Creates onnx engine runtime artifact data from the supplied values.</summary>
    public OnnxEngineRuntimeArtifactData(
        string tensorName,
        IReadOnlyList<int> shape,
        int inputElementCount,
        int outputElementCount,
        IReadOnlyList<float> inputPreview,
        IReadOnlyList<float> outputPreview,
        string executionSummary,
        byte[] rawOutputBytes,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        TensorName = tensorName ?? string.Empty;
        Shape = shape ?? Array.Empty<int>();
        InputElementCount = inputElementCount;
        OutputElementCount = outputElementCount;
        InputPreview = inputPreview ?? Array.Empty<float>();
        OutputPreview = outputPreview ?? Array.Empty<float>();
        ExecutionSummary = executionSummary ?? string.Empty;
        RawOutputBytes = rawOutputBytes ?? Array.Empty<byte>();
        TimingSamplesMilliseconds = timingSamplesMilliseconds ?? Array.Empty<float>();
        OutputTensors = CreateLegacyOutputTensors(
            TensorName,
            Shape,
            OutputElementCount,
            OutputPreview,
            RawOutputBytes);
    }

    private OnnxEngineRuntimeArtifactData(
        IReadOnlyList<OnnxEngineRuntimeInputArtifact> inputTensors,
        IReadOnlyList<OnnxEngineRuntimeOutputArtifact> outputTensors,
        OnnxEngineReferenceValidationArtifact referenceValidation,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds)
    {
        InputTensors = inputTensors?.ToArray() ?? Array.Empty<OnnxEngineRuntimeInputArtifact>();
        InputElementCount = InputTensors.Sum(static input => input.ElementCount);
        InputPreview = InputTensors.FirstOrDefault()?.Preview ?? Array.Empty<float>();
        OutputTensors = outputTensors?.ToArray() ?? Array.Empty<OnnxEngineRuntimeOutputArtifact>();
        ReferenceValidation = referenceValidation ?? OnnxEngineReferenceValidationArtifact.NotRequested;
        ExecutionSummary = executionSummary ?? string.Empty;
        TimingSamplesMilliseconds = timingSamplesMilliseconds ?? Array.Empty<float>();

        OnnxEngineRuntimeOutputArtifact? primary = OutputTensors.FirstOrDefault();
        TensorName = primary?.TensorName ?? string.Empty;
        Shape = primary?.Shape ?? Array.Empty<int>();
        OutputElementCount = primary?.ElementCount ?? 0;
        OutputPreview = primary?.Preview ?? Array.Empty<float>();
        RawOutputBytes = CombineRawOutputs(OutputTensors);
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineRuntimeArtifactData Empty { get; } = new OnnxEngineRuntimeArtifactData(
        string.Empty,
        Array.Empty<int>(),
        0,
        0,
        Array.Empty<float>(),
        Array.Empty<float>(),
        string.Empty,
        Array.Empty<byte>(),
        Array.Empty<float>());

    /// <summary>Captures identity-model inputs, outputs and timing samples.</summary>
    public static OnnxEngineRuntimeArtifactData CreateIdentityOutput(
        string tensorName,
        IReadOnlyList<int> shape,
        IReadOnlyList<float> inputValues,
        IReadOnlyList<float> outputValues,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        return new OnnxEngineRuntimeArtifactData(
            tensorName,
            shape,
            inputValues?.Count ?? 0,
            outputValues?.Count ?? 0,
            Preview(inputValues),
            Preview(outputValues),
            executionSummary,
            ToBytes(outputValues),
            timingSamplesMilliseconds ?? Array.Empty<float>());
    }

    /// <summary>Summarizes one captured runtime output tensor.</summary>
    public static OnnxEngineRuntimeArtifactData CreateOutputSummary(
        string tensorName,
        IReadOnlyList<int> shape,
        int inputElementCount,
        IReadOnlyList<float> outputValues,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        return new OnnxEngineRuntimeArtifactData(
            tensorName,
            shape,
            inputElementCount,
            outputValues?.Count ?? 0,
            Array.Empty<float>(),
            Preview(outputValues),
            executionSummary,
            ToBytes(outputValues),
            timingSamplesMilliseconds ?? Array.Empty<float>());
    }

    /// <summary>Summarizes captured runtime output tensors.</summary>
    public static OnnxEngineRuntimeArtifactData CreateOutputSummaries(
        int inputElementCount,
        IReadOnlyList<float> inputValues,
        IReadOnlyList<OnnxEngineRuntimeOutputArtifact> outputTensors,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        return new OnnxEngineRuntimeArtifactData(
            inputElementCount <= 0
                ? Array.Empty<OnnxEngineRuntimeInputArtifact>()
                : new[]
                {
                    new OnnxEngineRuntimeInputArtifact(
                        string.Empty,
                        Array.Empty<int>(),
                        inputElementCount,
                        Preview(inputValues),
                        ToBytes(inputValues),
                        "legacy-unspecified",
                        string.Empty)
                },
            outputTensors,
            OnnxEngineReferenceValidationArtifact.NotRequested,
            executionSummary,
            timingSamplesMilliseconds);
    }

    /// <summary>Combines captured runtime tensors and their reference-validation results.</summary>
    public static OnnxEngineRuntimeArtifactData CreateRuntimeEvidence(
        IReadOnlyList<OnnxEngineRuntimeInputArtifact> inputTensors,
        IReadOnlyList<OnnxEngineRuntimeOutputArtifact> outputTensors,
        OnnxEngineReferenceValidationArtifact referenceValidation,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        return new OnnxEngineRuntimeArtifactData(
            inputTensors,
            outputTensors,
            referenceValidation,
            executionSummary,
            timingSamplesMilliseconds);
    }

    internal static OnnxEngineRuntimeArtifactData CreateBenchmarkOnly(
        int inputElementCount,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        return new OnnxEngineRuntimeArtifactData(
            string.Empty,
            Array.Empty<int>(),
            inputElementCount,
            0,
            Array.Empty<float>(),
            Array.Empty<float>(),
            executionSummary,
            Array.Empty<byte>(),
            timingSamplesMilliseconds ?? Array.Empty<float>());
    }

    internal static OnnxEngineRuntimeArtifactData CreateBenchmarkOnly(
        IReadOnlyList<OnnxEngineRuntimeInputArtifact> inputTensors,
        string executionSummary,
        IReadOnlyList<float>? timingSamplesMilliseconds = null)
    {
        return new OnnxEngineRuntimeArtifactData(
            inputTensors,
            Array.Empty<OnnxEngineRuntimeOutputArtifact>(),
            OnnxEngineReferenceValidationArtifact.NotRequested,
            executionSummary,
            timingSamplesMilliseconds);
    }

    /// <summary>Gets the exact engine tensor name.</summary>
    public string TensorName { get; }

    /// <summary>Gets tensor dimension extents in tensor order.</summary>
    public IReadOnlyList<int> Shape { get; }

    /// <summary>Gets input element count.</summary>
    public int InputElementCount { get; }

    /// <summary>Gets output element count.</summary>
    public int OutputElementCount { get; }

    /// <summary>Gets input preview.</summary>
    public IReadOnlyList<float> InputPreview { get; }

    /// <summary>Gets output preview.</summary>
    public IReadOnlyList<float> OutputPreview { get; }

    /// <summary>Gets execution summary.</summary>
    public string ExecutionSummary { get; }

    /// <summary>Gets the captured output byte payload, when requested.</summary>
    public byte[] RawOutputBytes { get; }

    /// <summary>Gets raw benchmark timing samples in milliseconds.</summary>
    public IReadOnlyList<float> TimingSamplesMilliseconds { get; }

    /// <summary>Gets input tensors.</summary>
    public IReadOnlyList<OnnxEngineRuntimeInputArtifact> InputTensors { get; } = Array.Empty<OnnxEngineRuntimeInputArtifact>();

    /// <summary>Gets output tensors.</summary>
    public IReadOnlyList<OnnxEngineRuntimeOutputArtifact> OutputTensors { get; }

    /// <summary>Gets reference validation.</summary>
    public OnnxEngineReferenceValidationArtifact ReferenceValidation { get; } = OnnxEngineReferenceValidationArtifact.NotRequested;

    /// <summary>Gets whether captured runtime output passed the performed validation.</summary>
    public bool OutputValidated => ReferenceValidation.Requested && ReferenceValidation.Completed && ReferenceValidation.Passed;

    /// <summary>Gets whether runtime output data is available.</summary>
    public bool HasOutput => OutputTensors.Any(static output => output.ElementCount > 0 && output.Preview.Count > 0);

    /// <summary>Gets whether raw output bytes were captured.</summary>
    public bool HasRawOutput => RawOutputBytes.Length > 0;

    private static IReadOnlyList<float> Preview(IReadOnlyList<float>? values)
    {
        if (values == null || values.Count == 0)
        {
            return Array.Empty<float>();
        }

        return values.Take(8).ToArray();
    }

    private static byte[] ToBytes(IReadOnlyList<float>? values)
    {
        if (values == null || values.Count == 0)
        {
            return Array.Empty<byte>();
        }

        float[] floats = values.ToArray();
        byte[] bytes = new byte[checked(floats.Length * sizeof(float))];
        Buffer.BlockCopy(floats, 0, bytes, 0, bytes.Length);
        return bytes;
    }

    private static IReadOnlyList<OnnxEngineRuntimeOutputArtifact> CreateLegacyOutputTensors(
        string tensorName,
        IReadOnlyList<int> shape,
        int outputElementCount,
        IReadOnlyList<float> outputPreview,
        byte[] rawOutputBytes)
    {
        if (outputElementCount <= 0 && (rawOutputBytes == null || rawOutputBytes.Length == 0))
        {
            return Array.Empty<OnnxEngineRuntimeOutputArtifact>();
        }

        return new[]
        {
            new OnnxEngineRuntimeOutputArtifact(
                tensorName,
                shape,
                outputElementCount,
                outputPreview,
                rawOutputBytes)
        };
    }

    private static byte[] CombineRawOutputs(IReadOnlyList<OnnxEngineRuntimeOutputArtifact> outputTensors)
    {
        int length = checked(outputTensors.Sum(static output => output.RawBytes.Length));
        byte[] combined = new byte[length];
        int offset = 0;
        foreach (OnnxEngineRuntimeOutputArtifact output in outputTensors)
        {
            Buffer.BlockCopy(output.RawBytes, 0, combined, offset, output.RawBytes.Length);
            offset += output.RawBytes.Length;
        }

        return combined;
    }
}
