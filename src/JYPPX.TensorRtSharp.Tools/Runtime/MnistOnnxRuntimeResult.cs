using System;
using System.Collections.Generic;
using System.Text;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Result of one model-specific MNIST ONNX execution.
/// 一次 MNIST ONNX 模型专用执行的结果。
/// </summary>
public sealed class MnistOnnxRuntimeResult
{
    /// <summary>Creates mnist onnx runtime result from the supplied values.</summary>
    public MnistOnnxRuntimeResult(
        bool success,
        bool skipped,
        string state,
        TensorRtApiLine tensorRtLine,
        string modelPath,
        string inputPath,
        string enginePath,
        string modelSha256,
        string inputSha256,
        string preprocessedInputSha256,
        string engineSha256,
        bool parsed,
        bool engineSaved,
        bool engineFileRoundTrip,
        bool inferenceRan,
        bool outputMatch,
        int expectedDigit,
        int predictedDigit,
        float confidence,
        float minimumConfidence,
        string inputTensorName,
        int[] inputShape,
        string inputDataType,
        string outputTensorName,
        int[] outputShape,
        string outputDataType,
        float[] logits,
        float[] probabilities,
        float? elapsedMilliseconds,
        string skipReason,
        string normalizedCommandLine,
        MnistRuntimeEnvironment? environment,
        IReadOnlyList<string> logLines)
    {
        Success = success;
        Skipped = skipped;
        State = state ?? string.Empty;
        TensorRtLine = tensorRtLine;
        ModelPath = modelPath ?? string.Empty;
        InputPath = inputPath ?? string.Empty;
        EnginePath = enginePath ?? string.Empty;
        ModelSha256 = modelSha256 ?? string.Empty;
        InputSha256 = inputSha256 ?? string.Empty;
        PreprocessedInputSha256 = preprocessedInputSha256 ?? string.Empty;
        EngineSha256 = engineSha256 ?? string.Empty;
        Parsed = parsed;
        EngineSaved = engineSaved;
        EngineFileRoundTrip = engineFileRoundTrip;
        InferenceRan = inferenceRan;
        OutputMatch = outputMatch;
        ExpectedDigit = expectedDigit;
        PredictedDigit = predictedDigit;
        Confidence = confidence;
        MinimumConfidence = minimumConfidence;
        InputTensorName = inputTensorName ?? string.Empty;
        InputShape = inputShape ?? Array.Empty<int>();
        InputDataType = inputDataType ?? string.Empty;
        OutputTensorName = outputTensorName ?? string.Empty;
        OutputShape = outputShape ?? Array.Empty<int>();
        OutputDataType = outputDataType ?? string.Empty;
        Logits = logits ?? Array.Empty<float>();
        Probabilities = probabilities ?? Array.Empty<float>();
        ElapsedMilliseconds = elapsedMilliseconds;
        SkipReason = skipReason ?? string.Empty;
        NormalizedCommandLine = normalizedCommandLine ?? string.Empty;
        Environment = environment;
        LogLines = logLines ?? Array.Empty<string>();
    }

    /// <summary>Gets success.</summary>
    public bool Success { get; }

    /// <summary>Gets whether the operation was skipped, with its reason recorded separately.</summary>
    public bool Skipped { get; }

    /// <summary>Gets state.</summary>
    public string State { get; }

    /// <summary>Gets tensor rt line.</summary>
    public TensorRtApiLine TensorRtLine { get; }

    /// <summary>Gets model path.</summary>
    public string ModelPath { get; }

    /// <summary>Gets input path.</summary>
    public string InputPath { get; }

    /// <summary>Gets engine path.</summary>
    public string EnginePath { get; }

    /// <summary>Gets model sha256.</summary>
    public string ModelSha256 { get; }

    /// <summary>Gets the SHA256 of imported timing-cache bytes.</summary>
    public string InputSha256 { get; }

    /// <summary>Gets preprocessed input sha256.</summary>
    public string PreprocessedInputSha256 { get; }

    /// <summary>Gets engine sha256.</summary>
    public string EngineSha256 { get; }

    /// <summary>Gets whether the native ONNX parser accepted the model.</summary>
    public bool Parsed { get; }

    /// <summary>Gets whether serialized engine output was written.</summary>
    public bool EngineSaved { get; }

    /// <summary>Gets whether an engine file was serialized and independently reloaded.</summary>
    public bool EngineFileRoundTrip { get; }

    /// <summary>Gets whether inference was actually executed.</summary>
    public bool InferenceRan { get; }

    /// <summary>Gets whether the performed output comparison matched its reference.</summary>
    public bool OutputMatch { get; }

    /// <summary>Gets expected digit.</summary>
    public int ExpectedDigit { get; }

    /// <summary>Gets predicted digit.</summary>
    public int PredictedDigit { get; }

    /// <summary>Gets confidence.</summary>
    public float Confidence { get; }

    /// <summary>Gets minimum confidence.</summary>
    public float MinimumConfidence { get; }

    /// <summary>Gets input tensor name.</summary>
    public string InputTensorName { get; }

    /// <summary>Gets input shape.</summary>
    public int[] InputShape { get; }

    /// <summary>Gets input data type.</summary>
    public string InputDataType { get; }

    /// <summary>Gets output tensor name.</summary>
    public string OutputTensorName { get; }

    /// <summary>Gets output shape.</summary>
    public int[] OutputShape { get; }

    /// <summary>Gets output data type.</summary>
    public string OutputDataType { get; }

    /// <summary>Gets logits.</summary>
    public float[] Logits { get; }

    /// <summary>Gets probabilities.</summary>
    public float[] Probabilities { get; }

    /// <summary>Gets elapsed milliseconds.</summary>
    public float? ElapsedMilliseconds { get; }

    /// <summary>Gets skip reason.</summary>
    public string SkipReason { get; }

    /// <summary>Gets normalized command line.</summary>
    public string NormalizedCommandLine { get; }

    /// <summary>Gets normalized command sha256.</summary>
    public string NormalizedCommandSha256 => HashText(NormalizedCommandLine);

    /// <summary>Gets environment.</summary>
    public MnistRuntimeEnvironment? Environment { get; }

    /// <summary>Gets log lines.</summary>
    public IReadOnlyList<string> LogLines { get; }

    /// <summary>Gets the evidence category assigned to this record.</summary>
    public string ProofClassification => Skipped
        ? "dependency-probe-only"
        : InferenceRan && OutputMatch && Confidence >= MinimumConfidence
            ? "real-model-runtime"
            : InferenceRan
                ? "runtime-output-mismatch"
                : "build-only";

    /// <summary>Gets is real model runtime proof.</summary>
    public bool IsRealModelRuntimeProof => string.Equals(ProofClassification, "real-model-runtime", StringComparison.Ordinal);

    /// <summary>Gets is package consumer runtime proof.</summary>
    public bool IsPackageConsumerRuntimeProof => false;

    /// <summary>Gets can publish publicly.</summary>
    public bool CanPublishPublicly => false;

    /// <summary>Gets can close release issue.</summary>
    public bool CanCloseReleaseIssue => false;

    /// <summary>Gets the limits on claims supported by this record.</summary>
    public string ProofBoundary =>
        "real-model-runtime requires external ONNX inference, validated MNIST digit output, and minimum confidence; " +
        "this source-tree execution is not package-consumer-runtime, post-publish proof, or release authorization.";

    private static string HashText(string value)
    {
        return MnistOnnxRuntimeService.ComputeSha256(Encoding.UTF8.GetBytes(value ?? string.Empty));
    }
}
