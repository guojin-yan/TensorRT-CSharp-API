using System;
using System.Globalization;
using System.Linq;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Options for the model-specific MNIST ONNX runtime path.
/// MNIST ONNX 模型专用运行路径的选项。
/// </summary>
public sealed class MnistOnnxRuntimeOptions
{
    /// <summary>Creates mnist onnx runtime options from the supplied values.</summary>
    public MnistOnnxRuntimeOptions(
        TensorRtApiLine tensorRtLine,
        string onnxPath,
        string inputPgmPath,
        int expectedDigit,
        string saveEnginePath,
        string exportReportPath,
        string exportOutputPath,
        string exportPreprocessedInputPath,
        ulong workspaceBytes,
        float minimumConfidence)
    {
        TensorRtLine = tensorRtLine;
        OnnxPath = onnxPath ?? string.Empty;
        InputPgmPath = inputPgmPath ?? string.Empty;
        ExpectedDigit = expectedDigit;
        SaveEnginePath = saveEnginePath ?? string.Empty;
        ExportReportPath = exportReportPath ?? string.Empty;
        ExportOutputPath = exportOutputPath ?? string.Empty;
        ExportPreprocessedInputPath = exportPreprocessedInputPath ?? string.Empty;
        WorkspaceBytes = workspaceBytes;
        MinimumConfidence = minimumConfidence;
    }

    /// <summary>Gets tensor rt line.</summary>
    public TensorRtApiLine TensorRtLine { get; }

    /// <summary>Gets onnx path.</summary>
    public string OnnxPath { get; }

    /// <summary>Gets input pgm path.</summary>
    public string InputPgmPath { get; }

    /// <summary>Gets expected digit.</summary>
    public int ExpectedDigit { get; }

    /// <summary>Gets save engine path.</summary>
    public string SaveEnginePath { get; }

    /// <summary>Gets export report path.</summary>
    public string ExportReportPath { get; }

    /// <summary>Gets export output path.</summary>
    public string ExportOutputPath { get; }

    /// <summary>Gets export preprocessed input path.</summary>
    public string ExportPreprocessedInputPath { get; }

    /// <summary>Gets the builder workspace limit in bytes.</summary>
    public ulong WorkspaceBytes { get; }

    /// <summary>Gets minimum confidence.</summary>
    public float MinimumConfidence { get; }

    /// <summary>Formats supported normalized options as a command line.</summary>
    public string ToCommandLine()
    {
        return string.Join(" ", new[]
        {
            "--mnist",
            "--tensor-rt-line " + (int)TensorRtLine,
            "--onnx " + Quote(OnnxPath),
            "--mnistInput " + Quote(InputPgmPath),
            "--expectedDigit " + ExpectedDigit.ToString(CultureInfo.InvariantCulture),
            "--saveEngine " + Quote(SaveEnginePath),
            "--exportReport " + Quote(ExportReportPath),
            "--exportOutput " + Quote(ExportOutputPath),
            "--exportPreprocessedInput " + Quote(ExportPreprocessedInputPath),
            "--workspace " + (WorkspaceBytes / (1024UL * 1024UL)).ToString(CultureInfo.InvariantCulture),
            "--minimumConfidence " + MinimumConfidence.ToString("0.####", CultureInfo.InvariantCulture)
        }.Where(static value => !value.EndsWith("\"\"", StringComparison.Ordinal)));
    }

    private static string Quote(string value)
    {
        return string.IsNullOrWhiteSpace(value) ? string.Empty : "\"" + value.Replace("\"", "\\\"", StringComparison.Ordinal) + "\"";
    }
}
