using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Records separate timing-cache import and export paths, hashes and applied state.</summary>
public sealed class OnnxEngineTimingCacheArtifact
{
    /// <summary>Creates onnx engine timing cache artifact from the supplied values.</summary>
    public OnnxEngineTimingCacheArtifact(
        bool inputRequested,
        bool inputApplied,
        string inputPath,
        long inputLengthBytes,
        string inputSha256,
        bool outputRequested,
        bool outputWritten,
        string outputPath,
        long outputLengthBytes,
        string outputSha256,
        string state,
        string evidenceBoundary)
    {
        InputRequested = inputRequested;
        InputApplied = inputApplied;
        InputPath = inputPath ?? string.Empty;
        InputLengthBytes = inputLengthBytes;
        InputSha256 = inputSha256 ?? string.Empty;
        OutputRequested = outputRequested;
        OutputWritten = outputWritten;
        OutputPath = outputPath ?? string.Empty;
        OutputLengthBytes = outputLengthBytes;
        OutputSha256 = outputSha256 ?? string.Empty;
        State = state ?? string.Empty;
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineTimingCacheArtifact Empty { get; } = new OnnxEngineTimingCacheArtifact(
        inputRequested: false,
        inputApplied: false,
        inputPath: string.Empty,
        inputLengthBytes: 0,
        inputSha256: string.Empty,
        outputRequested: false,
        outputWritten: false,
        outputPath: string.Empty,
        outputLengthBytes: 0,
        outputSha256: string.Empty,
        state: string.Empty,
        evidenceBoundary: "timing-cache import/export evidence is build-cache lifecycle metadata only; no cache was requested.");

    /// <summary>Gets input requested.</summary>
    public bool InputRequested { get; }

    /// <summary>Gets input applied.</summary>
    public bool InputApplied { get; }

    /// <summary>Gets input path.</summary>
    public string InputPath { get; }

    /// <summary>Gets input length bytes.</summary>
    public long InputLengthBytes { get; }

    /// <summary>Gets the SHA256 of imported timing-cache bytes.</summary>
    public string InputSha256 { get; }

    /// <summary>Gets output requested.</summary>
    public bool OutputRequested { get; }

    /// <summary>Gets output written.</summary>
    public bool OutputWritten { get; }

    /// <summary>Gets output path.</summary>
    public string OutputPath { get; }

    /// <summary>Gets output length bytes.</summary>
    public long OutputLengthBytes { get; }

    /// <summary>Gets the SHA256 of the recorded output bytes.</summary>
    public string OutputSha256 { get; }

    /// <summary>Gets state.</summary>
    public string State { get; }

    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }
}
