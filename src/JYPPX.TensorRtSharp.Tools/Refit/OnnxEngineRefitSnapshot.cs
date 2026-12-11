using System;
using System.Collections.Generic;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Represents copied diagnostics from an ONNX-driven stripped-plan refit lifecycle.
/// 表示 ONNX 驱动的 stripped-plan 重整生命周期中复制出的诊断信息。
/// </summary>
public sealed class OnnxEngineRefitSnapshot
{
    /// <summary>Creates onnx engine refit snapshot from the supplied values.</summary>
    public OnnxEngineRefitSnapshot(
        bool attempted,
        bool succeeded,
        string state,
        string sourcePath,
        long sourceLengthBytes,
        string sourceSha256,
        bool engineRefittableBefore,
        bool engineRefittableAfter,
        bool parserRefitReturned,
        bool engineRefitReturned,
        IReadOnlyList<string> missingWeightsBefore,
        IReadOnlyList<string> allWeightsBefore,
        IReadOnlyList<string> missingWeightsAfter,
        IReadOnlyList<string> allWeightsAfter,
        int parserErrorCount,
        int copiedDiagnosticCount,
        string diagnosticSummary,
        bool contextCreationAllowed,
        string evidenceBoundary)
    {
        Attempted = attempted;
        Succeeded = succeeded;
        State = state ?? string.Empty;
        SourcePath = sourcePath ?? string.Empty;
        SourceLengthBytes = sourceLengthBytes;
        SourceSha256 = sourceSha256 ?? string.Empty;
        EngineRefittableBefore = engineRefittableBefore;
        EngineRefittableAfter = engineRefittableAfter;
        ParserRefitReturned = parserRefitReturned;
        EngineRefitReturned = engineRefitReturned;
        MissingWeightsBefore = missingWeightsBefore ?? Array.Empty<string>();
        AllWeightsBefore = allWeightsBefore ?? Array.Empty<string>();
        MissingWeightsAfter = missingWeightsAfter ?? Array.Empty<string>();
        AllWeightsAfter = allWeightsAfter ?? Array.Empty<string>();
        ParserErrorCount = parserErrorCount;
        CopiedDiagnosticCount = copiedDiagnosticCount;
        DiagnosticSummary = diagnosticSummary ?? string.Empty;
        ContextCreationAllowed = contextCreationAllowed;
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineRefitSnapshot Empty { get; } = new OnnxEngineRefitSnapshot(
        false, false, string.Empty, string.Empty, 0, string.Empty, false, false, false, false,
        Array.Empty<string>(), Array.Empty<string>(), Array.Empty<string>(), Array.Empty<string>(),
        0, 0, string.Empty, false, string.Empty);

    /// <summary>Gets attempted.</summary>
    public bool Attempted { get; }
    /// <summary>Gets succeeded.</summary>
    public bool Succeeded { get; }
    /// <summary>Gets state.</summary>
    public string State { get; }
    /// <summary>Gets source path.</summary>
    public string SourcePath { get; }
    /// <summary>Gets source length bytes.</summary>
    public long SourceLengthBytes { get; }
    /// <summary>Gets source sha256.</summary>
    public string SourceSha256 { get; }
    /// <summary>Gets engine refittable before.</summary>
    public bool EngineRefittableBefore { get; }
    /// <summary>Gets engine refittable after.</summary>
    public bool EngineRefittableAfter { get; }
    /// <summary>Gets parser refit returned.</summary>
    public bool ParserRefitReturned { get; }
    /// <summary>Gets engine refit returned.</summary>
    public bool EngineRefitReturned { get; }
    /// <summary>Gets missing weight names reported before refitting.</summary>
    public IReadOnlyList<string> MissingWeightsBefore { get; }
    /// <summary>Gets weight names reported before refitting.</summary>
    public IReadOnlyList<string> AllWeightsBefore { get; }
    /// <summary>Gets missing weight names reported after refitting.</summary>
    public IReadOnlyList<string> MissingWeightsAfter { get; }
    /// <summary>Gets weight names reported after refitting.</summary>
    public IReadOnlyList<string> AllWeightsAfter { get; }
    /// <summary>Gets parser error count.</summary>
    public int ParserErrorCount { get; }
    /// <summary>Gets copied diagnostic count.</summary>
    public int CopiedDiagnosticCount { get; }
    /// <summary>Gets diagnostic summary.</summary>
    public string DiagnosticSummary { get; }
    /// <summary>Gets whether observed refit state permits creating an execution context.</summary>
    public bool ContextCreationAllowed { get; }
    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }
}
