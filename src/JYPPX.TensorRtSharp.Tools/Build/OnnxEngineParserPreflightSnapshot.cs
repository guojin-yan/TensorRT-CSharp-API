using System;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Captures pointer-free ONNX parser diagnostics and support counters after a build parse attempt.
/// </summary>
public sealed class OnnxEngineParserPreflightSnapshot
{
    /// <summary>Creates onnx engine parser preflight snapshot from the supplied values.</summary>
    public OnnxEngineParserPreflightSnapshot(
        TensorRtApiLine line,
        bool parseAttempted,
        bool parseSucceeded,
        string diagnosticsState,
        int errorCount,
        int copiedDiagnosticCount,
        string diagnosticSummary,
        bool identityOperatorSupported,
        bool modelSupportAttempted,
        string modelSupportState,
        bool modelSupported,
        long supportedSubgraphCount,
        long unsupportedSubgraphCount,
        int copiedSubgraphCount,
        long copiedSupportedSubgraphCount,
        long copiedUnsupportedSubgraphCount,
        long copiedNodeCount)
    {
        Line = line;
        ParseAttempted = parseAttempted;
        ParseSucceeded = parseSucceeded;
        DiagnosticsState = diagnosticsState ?? string.Empty;
        ErrorCount = Math.Max(0, errorCount);
        CopiedDiagnosticCount = Math.Max(0, copiedDiagnosticCount);
        DiagnosticSummary = diagnosticSummary ?? string.Empty;
        IdentityOperatorSupported = identityOperatorSupported;
        ModelSupportAttempted = modelSupportAttempted;
        ModelSupportState = modelSupportState ?? string.Empty;
        ModelSupported = modelSupported;
        SupportedSubgraphCount = Math.Max(0, supportedSubgraphCount);
        UnsupportedSubgraphCount = Math.Max(0, unsupportedSubgraphCount);
        CopiedSubgraphCount = Math.Max(0, copiedSubgraphCount);
        CopiedSupportedSubgraphCount = Math.Max(0, copiedSupportedSubgraphCount);
        CopiedUnsupportedSubgraphCount = Math.Max(0, copiedUnsupportedSubgraphCount);
        CopiedNodeCount = Math.Max(0, copiedNodeCount);
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineParserPreflightSnapshot Empty { get; } = new OnnxEngineParserPreflightSnapshot(
        TensorRtApiLine.TensorRt10, false, false, "not-attempted", 0, 0, string.Empty, false, false, "not-attempted", false, 0, 0, 0, 0, 0, 0);

    /// <summary>Gets line.</summary>
    public TensorRtApiLine Line { get; }
    /// <summary>Gets parse attempted.</summary>
    public bool ParseAttempted { get; }
    /// <summary>Gets whether the attempted native parser operation succeeded.</summary>
    public bool ParseSucceeded { get; }
    /// <summary>Gets diagnostics state.</summary>
    public string DiagnosticsState { get; }
    /// <summary>Gets error count.</summary>
    public int ErrorCount { get; }
    /// <summary>Gets copied diagnostic count.</summary>
    public int CopiedDiagnosticCount { get; }
    /// <summary>Gets diagnostic summary.</summary>
    public string DiagnosticSummary { get; }
    /// <summary>Gets identity operator supported.</summary>
    public bool IdentityOperatorSupported { get; }
    /// <summary>Gets model support attempted.</summary>
    public bool ModelSupportAttempted { get; }
    /// <summary>Gets model support state.</summary>
    public string ModelSupportState { get; }
    /// <summary>Gets model supported.</summary>
    public bool ModelSupported { get; }
    /// <summary>Gets the number of parser-reported supported subgraphs.</summary>
    public long SupportedSubgraphCount { get; }
    /// <summary>Gets the number of parser-reported unsupported subgraphs.</summary>
    public long UnsupportedSubgraphCount { get; }
    /// <summary>Gets copied subgraph count.</summary>
    public int CopiedSubgraphCount { get; }
    /// <summary>Gets copied supported subgraph count.</summary>
    public long CopiedSupportedSubgraphCount { get; }
    /// <summary>Gets copied unsupported subgraph count.</summary>
    public long CopiedUnsupportedSubgraphCount { get; }
    /// <summary>Gets copied node count.</summary>
    public long CopiedNodeCount { get; }
    /// <summary>Gets evidence kind.</summary>
    public string EvidenceKind => "copied-parser-preflight";
    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary => "copied parser diagnostics and support counters are build/preflight evidence only; they do not prove real-model-runtime or package-consumer-runtime.";
    /// <summary>Gets whether the record contains copied metadata without native pointers.</summary>
    public bool PointerFreeCopiedSnapshot => true;
    /// <summary>Gets can promote runtime proof.</summary>
    public bool CanPromoteRuntimeProof => false;
    /// <summary>Gets can promote release proof.</summary>
    public bool CanPromoteReleaseProof => false;
    /// <summary>Gets can delete deferred record.</summary>
    public bool CanDeleteDeferredRecord => false;

    /// <summary>Formats the named shape for command-line diagnostics.</summary>
    public override string ToString() => $"Line={(int)Line} ParseAttempted={ParseAttempted} ParseSucceeded={ParseSucceeded} Errors={ErrorCount} Diagnostics={CopiedDiagnosticCount} ModelSupport={ModelSupportState}:{ModelSupported} Subgraphs={CopiedSubgraphCount}";
}
