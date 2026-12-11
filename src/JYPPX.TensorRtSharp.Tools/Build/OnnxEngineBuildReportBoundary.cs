using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Describes which claims the available build or runtime evidence can establish.</summary>
public sealed class OnnxEngineBuildReportBoundary
{
    /// <summary>Creates onnx engine build report boundary from the supplied values.</summary>
    public OnnxEngineBuildReportBoundary(
        bool isRuntimeProof,
        bool isBuildOnly,
        string forbiddenSubstituteReason,
        string copiedDiagnosticsBoundary,
        string parserDiagnosticsEvidenceKind,
        string parserRefitterDiagnosticsEvidenceKind,
        bool canPromoteCopiedDiagnosticsToRuntimeProof,
        string parserDiagnosticsOwnerAction,
        IReadOnlyList<string> forbiddenSubstitutes)
    {
        IsRuntimeProof = isRuntimeProof;
        IsBuildOnly = isBuildOnly;
        ForbiddenSubstituteReason = forbiddenSubstituteReason ?? string.Empty;
        CopiedDiagnosticsBoundary = copiedDiagnosticsBoundary ?? string.Empty;
        ParserDiagnosticsEvidenceKind = parserDiagnosticsEvidenceKind ?? string.Empty;
        ParserRefitterDiagnosticsEvidenceKind = parserRefitterDiagnosticsEvidenceKind ?? string.Empty;
        CanPromoteCopiedDiagnosticsToRuntimeProof = canPromoteCopiedDiagnosticsToRuntimeProof;
        ParserDiagnosticsOwnerAction = parserDiagnosticsOwnerAction ?? string.Empty;
        ForbiddenSubstitutes = forbiddenSubstitutes ?? Array.Empty<string>();
    }

    /// <summary>Gets is runtime proof.</summary>
    public bool IsRuntimeProof { get; }

    /// <summary>Gets is build only.</summary>
    public bool IsBuildOnly { get; }

    /// <summary>Gets forbidden substitute reason.</summary>
    public string ForbiddenSubstituteReason { get; }

    /// <summary>Gets copied diagnostics boundary.</summary>
    public string CopiedDiagnosticsBoundary { get; }

    /// <summary>Gets parser diagnostics evidence kind.</summary>
    public string ParserDiagnosticsEvidenceKind { get; }

    /// <summary>Gets parser refitter diagnostics evidence kind.</summary>
    public string ParserRefitterDiagnosticsEvidenceKind { get; }

    /// <summary>Gets can promote copied diagnostics to runtime proof.</summary>
    public bool CanPromoteCopiedDiagnosticsToRuntimeProof { get; }

    /// <summary>Gets parser diagnostics owner action.</summary>
    public string ParserDiagnosticsOwnerAction { get; }

    /// <summary>Gets forbidden substitutes.</summary>
    public IReadOnlyList<string> ForbiddenSubstitutes { get; }
}
