using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Contains the observed build, reload, runtime and diagnostic outcomes.</summary>
public sealed class OnnxEngineBuildResult
{
    /// <summary>Creates onnx engine build result from the supplied values.</summary>
    public OnnxEngineBuildResult(
        bool success,
        bool skipped,
        string state,
        TensorRtApiLine tensorRtLine,
        string modelSource,
        string enginePath,
        bool parsed,
        bool engineSaved,
        bool engineFileRoundTrip,
        bool inferenceRan,
        bool outputMatch,
        int profileIndex,
        float? elapsedMilliseconds,
        string skipReason,
        string normalizedCommandLine,
        IReadOnlyList<string> diagnostics,
        IReadOnlyList<string> logLines,
        OnnxEngineBuildEvidenceSidecar? evidenceSidecar = null,
        TrtexecLikeRuntimeOptions? runtimeOptions = null,
        OnnxEngineBenchmarkSummary? benchmarkSummary = null,
        OnnxEnginePreflightMetadata? preflightMetadata = null,
        OnnxLoadedEngineDiagnostics? loadedEngineDiagnostics = null,
        OnnxEngineTimingCacheArtifact? timingCacheArtifact = null,
        OnnxEngineCapabilityProbe? capabilityProbe = null,
        ulong workspaceBytes = 0,
        TensorRtBuilderConfigDeploymentSnapshot? builderConfigDeploymentSnapshot = null,
        OnnxEngineParserPreflightSnapshot? parserPreflightSnapshot = null,
        OnnxEngineRefitSnapshot? refitSnapshot = null,
        OnnxEngineRefitPersistenceSnapshot? refitPersistenceSnapshot = null,
        bool outputValidated = false,
        bool identityOutputMatch = false,
        OnnxEngineBindingMetadata? bindingMetadata = null,
        OnnxEngineLayerInfoArtifact? layerInfoArtifact = null)
        : this(
            success,
            skipped,
            state,
            tensorRtLine,
            modelSource,
            enginePath,
            parsed,
            engineSaved,
            engineFileRoundTrip,
            inferenceRan,
            outputMatch,
            profileIndex,
            elapsedMilliseconds,
            skipReason,
            normalizedCommandLine,
            TrtexecLikeDeploymentOptions.Default,
            diagnostics,
            logLines,
            evidenceSidecar,
            runtimeOptions,
            benchmarkSummary,
            preflightMetadata,
            loadedEngineDiagnostics,
            timingCacheArtifact,
            capabilityProbe,
            workspaceBytes,
            builderConfigDeploymentSnapshot,
            parserPreflightSnapshot,
            refitSnapshot,
            refitPersistenceSnapshot,
            outputValidated,
            identityOutputMatch,
            bindingMetadata,
            layerInfoArtifact)
    {
    }

    /// <summary>Creates onnx engine build result from the supplied values.</summary>
    public OnnxEngineBuildResult(
        bool success,
        bool skipped,
        string state,
        TensorRtApiLine tensorRtLine,
        string modelSource,
        string enginePath,
        bool parsed,
        bool engineSaved,
        bool engineFileRoundTrip,
        bool inferenceRan,
        bool outputMatch,
        int profileIndex,
        float? elapsedMilliseconds,
        string skipReason,
        string normalizedCommandLine,
        TrtexecLikeDeploymentOptions deploymentOptions,
        IReadOnlyList<string> diagnostics,
        IReadOnlyList<string> logLines,
        OnnxEngineBuildEvidenceSidecar? evidenceSidecar = null,
        TrtexecLikeRuntimeOptions? runtimeOptions = null,
        OnnxEngineBenchmarkSummary? benchmarkSummary = null,
        OnnxEnginePreflightMetadata? preflightMetadata = null,
        OnnxLoadedEngineDiagnostics? loadedEngineDiagnostics = null,
        OnnxEngineTimingCacheArtifact? timingCacheArtifact = null,
        OnnxEngineCapabilityProbe? capabilityProbe = null,
        ulong workspaceBytes = 0,
        TensorRtBuilderConfigDeploymentSnapshot? builderConfigDeploymentSnapshot = null,
        OnnxEngineParserPreflightSnapshot? parserPreflightSnapshot = null,
        OnnxEngineRefitSnapshot? refitSnapshot = null,
        OnnxEngineRefitPersistenceSnapshot? refitPersistenceSnapshot = null,
        bool outputValidated = false,
        bool identityOutputMatch = false,
        OnnxEngineBindingMetadata? bindingMetadata = null,
        OnnxEngineLayerInfoArtifact? layerInfoArtifact = null)
    {
        Success = success;
        Skipped = skipped;
        State = state ?? string.Empty;
        TensorRtLine = tensorRtLine;
        ModelSource = modelSource ?? string.Empty;
        EnginePath = enginePath ?? string.Empty;
        Parsed = parsed;
        EngineSaved = engineSaved;
        EngineFileRoundTrip = engineFileRoundTrip;
        InferenceRan = inferenceRan;
        OutputMatch = outputMatch;
        OutputValidated = outputValidated;
        IdentityOutputMatch = identityOutputMatch;
        ProfileIndex = profileIndex;
        ElapsedMilliseconds = elapsedMilliseconds;
        SkipReason = skipReason ?? string.Empty;
        NormalizedCommandLine = normalizedCommandLine ?? string.Empty;
        DeploymentOptions = deploymentOptions ?? TrtexecLikeDeploymentOptions.Default;
        RuntimeOptions = runtimeOptions ?? TrtexecLikeRuntimeOptions.Default;
        BenchmarkSummary = benchmarkSummary ?? OnnxEngineBenchmarkSummary.Empty;
        PreflightMetadata = preflightMetadata ?? OnnxEnginePreflightMetadata.Empty;
        LoadedEngineDiagnostics = loadedEngineDiagnostics ?? OnnxLoadedEngineDiagnostics.Empty;
        TimingCacheArtifact = timingCacheArtifact ?? OnnxEngineTimingCacheArtifact.Empty;
        CapabilityProbe = capabilityProbe ?? OnnxEngineCapabilityProbe.Empty;
        WorkspaceBytes = workspaceBytes;
        BuilderConfigDeploymentSnapshot = builderConfigDeploymentSnapshot;
        ParserPreflightSnapshot = parserPreflightSnapshot ?? OnnxEngineParserPreflightSnapshot.Empty;
        RefitSnapshot = refitSnapshot ?? OnnxEngineRefitSnapshot.Empty;
        RefitPersistenceSnapshot = refitPersistenceSnapshot ?? OnnxEngineRefitPersistenceSnapshot.Empty;
        BindingMetadata = bindingMetadata ?? LoadedEngineDiagnostics.BindingMetadata;
        LayerInfoArtifact = layerInfoArtifact ?? LoadedEngineDiagnostics.LayerInfoArtifact;
        Diagnostics = diagnostics ?? Array.Empty<string>();
        LogLines = logLines ?? Array.Empty<string>();
        EvidenceSidecar = evidenceSidecar ?? OnnxEngineBuildEvidenceSidecarReader.Empty;
    }

    /// <summary>Gets success.</summary>
    public bool Success { get; }

    /// <summary>Gets whether the operation was skipped, with its reason recorded separately.</summary>
    public bool Skipped { get; }

    /// <summary>Gets state.</summary>
    public string State { get; }

    /// <summary>Gets tensor rt line.</summary>
    public TensorRtApiLine TensorRtLine { get; }

    /// <summary>Gets model source.</summary>
    public string ModelSource { get; }

    /// <summary>Gets engine path.</summary>
    public string EnginePath { get; }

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

    /// <summary>Gets whether captured runtime output passed the performed validation.</summary>
    public bool OutputValidated { get; }

    /// <summary>Gets identity output match.</summary>
    public bool IdentityOutputMatch { get; }

    /// <summary>Gets profile index.</summary>
    public int ProfileIndex { get; }

    /// <summary>Gets elapsed milliseconds.</summary>
    public float? ElapsedMilliseconds { get; }

    /// <summary>Gets skip reason.</summary>
    public string SkipReason { get; }

    /// <summary>Gets normalized command line.</summary>
    public string NormalizedCommandLine { get; }

    /// <summary>Gets normalized command sha256.</summary>
    public string NormalizedCommandSha256 => ComputeSha256(NormalizedCommandLine);

    /// <summary>Gets deployment options.</summary>
    public TrtexecLikeDeploymentOptions DeploymentOptions { get; }

    /// <summary>Gets runtime options.</summary>
    public TrtexecLikeRuntimeOptions RuntimeOptions { get; }

    /// <summary>Gets benchmark summary.</summary>
    public OnnxEngineBenchmarkSummary BenchmarkSummary { get; }

    /// <summary>Gets preflight metadata.</summary>
    public OnnxEnginePreflightMetadata PreflightMetadata { get; }

    /// <summary>Gets loaded engine diagnostics.</summary>
    public OnnxLoadedEngineDiagnostics LoadedEngineDiagnostics { get; }

    /// <summary>Gets timing cache artifact.</summary>
    public OnnxEngineTimingCacheArtifact TimingCacheArtifact { get; }

    /// <summary>Gets capability probe.</summary>
    public OnnxEngineCapabilityProbe CapabilityProbe { get; }

    /// <summary>Gets the builder workspace limit in bytes.</summary>
    public ulong WorkspaceBytes { get; }

    /// <summary>
    /// Gets builder-config values copied after deployment options were applied.
    /// 获取应用部署选项后复制读回的 builder-config 实际值。
    /// </summary>
    /// <remarks>
    /// This is build/deployment diagnostics only. It is not model runtime or package-consumer proof.
    /// 该数据只属于 build/deployment 诊断，不是模型 runtime 或 package-consumer proof。
    /// </remarks>
    public TensorRtBuilderConfigDeploymentSnapshot? BuilderConfigDeploymentSnapshot { get; }

    /// <summary>Gets parser preflight snapshot.</summary>
    public OnnxEngineParserPreflightSnapshot ParserPreflightSnapshot { get; }

    /// <summary>
    /// Gets copied diagnostics for the optional ONNX stripped-plan refit lifecycle.
    /// 获取可选 ONNX stripped-plan 重整生命周期的复制诊断。
    /// </summary>
    public OnnxEngineRefitSnapshot RefitSnapshot { get; }

    /// <summary>
    /// Gets copied evidence for the optional persisted-plan independent reload lifecycle.
    /// 获取可选持久化 plan 独立重新加载生命周期的复制证据。
    /// </summary>
    public OnnxEngineRefitPersistenceSnapshot RefitPersistenceSnapshot { get; }

    /// <summary>
    /// Gets pointer-free engine binding metadata copied during build, load, or runtime setup.
    /// </summary>
    public OnnxEngineBindingMetadata BindingMetadata { get; }

    /// <summary>Gets layer info artifact.</summary>
    public OnnxEngineLayerInfoArtifact LayerInfoArtifact { get; }

    /// <summary>Gets is runtime execution proof.</summary>
    public bool IsRuntimeExecutionProof => InferenceRan && OutputMatch;

    /// <summary>Gets build evidence only.</summary>
    public bool BuildEvidenceOnly => string.Equals(ProofClassification, "build-only", StringComparison.Ordinal) ||
        string.Equals(ProofClassification, "dependency-probe-only", StringComparison.Ordinal) ||
        string.Equals(ProofClassification, "precheck", StringComparison.Ordinal);

    /// <summary>Gets the evidence category assigned to this record.</summary>
    public string ProofClassification
    {
        get
        {
            if (IsRuntimeExecutionProof)
            {
                return "synthetic-input-runtime";
            }

            if (Skipped || State.Contains("preflight", StringComparison.OrdinalIgnoreCase))
            {
                return "dependency-probe-only";
            }

            if (State.Contains("dry-run", StringComparison.OrdinalIgnoreCase) ||
                State.Contains("preview", StringComparison.OrdinalIgnoreCase) ||
                State.Contains("precheck", StringComparison.OrdinalIgnoreCase))
            {
                return "precheck";
            }

            return "build-only";
        }
    }

    /// <summary>Gets evidence classifications.</summary>
    public IReadOnlyList<string> EvidenceClassifications { get; } = new[]
    {
        "build-only",
        "dependency-probe-only",
        "precheck",
        "synthetic-input-runtime",
        "real-model-runtime",
        "package-consumer-runtime"
    };

    /// <summary>Gets is real model runtime proof.</summary>
    public bool IsRealModelRuntimeProof => string.Equals(ProofClassification, "real-model-runtime", StringComparison.Ordinal);

    /// <summary>Gets is package consumer runtime proof.</summary>
    public bool IsPackageConsumerRuntimeProof => string.Equals(ProofClassification, "package-consumer-runtime", StringComparison.Ordinal);

    /// <summary>Gets stdout summary.</summary>
    public string StdoutSummary => string.IsNullOrWhiteSpace(EvidenceSidecar.StdoutSummary) ? CreateSummary(LogLines) : EvidenceSidecar.StdoutSummary;

    /// <summary>Gets stderr summary.</summary>
    public string StderrSummary => EvidenceSidecar.StderrSummary;

    /// <summary>Gets model evidence.</summary>
    public OnnxEngineBuildModelEvidence ModelEvidence => EvidenceSidecar.HasModelEvidence
        ? EvidenceSidecar.ToModelEvidence(ModelSource)
        : new OnnxEngineBuildModelEvidence(ModelSource, string.Empty, string.Empty, string.Empty, string.Empty);

    /// <summary>Gets evidence sidecar.</summary>
    public OnnxEngineBuildEvidenceSidecar EvidenceSidecar { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    /// <summary>Gets log lines.</summary>
    public IReadOnlyList<string> LogLines { get; }

    private static string CreateSummary(IReadOnlyList<string> lines)
    {
        if (lines == null || lines.Count == 0)
        {
            return string.Empty;
        }

        return string.Join(" | ", lines).Trim();
    }

    private static string ComputeSha256(string value)
    {
        using SHA256 sha256 = SHA256.Create();
        byte[] hash = sha256.ComputeHash(Encoding.UTF8.GetBytes(value ?? string.Empty));
        StringBuilder builder = new StringBuilder(hash.Length * 2);
        foreach (byte item in hash)
        {
            builder.Append(item.ToString("x2"));
        }

        return builder.ToString();
    }

}
