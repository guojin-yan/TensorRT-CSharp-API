using System;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>
/// Represents copied evidence for a refitted-engine persistence and independent reload lifecycle.
/// 表示 refitted engine 持久化与独立重新加载生命周期的复制证据。
/// </summary>
public sealed class OnnxEngineRefitPersistenceSnapshot
{
    /// <summary>Creates onnx engine refit persistence snapshot from the supplied values.</summary>
    public OnnxEngineRefitPersistenceSnapshot(
        bool attempted,
        bool succeeded,
        string state,
        string strippedPlanPath,
        long strippedPlanLengthBytes,
        string strippedPlanSha256,
        string persistedPlanPath,
        long persistedPlanLengthBytes,
        string persistedPlanSha256,
        TensorRtSerializationFlags serializationFlagsBefore,
        TensorRtSerializationFlags serializationFlagsAfter,
        bool refittableWeightsIncludedInSerialization,
        bool artifactDiffersFromStrippedPlan,
        bool originalRefittedEngineDisposedBeforeReload,
        bool reloadAttempted,
        bool reloadSucceeded,
        bool reloadEngineRefittable,
        int reloadIoTensorCount,
        int reloadLayerCount,
        int reloadOptimizationProfileCount,
        bool reloadContextCreationAllowed,
        bool reloadEngineSelectedForRuntime,
        bool inferenceRanFromReloadedEngine,
        string evidenceBoundary)
    {
        Attempted = attempted;
        Succeeded = succeeded;
        State = state ?? string.Empty;
        StrippedPlanPath = strippedPlanPath ?? string.Empty;
        StrippedPlanLengthBytes = strippedPlanLengthBytes;
        StrippedPlanSha256 = strippedPlanSha256 ?? string.Empty;
        PersistedPlanPath = persistedPlanPath ?? string.Empty;
        PersistedPlanLengthBytes = persistedPlanLengthBytes;
        PersistedPlanSha256 = persistedPlanSha256 ?? string.Empty;
        SerializationFlagsBefore = serializationFlagsBefore;
        SerializationFlagsAfter = serializationFlagsAfter;
        RefittableWeightsIncludedInSerialization = refittableWeightsIncludedInSerialization;
        ArtifactDiffersFromStrippedPlan = artifactDiffersFromStrippedPlan;
        OriginalRefittedEngineDisposedBeforeReload = originalRefittedEngineDisposedBeforeReload;
        ReloadAttempted = reloadAttempted;
        ReloadSucceeded = reloadSucceeded;
        ReloadEngineRefittable = reloadEngineRefittable;
        ReloadIOTensorCount = reloadIoTensorCount;
        ReloadLayerCount = reloadLayerCount;
        ReloadOptimizationProfileCount = reloadOptimizationProfileCount;
        ReloadContextCreationAllowed = reloadContextCreationAllowed;
        ReloadEngineSelectedForRuntime = reloadEngineSelectedForRuntime;
        InferenceRanFromReloadedEngine = inferenceRanFromReloadedEngine;
        EvidenceBoundary = evidenceBoundary ?? string.Empty;
    }

    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineRefitPersistenceSnapshot Empty { get; } = new OnnxEngineRefitPersistenceSnapshot(
        false, false, "not-requested", string.Empty, 0, string.Empty, string.Empty, 0, string.Empty,
        TensorRtSerializationFlags.None, TensorRtSerializationFlags.None, false,
        false, false, false, false, false, 0, 0, 0, false, false, false, string.Empty);

    /// <summary>Gets attempted.</summary>
    public bool Attempted { get; }
    /// <summary>Gets succeeded.</summary>
    public bool Succeeded { get; }
    /// <summary>Gets state.</summary>
    public string State { get; }
    /// <summary>Gets stripped plan path.</summary>
    public string StrippedPlanPath { get; }
    /// <summary>Gets stripped plan length bytes.</summary>
    public long StrippedPlanLengthBytes { get; }
    /// <summary>Gets stripped plan sha256.</summary>
    public string StrippedPlanSha256 { get; }
    /// <summary>Gets persisted plan path.</summary>
    public string PersistedPlanPath { get; }
    /// <summary>Gets persisted plan length bytes.</summary>
    public long PersistedPlanLengthBytes { get; }
    /// <summary>Gets the SHA256 of the persisted refitted plan.</summary>
    public string PersistedPlanSha256 { get; }
    /// <summary>Gets serialization flags before.</summary>
    public TensorRtSerializationFlags SerializationFlagsBefore { get; }
    /// <summary>Gets serialization flags after.</summary>
    public TensorRtSerializationFlags SerializationFlagsAfter { get; }
    /// <summary>Gets refittable weights included in serialization.</summary>
    public bool RefittableWeightsIncludedInSerialization { get; }
    /// <summary>Gets artifact differs from stripped plan.</summary>
    public bool ArtifactDiffersFromStrippedPlan { get; }
    /// <summary>Gets original refitted engine disposed before reload.</summary>
    public bool OriginalRefittedEngineDisposedBeforeReload { get; }
    /// <summary>Gets reload attempted.</summary>
    public bool ReloadAttempted { get; }
    /// <summary>Gets reload succeeded.</summary>
    public bool ReloadSucceeded { get; }
    /// <summary>Gets reload engine refittable.</summary>
    public bool ReloadEngineRefittable { get; }
    /// <summary>Gets reload io tensor count.</summary>
    public int ReloadIOTensorCount { get; }
    /// <summary>Gets reload layer count.</summary>
    public int ReloadLayerCount { get; }
    /// <summary>Gets reload optimization profile count.</summary>
    public int ReloadOptimizationProfileCount { get; }
    /// <summary>Gets reload context creation allowed.</summary>
    public bool ReloadContextCreationAllowed { get; }
    /// <summary>Gets reload engine selected for runtime.</summary>
    public bool ReloadEngineSelectedForRuntime { get; }
    /// <summary>Gets inference ran from reloaded engine.</summary>
    public bool InferenceRanFromReloadedEngine { get; }
    /// <summary>Gets the limits on claims supported by these observations.</summary>
    public string EvidenceBoundary { get; }

    /// <summary>Creates a record with the supplied runtime outcome.</summary>
    public OnnxEngineRefitPersistenceSnapshot WithRuntimeOutcome(bool selectedForRuntime, bool inferenceRan)
    {
        return new OnnxEngineRefitPersistenceSnapshot(
            Attempted, Succeeded, State, StrippedPlanPath, StrippedPlanLengthBytes, StrippedPlanSha256,
            PersistedPlanPath, PersistedPlanLengthBytes, PersistedPlanSha256, SerializationFlagsBefore,
            SerializationFlagsAfter, RefittableWeightsIncludedInSerialization, ArtifactDiffersFromStrippedPlan,
            OriginalRefittedEngineDisposedBeforeReload, ReloadAttempted, ReloadSucceeded, ReloadEngineRefittable,
            ReloadIOTensorCount, ReloadLayerCount, ReloadOptimizationProfileCount, ReloadContextCreationAllowed,
            selectedForRuntime, inferenceRan, EvidenceBoundary);
    }
}
