using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Carries caller-provided model provenance alongside build evidence.</summary>
public sealed class OnnxEngineBuildEvidenceSidecar
{
    /// <summary>Creates onnx engine build evidence sidecar from the supplied values.</summary>
    public OnnxEngineBuildEvidenceSidecar(
        string path,
        string modelSource,
        string modelSha256,
        string modelLicense,
        string inputAssetName,
        string inputAssetSha256,
        string stdoutSummary,
        string stderrSummary,
        string proofClassification,
        IReadOnlyList<string> diagnostics)
    {
        Path = path ?? string.Empty;
        ModelSource = modelSource ?? string.Empty;
        ModelSha256 = modelSha256 ?? string.Empty;
        ModelLicense = modelLicense ?? string.Empty;
        InputAssetName = inputAssetName ?? string.Empty;
        InputAssetSha256 = inputAssetSha256 ?? string.Empty;
        StdoutSummary = stdoutSummary ?? string.Empty;
        StderrSummary = stderrSummary ?? string.Empty;
        ProofClassification = proofClassification ?? string.Empty;
        Diagnostics = diagnostics ?? Array.Empty<string>();
    }

    /// <summary>Gets path.</summary>
    public string Path { get; }

    /// <summary>Gets model source.</summary>
    public string ModelSource { get; }

    /// <summary>Gets model sha256.</summary>
    public string ModelSha256 { get; }

    /// <summary>Gets model license.</summary>
    public string ModelLicense { get; }

    /// <summary>Gets input asset name.</summary>
    public string InputAssetName { get; }

    /// <summary>Gets input asset sha256.</summary>
    public string InputAssetSha256 { get; }

    /// <summary>Gets stdout summary.</summary>
    public string StdoutSummary { get; }

    /// <summary>Gets stderr summary.</summary>
    public string StderrSummary { get; }

    /// <summary>Gets the evidence category assigned to this record.</summary>
    public string ProofClassification { get; }

    /// <summary>Gets diagnostics.</summary>
    public IReadOnlyList<string> Diagnostics { get; }

    /// <summary>Gets has model evidence.</summary>
    public bool HasModelEvidence =>
        !string.IsNullOrWhiteSpace(ModelSha256) ||
        !string.IsNullOrWhiteSpace(ModelLicense) ||
        !string.IsNullOrWhiteSpace(InputAssetName) ||
        !string.IsNullOrWhiteSpace(InputAssetSha256);

    /// <summary>Creates model-evidence metadata using the supplied model source.</summary>
    public OnnxEngineBuildModelEvidence ToModelEvidence(string fallbackModelSource)
    {
        return new OnnxEngineBuildModelEvidence(
            string.IsNullOrWhiteSpace(ModelSource) ? fallbackModelSource : ModelSource,
            ModelSha256,
            ModelLicense,
            InputAssetName,
            InputAssetSha256);
    }
}

/// <summary>Reads optional model-provenance sidecars without treating them as runtime proof.</summary>
public static class OnnxEngineBuildEvidenceSidecarReader
{
    /// <summary>Gets an empty record with no observed execution evidence.</summary>
    public static OnnxEngineBuildEvidenceSidecar Empty { get; } = new OnnxEngineBuildEvidenceSidecar(
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        string.Empty,
        Array.Empty<string>());

    /// <summary>Reads the file into the documented typed representation.</summary>
    public static OnnxEngineBuildEvidenceSidecar Read(string sidecarPath)
    {
        if (string.IsNullOrWhiteSpace(sidecarPath))
        {
            return Empty;
        }

        string fullPath = System.IO.Path.GetFullPath(sidecarPath);
        if (!File.Exists(fullPath))
        {
            throw new FileNotFoundException("Evidence sidecar file was not found.", fullPath);
        }

        using FileStream stream = File.OpenRead(fullPath);
        using JsonDocument document = JsonDocument.Parse(stream, new JsonDocumentOptions { AllowTrailingCommas = true });
        JsonElement root = document.RootElement;

        string modelSource = GetString(root, "modelSource");
        string modelSha256 = GetString(root, "modelSha256");
        string modelLicense = GetString(root, "modelLicense");
        string inputAssetName = GetString(root, "inputAssetName");
        string inputAssetSha256 = GetString(root, "inputAssetSha256");
        string stdoutSummary = GetString(root, "stdoutSummary");
        string stderrSummary = GetString(root, "stderrSummary");
        string proofClassification = GetString(root, "proofClassification");

        if (root.TryGetProperty("modelEvidence", out JsonElement evidence) && evidence.ValueKind == JsonValueKind.Object)
        {
            modelSource = FirstNonEmpty(GetString(evidence, "modelSource"), GetString(evidence, "ModelSource"), modelSource);
            modelSha256 = FirstNonEmpty(GetString(evidence, "modelSha256"), GetString(evidence, "ModelSha256"), modelSha256);
            modelLicense = FirstNonEmpty(GetString(evidence, "modelLicense"), GetString(evidence, "ModelLicense"), modelLicense);
            inputAssetName = FirstNonEmpty(GetString(evidence, "inputAssetName"), GetString(evidence, "InputAssetName"), inputAssetName);
            inputAssetSha256 = FirstNonEmpty(GetString(evidence, "inputAssetSha256"), GetString(evidence, "InputAssetSha256"), inputAssetSha256);
        }

        List<string> diagnostics = new List<string>();
        diagnostics.Add("EvidenceSidecar=" + fullPath);
        if (!string.IsNullOrWhiteSpace(proofClassification))
        {
            diagnostics.Add("EvidenceSidecarProofClassification=" + proofClassification);
        }

        if (string.Equals(proofClassification, "package-consumer-runtime", StringComparison.Ordinal))
        {
            diagnostics.Add("Evidence sidecar package-consumer-runtime is ignored by build reports; release proof records own that classification.");
        }

        if (string.Equals(proofClassification, "real-model-runtime", StringComparison.Ordinal) &&
            (!IsSha256(modelSha256) ||
             string.IsNullOrWhiteSpace(modelLicense) ||
             string.IsNullOrWhiteSpace(inputAssetName) ||
             !IsSha256(inputAssetSha256) ||
             (string.IsNullOrWhiteSpace(stdoutSummary) && string.IsNullOrWhiteSpace(stderrSummary))))
        {
            diagnostics.Add("Evidence sidecar real-model-runtime is incomplete and cannot promote sample manifest state.");
        }

        if (string.Equals(proofClassification, "real-model-runtime", StringComparison.Ordinal))
        {
            diagnostics.Add("Evidence sidecar real-model-runtime is recorded for sample-run evidence; TensorRtExec/OnnxToEngine build reports remain build/sample evidence.");
        }

        return new OnnxEngineBuildEvidenceSidecar(
            fullPath,
            modelSource,
            modelSha256,
            modelLicense,
            inputAssetName,
            inputAssetSha256,
            stdoutSummary,
            stderrSummary,
            proofClassification,
            diagnostics);
    }

    private static string GetString(JsonElement root, string propertyName)
    {
        return root.TryGetProperty(propertyName, out JsonElement value) && value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? string.Empty
            : string.Empty;
    }

    private static string FirstNonEmpty(params string[] values)
    {
        foreach (string value in values)
        {
            if (!string.IsNullOrWhiteSpace(value))
            {
                return value;
            }
        }

        return string.Empty;
    }

    private static bool IsSha256(string value)
    {
        if (value.Length != 64)
        {
            return false;
        }

        foreach (char item in value)
        {
            bool digit = item >= '0' && item <= '9';
            bool lower = item >= 'a' && item <= 'f';
            bool upper = item >= 'A' && item <= 'F';
            if (!digit && !lower && !upper)
            {
                return false;
            }
        }

        return true;
    }
}
