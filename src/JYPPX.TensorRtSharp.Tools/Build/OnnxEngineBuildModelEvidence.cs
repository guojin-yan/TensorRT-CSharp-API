using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Contains declared model identity and provenance attached to a build report.</summary>
public sealed class OnnxEngineBuildModelEvidence
{
    /// <summary>Creates onnx engine build model evidence from the supplied values.</summary>
    public OnnxEngineBuildModelEvidence(
        string modelSource,
        string modelSha256,
        string modelLicense,
        string inputAssetName,
        string inputAssetSha256)
    {
        ModelSource = modelSource ?? string.Empty;
        ModelSha256 = modelSha256 ?? string.Empty;
        ModelLicense = modelLicense ?? string.Empty;
        InputAssetName = inputAssetName ?? string.Empty;
        InputAssetSha256 = inputAssetSha256 ?? string.Empty;
    }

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
}
