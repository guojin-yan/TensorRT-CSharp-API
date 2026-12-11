using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Text.Json;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

/// <summary>Identifies an actionable failure before a model enters the native parser.</summary>
public sealed class Yolo26ContractDiagnostic
{
    internal Yolo26ContractDiagnostic(string code, string message)
    {
        Code = code;
        Message = message;
    }

    /// <summary>Gets the stable error category.</summary>
    public string Code { get; }
    /// <summary>Gets the expected/actual detail and next action.</summary>
    public string Message { get; }
    /// <summary>Gets the stage that produced the diagnostic.</summary>
    public string Stage => "Inspect";
}

/// <summary>Bounds untrusted lengths and trusted deployment model resource use before parsing.</summary>
public sealed class Yolo26OnnxInspectionOptions
{
    /// <summary>Gets or sets the model byte limit (default 512 MiB).</summary>
    public long MaxOnnxBytes { get; set; } = 536870912;
    /// <summary>Gets or sets the metadata value byte limit.</summary>
    public int MaxMetadataValueBytes { get; set; } = 1048576;
    /// <summary>Gets or sets the contract JSON byte limit.</summary>
    public int MaxContractBytes { get; set; } = 1048576;
    /// <summary>Gets or sets the total node limit, including nested graphs.</summary>
    public int MaxGraphNodes { get; set; } = 100000;
    /// <summary>Gets or sets the total initializer limit.</summary>
    public int MaxInitializers { get; set; } = 100000;
    /// <summary>Gets or sets the graph input count limit.</summary>
    public int MaxInputs { get; set; } = 8;
    /// <summary>Gets or sets the graph output count limit.</summary>
    public int MaxOutputs { get; set; } = 16;
    /// <summary>Gets or sets the metadata entry limit.</summary>
    public int MaxMetadataKeys { get; set; } = 128;
    /// <summary>Gets or sets the opset import count limit.</summary>
    public int MaxOpsetImports { get; set; } = 8;
    /// <summary>Gets or sets the UTF-8 tensor name byte limit.</summary>
    public int MaxTensorNameBytes { get; set; } = 512;
    /// <summary>Gets or sets the tensor rank limit.</summary>
    public int MaxRank { get; set; } = 8;
    /// <summary>Gets or sets the maximum static tensor dimension.</summary>
    public long MaxDimension { get; set; } = 1048576;
    /// <summary>Gets or sets the maximum tensor element count.</summary>
    public long MaxTensorElements { get; set; } = 1073741824;
    /// <summary>Gets or sets the graph/attribute recursion limit.</summary>
    public int MaxGraphDepth { get; set; } = 32;
    /// <summary>Gets or sets the maximum decoded source height.</summary>
    public int MaxSourceHeight { get; set; } = 2048;
    /// <summary>Gets or sets the maximum decoded source width.</summary>
    public int MaxSourceWidth { get; set; } = 2048;
    /// <summary>Gets or sets the maximum input payload.</summary>
    public long MaxInputBytes { get; set; } = 12582912;
    /// <summary>Gets or sets the total output payload budget on the device.</summary>
    public long MaxDeviceOutputBytes { get; set; } = 536870912;
    /// <summary>Gets or sets the total managed result payload budget.</summary>
    public long MaxHostResultBytes { get; set; } = 536870912;

    internal Yolo26OnnxInspectionOptions Snapshot()
    {
        var copy = (Yolo26OnnxInspectionOptions)MemberwiseClone();
        if (copy.MaxOnnxBytes <= 0 || copy.MaxOnnxBytes > int.MaxValue || copy.MaxMetadataValueBytes <= 0 ||
            copy.MaxContractBytes <= 0 || copy.MaxGraphNodes <= 0 || copy.MaxInitializers <= 0 ||
            copy.MaxInputs <= 0 || copy.MaxOutputs <= 0 || copy.MaxMetadataKeys <= 0 || copy.MaxOpsetImports <= 0 ||
            copy.MaxTensorNameBytes <= 0 || copy.MaxRank <= 0 || copy.MaxDimension <= 0 || copy.MaxTensorElements <= 0 ||
            copy.MaxGraphDepth <= 0 || copy.MaxGraphDepth > 128 || copy.MaxSourceHeight <= 0 || copy.MaxSourceWidth <= 0 ||
            copy.MaxInputBytes <= 0 || copy.MaxDeviceOutputBytes <= 0 || copy.MaxHostResultBytes <= 0)
            throw new ArgumentOutOfRangeException(nameof(Yolo26OnnxInspectionOptions), "Inspection limits must be positive and fit supported lengths.");
        return copy;
    }
}

/// <summary>Describes one explicitly named public tensor.</summary>
public sealed class Yolo26TensorContract
{
    internal Yolo26TensorContract(string name, string dataType, string[] dimensions, long maximumBytes)
    {
        Name = name;
        DataType = dataType;
        Dimensions = Array.AsReadOnly(dimensions);
        MaximumBytes = maximumBytes;
    }

    /// <summary>Gets the exact graph tensor name.</summary>
    public string Name { get; }
    /// <summary>Gets the ONNX dtype name.</summary>
    public string DataType { get; }
    /// <summary>Gets static dimensions as decimal or declared dynamic symbols.</summary>
    public IReadOnlyList<string> Dimensions { get; }
    /// <summary>Gets the checked maximum payload in bytes.</summary>
    public long MaximumBytes { get; }
}

/// <summary>Contains an immutable, validated version 1 contract snapshot.</summary>
public sealed class Yolo26ModelContract
{
    internal Yolo26ModelContract(string task, string json, string sha256, JsonElement data,
        List<Yolo26TensorContract> inputs, List<Yolo26TensorContract> outputs, int[] minimum, int[] optimum, int[] maximum)
    {
        Task = task;
        CanonicalJson = json;
        Sha256 = sha256;
        Data = data.Clone();
        Inputs = inputs.AsReadOnly();
        Outputs = outputs.AsReadOnly();
        MinimumImageShape = Array.AsReadOnly(minimum);
        OptimumImageShape = Array.AsReadOnly(optimum);
        MaximumImageShape = Array.AsReadOnly(maximum);
    }

    /// <summary>Gets the task declared by the graph, never inferred from a file name.</summary>
    public string Task { get; }
    /// <summary>Gets the canonical JSON including preserved unknown fields.</summary>
    public string CanonicalJson { get; }
    /// <summary>Gets the canonical contract SHA256; this is not a publisher signature.</summary>
    public string Sha256 { get; }
    /// <summary>Gets a detached, read-only JSON snapshot.</summary>
    public JsonElement Data { get; }
    /// <summary>Gets the ordered public inputs.</summary>
    public IReadOnlyList<Yolo26TensorContract> Inputs { get; }
    /// <summary>Gets the ordered public outputs.</summary>
    public IReadOnlyList<Yolo26TensorContract> Outputs { get; }
    /// <summary>Gets the minimum NHWC image shape.</summary>
    public IReadOnlyList<int> MinimumImageShape { get; }
    /// <summary>Gets the optimum NHWC image shape.</summary>
    public IReadOnlyList<int> OptimumImageShape { get; }
    /// <summary>Gets the maximum NHWC image shape.</summary>
    public IReadOnlyList<int> MaximumImageShape { get; }
}

/// <summary>Reports static contract compatibility; it does not imply parser/build/runtime success.</summary>
public sealed class Yolo26OnnxInspectionResult
{
    internal Yolo26OnnxInspectionResult(string sha256, Yolo26ModelContract? contract,
        List<Yolo26ContractDiagnostic> diagnostics, Dictionary<string, long> opsets, List<string> operators)
    {
        OnnxSha256 = sha256;
        Contract = contract;
        Diagnostics = diagnostics.AsReadOnly();
        Opsets = new ReadOnlyDictionary<string, long>(opsets);
        Operators = operators.AsReadOnly();
    }

    /// <summary>Gets whether static inspection passed every required check.</summary>
    public bool IsCompatible => Contract != null && Diagnostics.Count == 0;
    /// <summary>Gets the hash of the exact inspected bytes.</summary>
    public string OnnxSha256 { get; }
    /// <summary>Gets the validated contract, or null after rejection.</summary>
    public Yolo26ModelContract? Contract { get; }
    /// <summary>Gets actionable static diagnostics.</summary>
    public IReadOnlyList<Yolo26ContractDiagnostic> Diagnostics { get; }
    /// <summary>Gets exact domain and opset imports.</summary>
    public IReadOnlyDictionary<string, long> Opsets { get; }
    /// <summary>Gets the sorted domain/operator inventory, including nested graphs.</summary>
    public IReadOnlyList<string> Operators { get; }
}

internal sealed class Yolo26InspectionException : Exception
{
    internal Yolo26InspectionException(string code, string message) : base(message) { Code = code; }
    internal string Code { get; }
}
