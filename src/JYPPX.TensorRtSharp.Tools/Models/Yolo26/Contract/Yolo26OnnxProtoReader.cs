using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

// A bounded read-only protobuf decoder for the ONNX fields needed by inspection.
// Unknown fields are skipped by wire type; raw weights are never copied or decoded.
internal sealed class Yolo26OnnxProtoReader
{
    internal sealed class Tensor
    {
        internal string Name = "";
        internal int DataType;
        internal readonly List<string> Dimensions = new List<string>();
    }

    private sealed class Budget
    {
        internal int Fields;
        internal void ReadField()
        {
            if (++Fields > 2000000) Limit("ONNX protobuf field count exceeds 2,000,000.");
        }
    }

    private ref struct Reader
    {
        private ReadOnlySpan<byte> remaining;
        private readonly Budget budget;
        internal Reader(ReadOnlySpan<byte> data, Budget budget) { remaining = data; this.budget = budget; }
        internal bool HasData => !remaining.IsEmpty;
        internal ulong Varint()
        {
            ulong value = 0;
            for (int shift = 0; shift < 70; shift += 7)
            {
                if (remaining.IsEmpty) Malformed("Truncated protobuf varint.");
                byte item = remaining[0];
                remaining = remaining.Slice(1);
                if (shift == 63 && item > 1) Malformed("Protobuf varint exceeds UInt64.");
                value |= (ulong)(item & 127) << shift;
                if ((item & 128) == 0) return value;
            }
            throw new Yolo26InspectionException("OnnxMalformed", "Invalid protobuf varint.");
        }
        internal int Field(out int wire)
        {
            budget.ReadField();
            ulong tag = Varint();
            wire = (int)(tag & 7);
            if (tag >> 3 == 0 || tag >> 3 > 536870911 || wire == 3 || wire == 4 || wire > 5)
                Malformed("Invalid protobuf tag/wire type.");
            return (int)(tag >> 3);
        }
        internal ulong Integer(int wire)
        {
            if (wire != 0) Malformed("Expected a varint field.");
            return Varint();
        }
        internal ReadOnlySpan<byte> Bytes(int wire)
        {
            if (wire != 2) Malformed("Expected a length-delimited field.");
            ulong size = Varint();
            if (size > (ulong)remaining.Length) Malformed("Protobuf length exceeds its enclosing message.");
            ReadOnlySpan<byte> data = remaining.Slice(0, (int)size);
            remaining = remaining.Slice((int)size);
            return data;
        }
        internal string Text(int wire, int maximum)
        {
            ReadOnlySpan<byte> bytes = Bytes(wire);
            if (bytes.Length > maximum) Limit("ONNX UTF-8 value exceeds its byte budget.");
            return new UTF8Encoding(false, true).GetString(bytes);
        }
        internal void Skip(int wire)
        {
            if (wire == 0) { Varint(); return; }
            if (wire == 2) { Bytes(wire); return; }
            int size = wire == 1 ? 8 : wire == 5 ? 4 : 0;
            if (size == 0 || remaining.Length < size) Malformed("Invalid fixed-width protobuf field.");
            remaining = remaining.Slice(size);
        }
    }

    private readonly Yolo26OnnxInspectionOptions options;
    private readonly Budget budget = new Budget();
    private int nodeCount;
    private int initializerCount;
    internal readonly Dictionary<string, string> Metadata = new Dictionary<string, string>(StringComparer.Ordinal);
    internal readonly Dictionary<string, long> Opsets = new Dictionary<string, long>(StringComparer.Ordinal);
    internal readonly HashSet<string> Operators = new HashSet<string>(StringComparer.Ordinal);
    internal readonly List<Tensor> Inputs = new List<Tensor>();
    internal readonly List<Tensor> Outputs = new List<Tensor>();
    internal bool HasExternalData;

    internal Yolo26OnnxProtoReader(Yolo26OnnxInspectionOptions options) { this.options = options; }

    internal void Read(ReadOnlySpan<byte> data)
    {
        var reader = new Reader(data, budget);
        bool graph = false;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            switch (field)
            {
                case 7:
                    if (graph) Malformed("Duplicate ONNX graph.");
                    graph = true;
                    Graph(reader.Bytes(wire), 0, true);
                    break;
                case 8:
                    if (Opsets.Count >= options.MaxOpsetImports) Limit("MaxOpsetImports exceeded.");
                    Opset(reader.Bytes(wire));
                    break;
                case 14:
                    if (Metadata.Count >= options.MaxMetadataKeys) Limit("MaxMetadataKeys exceeded.");
                    Entry(reader.Bytes(wire));
                    break;
                case 25: throw new Yolo26InspectionException("UnsupportedOperator", "Local ONNX functions are not admitted by contract version 1; inline and validate the graph.");
                default: reader.Skip(wire); break;
            }
        }
        if (!graph || Inputs.Count == 0 || Outputs.Count == 0 || Opsets.Count == 0) Malformed("ONNX graph, I/O or opset imports are missing.");
    }

    private void Entry(ReadOnlySpan<byte> data)
    {
        var reader = new Reader(data, budget);
        string? key = null, value = null;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 1) { if (key != null) Malformed("Duplicate metadata key field."); key = reader.Text(wire, options.MaxTensorNameBytes); }
            else if (field == 2) { if (value != null) Malformed("Duplicate metadata value field."); value = reader.Text(wire, options.MaxMetadataValueBytes); }
            else reader.Skip(wire);
        }
        if (string.IsNullOrEmpty(key) || value == null || !Metadata.TryAdd(key, value)) Malformed("Missing or duplicate ONNX metadata key.");
    }

    private void Opset(ReadOnlySpan<byte> data)
    {
        var reader = new Reader(data, budget);
        string domain = "";
        long version = 0;
        bool hasDomain = false, hasVersion = false;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 1) { if (hasDomain) Malformed("Duplicate opset domain."); domain = reader.Text(wire, options.MaxTensorNameBytes); hasDomain = true; }
            else if (field == 2) { if (hasVersion) Malformed("Duplicate opset version."); version = checked((long)reader.Integer(wire)); hasVersion = true; }
            else reader.Skip(wire);
        }
        if (version <= 0 || !Opsets.TryAdd(domain, version)) Malformed("Invalid or duplicate opset import.");
    }

    private void Graph(ReadOnlySpan<byte> data, int depth, bool root)
    {
        Depth(depth);
        var reader = new Reader(data, budget);
        int inputs = 0, outputs = 0;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            switch (field)
            {
                case 1:
                    if (++nodeCount > options.MaxGraphNodes) Limit("MaxGraphNodes exceeded.");
                    Node(reader.Bytes(wire), depth + 1);
                    break;
                case 5:
                    if (++initializerCount > options.MaxInitializers) Limit("MaxInitializers exceeded.");
                    TensorData(reader.Bytes(wire));
                    break;
                case 11:
                    if (++inputs > options.MaxInputs) Limit("MaxInputs exceeded.");
                    Tensor input = ValueInfo(reader.Bytes(wire));
                    if (root) Inputs.Add(input);
                    break;
                case 12:
                    if (++outputs > options.MaxOutputs) Limit("MaxOutputs exceeded.");
                    Tensor output = ValueInfo(reader.Bytes(wire));
                    if (root) Outputs.Add(output);
                    break;
                case 13: ValueInfo(reader.Bytes(wire)); break;
                case 15:
                    if (++initializerCount > options.MaxInitializers) Limit("MaxInitializers exceeded.");
                    SparseTensor(reader.Bytes(wire));
                    break;
                default: reader.Skip(wire); break;
            }
        }
    }

    private void Node(ReadOnlySpan<byte> data, int depth)
    {
        Depth(depth);
        var reader = new Reader(data, budget);
        string op = "", domain = "";
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 1 || field == 2 || field == 3) reader.Text(wire, options.MaxTensorNameBytes);
            else if (field == 4) { if (op.Length != 0) Malformed("Duplicate operator type."); op = reader.Text(wire, options.MaxTensorNameBytes); }
            else if (field == 7) domain = reader.Text(wire, options.MaxTensorNameBytes);
            else if (field == 5) Attribute(reader.Bytes(wire), depth + 1);
            else reader.Skip(wire);
        }
        if (op.Length == 0) Malformed("ONNX node has no operator type.");
        Operators.Add((domain.Length == 0 ? "ai.onnx" : domain) + "::" + op);
    }

    private void Attribute(ReadOnlySpan<byte> data, int depth)
    {
        Depth(depth);
        var reader = new Reader(data, budget);
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 5 || field == 10) TensorData(reader.Bytes(wire));
            else if (field == 6 || field == 11) Graph(reader.Bytes(wire), depth + 1, false);
            else if (field == 22 || field == 23) SparseTensor(reader.Bytes(wire));
            else reader.Skip(wire);
        }
    }

    private void SparseTensor(ReadOnlySpan<byte> data)
    {
        var reader = new Reader(data, budget);
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 1 || field == 2) TensorData(reader.Bytes(wire));
            else reader.Skip(wire);
        }
    }

    private void TensorData(ReadOnlySpan<byte> data)
    {
        var reader = new Reader(data, budget);
        int rank = 0;
        long elements = 1;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 1)
            {
                if (wire == 2)
                {
                    var packed = new Reader(reader.Bytes(wire), budget);
                    while (packed.HasData) Dimension(checked((long)packed.Varint()), ref rank, ref elements);
                }
                else Dimension(checked((long)reader.Integer(wire)), ref rank, ref elements);
            }
            else if (field == 8) reader.Text(wire, options.MaxTensorNameBytes);
            else if (field == 13) { reader.Bytes(wire); HasExternalData = true; }
            else if (field == 14) { if (reader.Integer(wire) != 0) HasExternalData = true; }
            else reader.Skip(wire);
        }
    }

    private void Dimension(long value, ref int rank, ref long elements)
    {
        if (++rank > options.MaxRank || value < 0 || value > options.MaxDimension) Limit("Tensor dimension/rank exceeds inspection limit.");
        elements = checked(elements * value);
        if (elements > options.MaxTensorElements) Limit("MaxTensorElements exceeded.");
    }

    private Tensor ValueInfo(ReadOnlySpan<byte> data)
    {
        var result = new Tensor();
        var reader = new Reader(data, budget);
        bool name = false, type = false;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field == 1) { if (name) Malformed("Duplicate tensor name."); result.Name = reader.Text(wire, options.MaxTensorNameBytes); name = true; }
            else if (field == 2) { if (type) Malformed("Duplicate tensor type."); Type(reader.Bytes(wire), result); type = true; }
            else reader.Skip(wire);
        }
        if (!name || result.Name.Length == 0 || !type || result.DataType == 0) Malformed("Tensor name/type is missing.");
        return result;
    }

    private void Type(ReadOnlySpan<byte> data, Tensor tensor)
    {
        var reader = new Reader(data, budget);
        bool hasTensor = false;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field != 1) { reader.Skip(wire); continue; }
            if (hasTensor) Malformed("Duplicate tensor type.");
            hasTensor = true;
            var value = new Reader(reader.Bytes(wire), budget);
            bool hasShape = false;
            while (value.HasData)
            {
                int part = value.Field(out int kind);
                if (part == 1) { if (tensor.DataType != 0) Malformed("Duplicate element type."); tensor.DataType = checked((int)value.Integer(kind)); }
                else if (part == 2) { if (hasShape) Malformed("Duplicate tensor shape."); Shape(value.Bytes(kind), tensor); hasShape = true; }
                else value.Skip(kind);
            }
            if (!hasShape) Malformed("Tensor has no declared shape.");
        }
    }

    private void Shape(ReadOnlySpan<byte> data, Tensor tensor)
    {
        var reader = new Reader(data, budget);
        long product = 1;
        int staticRank = 0;
        while (reader.HasData)
        {
            int field = reader.Field(out int wire);
            if (field != 1) { reader.Skip(wire); continue; }
            if (tensor.Dimensions.Count >= options.MaxRank) Limit("MaxRank exceeded.");
            var dimension = new Reader(reader.Bytes(wire), budget);
            string? value = null;
            while (dimension.HasData)
            {
                int part = dimension.Field(out int kind);
                if (part == 1)
                {
                    if (value != null) Malformed("Dimension has multiple values.");
                    long size = checked((long)dimension.Integer(kind));
                    Dimension(size, ref staticRank, ref product);
                    value = size.ToString(CultureInfo.InvariantCulture);
                }
                else if (part == 2)
                {
                    if (value != null) Malformed("Dimension has multiple values.");
                    value = dimension.Text(kind, options.MaxTensorNameBytes);
                    if (value.Length == 0) Malformed("Dynamic dimension symbol is empty.");
                }
                else dimension.Skip(kind);
            }
            if (value == null) Malformed("Unbounded anonymous dimension is not admitted.");
            tensor.Dimensions.Add(value!);
        }
    }

    private void Depth(int depth) { if (depth > options.MaxGraphDepth) Limit("Graph recursion exceeds MaxGraphDepth."); }
    private static void Limit(string message) => throw new Yolo26InspectionException("ResourceLimitExceeded", message);
    private static void Malformed(string message) => throw new Yolo26InspectionException("OnnxMalformed", message);
}
