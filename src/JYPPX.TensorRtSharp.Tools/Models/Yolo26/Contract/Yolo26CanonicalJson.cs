using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Text.Json;

namespace JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class Yolo26CanonicalJson
{
    internal static string Normalize(string json, int maximumBytes)
    {
        if (Encoding.UTF8.GetByteCount(json) > maximumBytes)
            throw new Yolo26InspectionException("ResourceLimitExceeded", "Contract JSON exceeds MaxContractBytes.");
        using JsonDocument document = JsonDocument.Parse(json, new JsonDocumentOptions { MaxDepth = 32 });
        var text = new StringBuilder();
        Write(document.RootElement, text);
        if (Encoding.UTF8.GetByteCount(text.ToString()) > maximumBytes)
            throw new Yolo26InspectionException("ResourceLimitExceeded", "Canonical contract exceeds MaxContractBytes.");
        return text.ToString();
    }

    private static void Write(JsonElement value, StringBuilder text)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                var properties = new SortedDictionary<string, JsonElement>(StringComparer.Ordinal);
                foreach (JsonProperty property in value.EnumerateObject())
                    if (!properties.TryAdd(property.Name, property.Value))
                        throw new Yolo26InspectionException("OnnxMalformed", "Duplicate contract JSON key: " + property.Name);
                text.Append('{');
                bool first = true;
                foreach (var property in properties)
                {
                    if (!first) text.Append(',');
                    first = false;
                    String(property.Key, text);
                    text.Append(':');
                    Write(property.Value, text);
                }
                text.Append('}');
                break;
            case JsonValueKind.Array:
                text.Append('[');
                bool firstElement = true;
                foreach (JsonElement element in value.EnumerateArray())
                {
                    if (!firstElement) text.Append(',');
                    firstElement = false;
                    Write(element, text);
                }
                text.Append(']');
                break;
            case JsonValueKind.String: String(value.GetString()!, text); break;
            case JsonValueKind.Number: text.Append(Number(value.GetRawText())); break;
            case JsonValueKind.True: text.Append("true"); break;
            case JsonValueKind.False: text.Append("false"); break;
            case JsonValueKind.Null: text.Append("null"); break;
            default: throw new JsonException("Unsupported JSON value.");
        }
    }

    private static void String(string value, StringBuilder text)
    {
        text.Append('"');
        for (int i = 0; i < value.Length; i++)
        {
            char ch = value[i];
            if (char.IsSurrogate(ch))
            {
                if (!char.IsHighSurrogate(ch) || i + 1 == value.Length || !char.IsLowSurrogate(value[i + 1]))
                    throw new JsonException("Unpaired Unicode surrogate.");
                text.Append(ch).Append(value[++i]);
                continue;
            }
            switch (ch)
            {
                case '"': text.Append("\\\""); break;
                case '\\': text.Append("\\\\"); break;
                case '\b': text.Append("\\b"); break;
                case '\f': text.Append("\\f"); break;
                case '\n': text.Append("\\n"); break;
                case '\r': text.Append("\\r"); break;
                case '\t': text.Append("\\t"); break;
                default:
                    if (ch < 32) text.Append("\\u").Append(((int)ch).ToString("x4", CultureInfo.InvariantCulture));
                    else text.Append(ch);
                    break;
            }
        }
        text.Append('"');
    }

    private static string Number(string source)
    {
        if (source.Length > 2200) throw new JsonException("JSON number exceeds digit budget.");
        bool negative = source[0] == '-';
        string unsigned = negative ? source.Substring(1) : source;
        int exponentAt = unsigned.IndexOfAny(new[] { 'e', 'E' });
        int exponent = 0;
        if (exponentAt >= 0)
        {
            if (!int.TryParse(unsigned.Substring(exponentAt + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out exponent) || Math.Abs((long)exponent) > 2048)
                throw new JsonException("JSON exponent exceeds budget.");
            unsigned = unsigned.Substring(0, exponentAt);
        }
        int point = unsigned.IndexOf('.');
        int decimalAt = (point >= 0 ? point : unsigned.Length) + exponent;
        string digits = unsigned.Replace(".", "");
        if (digits.Length > 1024) throw new JsonException("JSON number exceeds 1024 digits.");
        int first = 0;
        while (first < digits.Length && digits[first] == '0') first++;
        if (first == digits.Length) return "0";
        int magnitude = decimalAt - first - 1;
        if (Math.Abs((long)magnitude) > 1024) throw new JsonException("JSON magnitude exceeds budget.");
        digits = digits.Substring(first);
        decimalAt -= first;
        string result = decimalAt <= 0 ? "0." + new string('0', -decimalAt) + digits
            : decimalAt >= digits.Length ? digits + new string('0', decimalAt - digits.Length)
            : digits.Insert(decimalAt, ".");
        if (result.IndexOf('.') >= 0) result = result.TrimEnd('0').TrimEnd('.');
        return negative ? "-" + result : result;
    }
}
