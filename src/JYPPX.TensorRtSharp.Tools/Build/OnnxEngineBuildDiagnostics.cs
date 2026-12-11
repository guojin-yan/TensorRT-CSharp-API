using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using JYPPX.TensorRtSharp.Shared.Interop;

namespace JYPPX.TensorRtSharp.Tools;

/// <summary>Formats and writes engine build and runtime reports.</summary>
public static partial class OnnxEngineBuildDiagnostics
{
    /// <summary>Writes the observed build result to the requested report path.</summary>
    public static void WriteReport(OnnxEngineBuildResult result, string reportPath)
    {
        if (result == null)
        {
            throw new ArgumentNullException(nameof(result));
        }

        if (string.IsNullOrWhiteSpace(reportPath))
        {
            return;
        }

        string? directory = Path.GetDirectoryName(Path.GetFullPath(reportPath));
        if (!string.IsNullOrWhiteSpace(directory))
        {
            Directory.CreateDirectory(directory);
        }

        string extension = Path.GetExtension(reportPath);
        string content = string.Equals(extension, ".md", StringComparison.OrdinalIgnoreCase)
            ? ToMarkdown(result)
            : ToJson(result);
        File.WriteAllText(reportPath, content);
    }

}
