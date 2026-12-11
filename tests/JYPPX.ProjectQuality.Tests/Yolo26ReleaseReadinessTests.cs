using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Xunit;

namespace JYPPX.ProjectQuality.Tests;

public sealed class Yolo26ReleaseReadinessTests : IDisposable
{
    private readonly string temporary = Path.Combine(Path.GetTempPath(), "TensorRtSharp401-release-readiness-" + Guid.NewGuid().ToString("N"));
    private static readonly string Commit = new string('1', 40);
    private static readonly string[] Gates = {
        "UPSTREAM-PIN", "M0-OPEN-DECISIONS-CLOSED", "SEVEN-E2E-ONNX-CONTRACTS", "TENSORRT-1011-PARSE-BUILD-RELOAD",
        "TYPED-UINT8-INT32-FLOAT32-IO", "DYNAMIC-OUTPUT-OWNERSHIP", "CONTRACT-CANONICALIZATION-RESOURCE-LIMITS",
        "EXECUTION-COMPLETION-DEVICE-AFFINITY", "OUTPUT-MEMORY-BUDGETS", "ENGINE-CACHE-INTEGRITY-CONCURRENCY",
        "PRECISION-INSPECTOR-EVIDENCE", "MODEL-TRUST-ABI-FINGERPRINT", "NO-CPU-MODEL-SEMANTIC-POSTPROCESS",
        "WINDOWS-FP32-FP16-ALL-TASKS", "LINUX-FP32-FP16-ALL-TASKS", "N-X-SCALE-COVERAGE", "YOLOVISION-TOOLS-MIGRATION",
        "TOOLS-NUGET-PACK", "LOCAL-FEED-PACKAGE-CONSUMER", "LICENSE-AND-REDISTRIBUTION-REVIEW", "DOCUMENTATION", "NO-OPEN-P0-P1" };

    public Yolo26ReleaseReadinessTests() => Directory.CreateDirectory(temporary);

    [Fact]
    public void ExactCommitAndAllHashedReferencesPassMetadataValidation()
    {
        var result = Run(Manifest());
        Assert.True(result.ExitCode == 0, result.Output);
        Assert.Contains("passed", result.Output, StringComparison.OrdinalIgnoreCase);
        // Synthetic metadata exercises the verifier, never a GPU or release qualification.
    }

    [Fact]
    public void HashedExplicitLicenseExceptionIsReportedSeparatelyFromPassedReviews()
    {
        JsonObject record = Manifest();
        AddLicenseWaiver(record);
        var result = Run(record);
        Assert.True(result.ExitCode == 0, result.Output);
        Assert.Contains("passed-with-recorded-user-waiver", result.Output, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("other-gate")]
    [InlineData("missing-reference")]
    [InlineData("review-performed")]
    [InlineData("publication-authorized")]
    [InlineData("review-still-required")]
    [InlineData("changed-waiver")]
    public void LicenseExceptionCannotWaiveOtherGatesOrInventReviewAndPublication(string mutation)
    {
        JsonObject record = Manifest();
        JsonObject gate = AddLicenseWaiver(record);
        if (mutation == "other-gate")
        {
            gate["status"] = "passed";
            record["releaseGates"]![0]!["status"] = "waived-by-user";
        }
        else if (mutation == "missing-reference") gate.Remove("userWaiver");
        else
        {
            string path = Path.Combine(temporary, "waiver.json");
            JsonObject waiver = JsonNode.Parse(File.ReadAllText(path))!.AsObject();
            if (mutation == "review-performed") waiver["userDecision"]!["reviewPerformed"] = true;
            if (mutation == "publication-authorized") waiver["userDecision"]!["formalPublicationAuthorized"] = true;
            if (mutation == "review-still-required") waiver["additionalOwnerReviewRequiredForThisTask"] = true;
            File.WriteAllText(path, waiver.ToJsonString() + "\n");
            if (mutation != "changed-waiver")
            {
                string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
                gate["userWaiver"]!["sha256"] = sha;
                gate["evidence"]![0]!["sha256"] = sha;
            }
        }
        var result = Run(record);
        Assert.True(result.ExitCode != 0, "Verifier accepted " + mutation + ": " + result.Output);
    }

    [Theory]
    [InlineData("pending")]
    [InlineData("missing-gate")]
    [InlineData("duplicate-gate")]
    [InlineData("missing-proof")]
    [InlineData("empty-proof")]
    [InlineData("changed-proof")]
    [InlineData("source-commit")]
    [InlineData("outside-path")]
    [InlineData("string-boolean")]
    public void PublicationVerifierRejectsIncompleteStaleOrEscapingEvidence(string mutation)
    {
        JsonObject record = Manifest();
        JsonArray gates = record["releaseGates"]!.AsArray();
        JsonObject first = gates[0]!.AsObject();
        switch (mutation)
        {
            case "pending": first["status"] = "pending"; break;
            case "missing-gate": gates.RemoveAt(0); break;
            case "duplicate-gate": gates.Add(first.DeepClone()); break;
            case "missing-proof": first.Remove("evidence"); break;
            case "empty-proof": first["evidence"] = new JsonArray(); break;
            case "changed-proof": File.AppendAllText(Path.Combine(temporary, "proof.json"), "changed"); break;
            case "source-commit": record["sourceCommit"] = new string('2', 40); break;
            case "outside-path": first["evidence"]![0]!["path"] = "../outside.json"; break;
            case "string-boolean": first["required"] = "true"; break;
        }
        var result = Run(record);
        Assert.True(result.ExitCode != 0, "Verifier accepted " + mutation + ": " + result.Output);
    }

    [Fact]
    public void ToolsPublicationUsesItsExactIdAndDefaultDisabledAuthorization()
    {
        string workflow = File.ReadAllText(Path.Combine(RepositoryPaths.Root, ".github", "workflows", "package-tools.yml"));
        Assert.Contains("inputs.publish_to_nuget && inputs.owner_publish_approved", workflow, StringComparison.Ordinal);
        Assert.Contains("name: production-release", workflow, StringComparison.Ordinal);
        Assert.Contains("Test-Yolo26ReleaseReadiness.ps1", workflow, StringComparison.Ordinal);
        Assert.Contains("-ExpectedPackageId 'JYPPX.TensorRT.CSharp.API.Tools'", workflow, StringComparison.Ordinal);
        Assert.True(workflow.IndexOf("Test-Yolo26ReleaseReadiness.ps1", StringComparison.Ordinal) < workflow.IndexOf("uses: NuGet/login@v1", StringComparison.Ordinal));
        Assert.DoesNotContain("gh release", workflow, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ReleaseReadinessWorkflowExportsFrozenEvidenceForTheCurrentCommit()
    {
        string workflow = File.ReadAllText(Path.Combine(RepositoryPaths.Root, ".github", "workflows", "v401-release-readiness.yml"));
        string exporter = File.ReadAllText(Path.Combine(RepositoryPaths.Root, "eng", "Export-Yolo26ReleaseReadinessArtifact.ps1"));

        Assert.Contains("default: 4.0.1", workflow, StringComparison.Ordinal);
        Assert.Contains("github.sha", workflow, StringComparison.Ordinal);
        Assert.Contains("Export-Yolo26ReleaseReadinessArtifact.ps1", workflow, StringComparison.Ordinal);
        Assert.Contains("Test-Yolo26ReleaseReadiness.ps1", workflow, StringComparison.Ordinal);
        Assert.Contains("name: v4.0.1-release-readiness", workflow, StringComparison.Ordinal);
        Assert.Contains("retention-days: 30", workflow, StringComparison.Ordinal);
        Assert.Contains("productSourceManifest", exporter, StringComparison.Ordinal);
        Assert.Contains("sourceFiles.Count -ne 942", exporter, StringComparison.Ordinal);
        Assert.Contains("evidenceByPath", exporter, StringComparison.Ordinal);
        Assert.Contains("Get-FileHash", exporter, StringComparison.Ordinal);
        Assert.Contains("$record.version = $CandidateVersion", exporter, StringComparison.Ordinal);
        Assert.Contains("$record.sourceCommit = $ExpectedCommit", exporter, StringComparison.Ordinal);
        Assert.Contains("allowedReleaseSourceChanges", exporter, StringComparison.Ordinal);
        Assert.Contains("pack/JYPPX.TensorRT.CSharp.API.Tools/README.md", exporter, StringComparison.Ordinal);
        Assert.Contains("releaseSourceChanges", exporter, StringComparison.Ordinal);
    }

    private JsonObject Manifest()
    {
        string proof = Path.Combine(temporary, "proof.json");
        File.WriteAllText(proof, "{\"scope\":\"synthetic verifier unit fixture; no runtime proof\"}");
        string sha = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(proof))).ToLowerInvariant();
        return new JsonObject { ["schemaVersion"] = 1, ["planId"] = "tensorrt-csharp-api-4.0.1-yolo26-tools",
            ["version"] = "4.0.1", ["sourceCommit"] = Commit,
            ["releaseGates"] = new JsonArray(Gates.Select(id => (JsonNode)new JsonObject {
                ["id"] = "GATE-" + id, ["phase"] = "pre-release", ["required"] = true, ["status"] = "passed",
                ["evidence"] = new JsonArray(new JsonObject { ["path"] = "proof.json", ["sha256"] = sha }) }).ToArray()) };
    }

    private JsonObject AddLicenseWaiver(JsonObject record)
    {
        string path = Path.Combine(temporary, "waiver.json");
        var waiver = new JsonObject {
            ["schemaVersion"] = 1, ["status"] = "additional-review-waived-by-user",
            ["requiredGate"] = "GATE-LICENSE-AND-REDISTRIBUTION-REVIEW",
            ["userDecision"] = new JsonObject { ["instruction"] = "无需评审",
                ["source"] = "Synthetic metadata-verifier fixture; no actual human approval or GPU qualification",
                ["reviewPerformed"] = false, ["formalPublicationAuthorized"] = false },
            ["additionalOwnerReviewRequiredForThisTask"] = false,
            ["reviewApprovalClaimed"] = false, ["authorizationForPublicRelease"] = false };
        File.WriteAllText(path, waiver.ToJsonString());
        var proof = new JsonObject { ["path"] = "waiver.json",
            ["sha256"] = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant() };
        JsonObject gate = record["releaseGates"]!.AsArray().Select(node => node!.AsObject())
            .Single(node => node["id"]!.GetValue<string>() == "GATE-LICENSE-AND-REDISTRIBUTION-REVIEW");
        gate["status"] = "waived-by-user";
        gate["evidence"] = new JsonArray(proof.DeepClone());
        gate["userWaiver"] = proof.DeepClone();
        return gate;
    }

    private (int ExitCode, string Output) Run(JsonObject record)
    {
        File.WriteAllText(Path.Combine(temporary, "readiness.json"), record.ToJsonString());
        var start = new ProcessStartInfo("pwsh") { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true };
        foreach (string item in new[] { "-NoProfile", "-File", Path.Combine(RepositoryPaths.Root, "eng", "Test-Yolo26ReleaseReadiness.ps1"),
            "-RepositoryRoot", temporary, "-EvidencePath", "readiness.json", "-ExpectedVersion", "4.0.1", "-ExpectedCommit", Commit }) start.ArgumentList.Add(item);
        using var process = Process.Start(start)!;
        var output = process.StandardOutput.ReadToEndAsync();
        var error = process.StandardError.ReadToEndAsync();
        if (!process.WaitForExit(60000)) { process.Kill(true); throw new TimeoutException("Readiness verifier did not finish."); }
        return (process.ExitCode, output.GetAwaiter().GetResult() + error.GetAwaiter().GetResult());
    }

    public void Dispose()
    {
        string absolute = Path.GetFullPath(temporary);
        if (!absolute.StartsWith(Path.GetFullPath(Path.GetTempPath()), StringComparison.OrdinalIgnoreCase) ||
            !Path.GetFileName(absolute).StartsWith("TensorRtSharp401-release-readiness-", StringComparison.Ordinal)) throw new InvalidOperationException("Unexpected test cleanup path.");
        Directory.Delete(absolute, true);
    }
}
