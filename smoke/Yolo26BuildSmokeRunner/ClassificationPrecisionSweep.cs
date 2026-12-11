using System.Security.Cryptography;
using System.Text.Json;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class ClassificationPrecisionSweep
{
    internal static int Run(string[] args)
    {
        if (args.Length != 5)
            throw new ArgumentException("--classification-precision-sweep <onnx> <owned-cache> <profile-fixtures> <extended-fixtures> <report>");
        var variants = new List<object>();
        foreach (string layer in new[] { "", "/model.10/conv/conv/Conv", "/model.9/cv2/conv/Conv" })
        {
            Console.WriteLine("Classification precision sweep: " + (layer.Length == 0 ? "existing-default" : layer));
            var built = new Yolo26EngineBuilder().Build(args[0], new Yolo26EngineBuildOptions {
                CacheDirectory = args[1], Fp16 = true,
                Fp16ConvolutionLayers = layer.Length == 0 ? Array.Empty<string>() : new[] { layer } });
            using var session = new Yolo26Session(built);
            var cases = new List<object>();
            foreach (string root in new[] { args[2], args[3] })
                foreach (string path in Directory.GetFiles(root, "classify.*.json").OrderBy(x => x, StringComparer.Ordinal))
                {
                    using var fixture = JsonDocument.Parse(File.ReadAllBytes(path));
                    JsonElement image = fixture.RootElement.GetProperty("images");
                    int height = image.GetProperty("shape")[1].GetInt32(), width = image.GetProperty("shape")[2].GetInt32();
                    byte[] pixels = File.ReadAllBytes(Path.Combine(root, image.GetProperty("file").GetString()!));
                    var result = (Yolo26ClassificationResult)session.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24));
                    var comparisons = new List<object>();
                    foreach (string reference in new[] { path, Path.Combine(root, "pytorch", Path.GetFileName(path)) })
                    {
                        using var expected = JsonDocument.Parse(File.ReadAllBytes(reference));
                        byte[] rawScores = File.ReadAllBytes(Path.Combine(root, expected.RootElement.GetProperty("scores").GetProperty("file").GetString()!));
                        byte[] rawIds = File.ReadAllBytes(Path.Combine(root, expected.RootElement.GetProperty("class_ids").GetProperty("file").GetString()!));
                        float[] scores = new float[rawScores.Length / sizeof(float)];
                        int[] ids = new int[rawIds.Length / sizeof(int)];
                        Buffer.BlockCopy(rawScores, 0, scores, 0, rawScores.Length);
                        Buffer.BlockCopy(rawIds, 0, ids, 0, rawIds.Length);
                        bool idsEqual = result.Classes.Select(x => x.ClassId).SequenceEqual(ids);
                        float error = result.Classes.Select((x, i) => Math.Abs(x.Score - scores[i])).Max();
                        comparisons.Add(new { reference = reference == path ? "onnxruntime" : "pytorch",
                            idsEqual, maximumScoreError = error, limit = .005, passed = idsEqual && error <= .005,
                            actualScores = result.Classes.Select(x => x.Score).ToArray(), expectedScores = scores,
                            actualIds = result.Classes.Select(x => x.ClassId).ToArray(), expectedIds = ids });
                    }
                    cases.Add(new { fixture = Path.GetFileName(path), inputSha256 = Convert.ToHexString(SHA256.HashData(pixels)).ToLowerInvariant(),
                        shape = new[] { height, width }, comparisons });
                }
            using var identity = JsonDocument.Parse(built.CanonicalIdentityJson);
            variants.Add(new { requestedLayer = layer.Length == 0 ? "existing-default" : layer, built.CacheKey,
                built.Cache.EngineSha256, built.Cache.CacheHit, identity = identity.RootElement.Clone(), cases });
            File.WriteAllText(args[4], JsonSerializer.Serialize(new { schemaVersion = 1, status = "observations-recorded",
                recordedAtUtc = DateTimeOffset.UtcNow, scope = "Classification mixed FP16 policy qualification; fixed .005 threshold",
                packageVersion = typeof(Yolo26Session).Assembly.GetCustomAttributesData().FirstOrDefault(x => x.AttributeType.Name == "AssemblyInformationalVersionAttribute")?.ConstructorArguments[0].Value,
                variants, releaseGatesPromoted = false }, new JsonSerializerOptions { WriteIndented = true }));
        }
        return 0;
    }
}
