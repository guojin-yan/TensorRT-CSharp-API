#if JYPPX_YOLO26_TOOLS || JYPPX_PROJECT_QUALITY_SOURCE_HOST
using System;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;
using JYPPX.SampleSupport;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

namespace YoloVisionSample;

internal static class Yolo26Command
{
    internal static int Run(string[] args)
    {
        if (SampleCommandLine.HasSwitch(args, "--help"))
        {
            Console.WriteLine("YoloVision --yolo26 --onnx trusted.e2e.onnx --image decoded-file --cache directory --output result.json [--visualization result.svg] [--fp16] [--preflight]");
            Console.WriteLine("Raw RGB input: --input-data pixels.rgb --width W --height H. Graph owns all model preprocessing and finalization.");
            return 0;
        }
        try
        {
            string onnx = Required(args, "--onnx");
            var inspection = Yolo26OnnxInspector.Inspect(onnx);
            if (!inspection.IsCompatible)
            {
                Console.Error.WriteLine(JsonSerializer.Serialize(inspection.Diagnostics));
                return 2;
            }
            Console.WriteLine("YoloVision Pipeline=yolo26-contract-onnx Task=" + inspection.Contract!.Task + " HostModelSemantics=False AdditionalNms=False");
            if (SampleCommandLine.HasSwitch(args, "--preflight"))
            {
                Console.WriteLine(JsonSerializer.Serialize(new { inspection.IsCompatible, inspection.OnnxSha256, inspection.Contract.Sha256,
                    inspection.Contract.Task, parserExecuted = false, runtimeValidated = false }));
                return 0;
            }
            string cache = Required(args, "--cache");
            string output = Path.GetFullPath(Required(args, "--output"));
            string imagePath = SampleCommandLine.GetStringArgument(args, "--image", "");
            SampleRgbImage image;
            if (imagePath.Length != 0) image = OpenCvSampleRgbImageDecoder.Decode(imagePath);
            else
            {
                string input = Required(args, "--input-data");
                int width = int.Parse(Required(args, "--width"), System.Globalization.CultureInfo.InvariantCulture);
                int height = int.Parse(Required(args, "--height"), System.Globalization.CultureInfo.InvariantCulture);
                image = new SampleRgbImage(width, height, File.ReadAllBytes(input));
            }
            if (inspection.Contract.Data.GetProperty("pixels").GetProperty("colorOrder").GetString() != "RGB")
                throw new ArgumentException("This command's decoder emits RGB; supply an RGB-contract ONNX.");
            var built = new Yolo26EngineBuilder().Build(onnx, new Yolo26EngineBuildOptions { CacheDirectory = cache,
                Fp16 = SampleCommandLine.HasSwitch(args, "--fp16") });
            using var session = new Yolo26Session(built);
            var result = session.Run(new Yolo26ImageInput(image.Pixels, image.Width, image.Height, checked(image.Width * 3), Yolo26PixelFormat.Rgb24));
            Directory.CreateDirectory(Path.GetDirectoryName(output)!);
            object payload = Payload(result, output);
            File.WriteAllText(output, JsonSerializer.Serialize(new { schemaVersion = 1, pipeline = "yolo26-contract-onnx",
                hostModelSemantics = false, additionalNms = false, task = inspection.Contract.Task,
                result.Width, result.Height, elapsedMilliseconds = result.InferenceDuration.TotalMilliseconds,
                built.CacheKey, built.Cache.CacheHit, contractSha256 = built.Contract.Sha256, result = payload }, new JsonSerializerOptions { WriteIndented = true }));
            string visual = SampleCommandLine.GetStringArgument(args, "--visualization", "");
            if (visual.Length != 0) Yolo26Visualization.Write(visual, image, result, built.Contract);
            Console.WriteLine("YoloVision SynchronousCompleted=True Result=" + output);
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine("Yolo26 " + error.GetType().Name + ": " + error.Message);
            return 2;
        }
    }

    private static string Required(string[] args, string name)
    {
        string value = SampleCommandLine.GetStringArgument(args, name, "");
        return string.IsNullOrWhiteSpace(value) ? throw new ArgumentException(name + " is required.") : value;
    }

    private static object Payload(Yolo26Result result, string output)
    {
        object Dense<T>(Yolo26DenseMap<T> map, string suffix, string dtype) where T : unmanaged
        {
            T[] values = map.ToArray();
            byte[] bytes = new byte[Buffer.ByteLength(values)];
            Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            string path = output + suffix;
            File.WriteAllBytes(path, bytes);
            return new { file = Path.GetFileName(path), dtype, width = map.Width, height = map.Height,
                sha256 = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant() };
        }
        return result switch {
            Yolo26DetectionResult r => new { detections = r.Detections },
            Yolo26ClassificationResult r => new { classes = r.Classes },
            Yolo26PoseResult r => new { poses = r.Poses },
            Yolo26ObbResult r => new { boxes = r.Boxes },
            Yolo26SemanticSegmentationResult r => new { classMap = Dense(r.ClassMap, ".class-map.i32", "Int32") },
            Yolo26DepthResult r => new { unit = "meter", depthMap = Dense(r.DepthMap, ".depth.f32", "Float32"),
                validMask = r.ValidMask == null ? null : Dense(r.ValidMask, ".valid-mask.u8", "UInt8") },
            Yolo26InstanceSegmentationResult r => new { instances = r.Instances.Select((x, i) => new { x.Detection,
                mask = Dense(x.Mask, ".mask-" + i + ".u8", "UInt8") }).ToArray() },
            _ => throw new NotSupportedException("Unknown YOLO26 result task.") };
    }
}
#endif
