using System.Security.Cryptography;
using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class RuntimeChecks
{
    internal static object Run(Yolo26EngineBuildResult built, string root, string task)
    {
        using var identity = JsonDocument.Parse(built.CanonicalIdentityJson);
        bool fp16 = identity.RootElement.GetProperty("environment").GetProperty("precision").GetString()!.Contains("fp16", StringComparison.Ordinal);
        using var session = new Yolo26Session(built);
        var records = new List<object>();
        Yolo26Result? previous = null;
        string previousHash = "";
        foreach (string path in Directory.GetFiles(root, task + ".*.json").OrderBy(x => x, StringComparer.Ordinal))
        {
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(path));
            JsonElement data = document.RootElement;
            int height = data.GetProperty("images").GetProperty("shape")[1].GetInt32();
            int width = data.GetProperty("images").GetProperty("shape")[2].GetInt32();
            byte[] pixels = Read(data, root, "images");
            var result = session.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24));
            object validation;
            try { validation = Validate(result, data, root, fp16); }
            catch (Exception error) { throw new InvalidOperationException("Reference comparison failed for " + Path.GetFileName(path) + ": " + error.Message, error); }
            if (previous != null) Require(Snapshot(previous) == previousHash, "Next Run changed a previous result.");
            previous = result;
            previousHash = Snapshot(result);
            using var memory = new CudaMemory(pixels.Length);
            memory.CopyFrom<byte>(pixels, pixels.Length);
            using var stream = new CudaStream();
            var device = session.Run(new Yolo26DeviceImageInput(memory, width, height, Yolo26PixelFormat.Rgb24), stream);
            Require(Snapshot(result) == Snapshot(device), "Host/Device results differ.");
            byte[] padded = new byte[(width * 3 + 7) * height];
            for (int row = 0; row < height; row++) pixels.AsSpan(row * width * 3, width * 3).CopyTo(padded.AsSpan(row * (width * 3 + 7)));
            var stride = session.Run(new Yolo26ImageInput(padded, width, height, width * 3 + 7, Yolo26PixelFormat.Rgb24));
            Require(Snapshot(result) == Snapshot(stride), "Row-stride packing changed graph inputs.");
            Expect("InputDataTypeMismatch", () => session.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Bgr24)));
            Expect("OutputContractMismatch", () => session.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24), new Yolo26RunOptions { ScoreThreshold = .1f }));
            Expect("InputShapeOutsideProfile", () => session.Run(new Yolo26ImageInput(pixels, 1, 1, 3, Yolo26PixelFormat.Rgb24)));
            using var bounded = new Yolo26Session(built, new Yolo26SessionOptions { MaxHostResultBytes = 1 });
            Expect("ResourceLimitExceeded", () => bounded.Run(new Yolo26ImageInput(pixels, width, height, width * 3, Yolo26PixelFormat.Rgb24)));
            records.Add(new { fixture = Path.GetFileName(path), shape = new[] { height, width }, validation, hostDeviceExact = true, paddedRowsExact = true, negativeChecks = 4 });
        }
        Require(records.Count != 0, "No raw reference fixtures were found for " + task + ".");
        session.Dispose();
        if (previous != null) Require(Snapshot(previous) == previousHash, "Dispose changed a prior result.");
        return new { status = "passed", cases = records, previousResultsIndependent = true };
    }

    internal static object Validate(Yolo26Result result, JsonElement data, string root, bool fp16)
    {
        object ort = ValidateReference(result, data, root, fp16);
        string inputFile = Path.GetFileName(data.GetProperty("images").GetProperty("file").GetString()!);
        string ptPath = Path.Combine(root, "pytorch", inputFile.Replace(".images.bin", ".json", StringComparison.Ordinal));
        if (File.Exists(ptPath))
        {
            using var pt = JsonDocument.Parse(File.ReadAllText(ptPath));
            return new { onnxRuntime = ort, pytorch = ValidateReference(result, pt.RootElement, root, fp16),
                directPytorchComparison = true };
        }
        Require(Environment.GetEnvironmentVariable("JYPPX_YOLO26_REQUIRE_PT_REFERENCE") != "1", "A direct .pt reference is required for this verifier: " + ptPath);
        return ort;
    }

    internal static object MeasureReference(Yolo26Result result, JsonElement data, string root, bool fp16, out bool passed)
    {
        var failures = new List<string>();
        object? metrics = null;
        try { metrics = ValidateReference(result, data, root, fp16, failures); }
        catch (InvalidOperationException error) { failures.Add(error.Message); }
        passed = failures.Count == 0;
        return new { passed, metrics, failures, thresholds = fp16 ? "fixed-mixed-fp16" : "fixed-fp32-no-tf32" };
    }

    private static object ValidateReference(Yolo26Result result, JsonElement data, string root, bool fp16, List<string>? thresholdFailures = null)
    {
        void Threshold(bool value, string message)
        {
            if (value) return;
            if (thresholdFailures == null) Require(false, message);
            else thresholdFailures.Add(message);
        }
        double scoreLimit = fp16 ? .005 : .001;
        if (result is Yolo26SemanticSegmentationResult semantic)
        {
            int[] expected = Ints(Read(data, root, "class_map"));
            int[] actual = semantic.ClassMap.ToArray();
            Require(actual.Length == expected.Length, "Semantic shape/element count differs.");
            double agree = (double)actual.Zip(expected).Count(x => x.First == x.Second) / actual.Length;
            Threshold(agree >= (fp16 ? .990 : .995), "Semantic pixel agreement failed: " + agree);
            var classCounts = new Dictionary<int, (long Intersection, long Union)>();
            for (int i = 0; i < actual.Length; i++)
            {
                int a = actual[i], e = expected[i];
                classCounts.TryGetValue(a, out var ac);
                classCounts[a] = (ac.Intersection + (a == e ? 1 : 0), ac.Union + 1);
                if (a != e) { classCounts.TryGetValue(e, out var ec); classCounts[e] = (ec.Intersection, ec.Union + 1); }
            }
            var perClassIoU = classCounts.OrderBy(x => x.Key).Select(x => new { classId = x.Key,
                intersection = x.Value.Intersection, union = x.Value.Union, iou = (double)x.Value.Intersection / x.Value.Union }).ToArray();
            return new { pixelAgreement = agree, perClassIoU, meanIoU = perClassIoU.Average(x => x.iou) };
        }
        if (result is Yolo26DepthResult depth)
        {
            float[] expected = Floats(Read(data, root, "depth_map")), actual = depth.DepthMap.ToArray();
            Require(actual.Length == expected.Length, "Depth shape/element count differs.");
            byte[]? valid = data.TryGetProperty("valid_mask", out _) ? Read(data, root, "valid_mask") : null;
            if (valid != null) Require(depth.ValidMask != null && depth.ValidMask.ToArray().SequenceEqual(valid), "Depth valid mask differs.");
            else Require(depth.ValidMask == null, "Unexpected depth valid mask.");
            double absolute = 0, relative = 0;
            double totalAbsolute = 0, totalSquared = 0, totalRelative = 0;
            int validCount = 0;
            double[] absoluteErrors = new double[actual.Length], relativeErrors = new double[actual.Length];
            for (int i = 0; i < actual.Length; i++) {
                if (valid != null && valid[i] == 0) continue;
                double error = Math.Abs(actual[i] - expected[i]), rel = error / Math.Max(Math.Abs(expected[i]), 1e-12);
                absolute = Math.Max(absolute, error); relative = Math.Max(relative, rel);
                totalAbsolute += error; totalSquared += error * error; totalRelative += rel;
                absoluteErrors[validCount] = error; relativeErrors[validCount++] = rel; }
            Require(validCount > 0, "Depth reference has no valid pixels.");
            Array.Sort(absoluteErrors, 0, validCount); Array.Sort(relativeErrors, 0, validCount);
            int rank = Math.Max(0, (int)Math.Ceiling(validCount * .99) - 1);
            Threshold(fp16 ? absoluteErrors[rank] <= .05 && relativeErrors[rank] <= .01 : absolute <= .005 && relative <= .002, "Metric depth error failed.");
            return new { validPixels = validCount, maximumAbsoluteMeters = absolute, maximumRelativeError = relative,
                meanAbsoluteMeters = totalAbsolute / validCount, rmseMeters = Math.Sqrt(totalSquared / validCount),
                absRel = totalRelative / validCount, p99AbsoluteMeters = absoluteErrors[rank], p99RelativeError = relativeErrors[rank] };
        }
        if (result is Yolo26ClassificationResult classification)
        {
            int[] ids = Ints(Read(data, root, "class_ids"));
            float[] scores = Floats(Read(data, root, "scores"));
            Require(classification.Classes.Select(x => x.ClassId).SequenceEqual(ids), "Classification IDs differ.");
            float error = classification.Classes.Select((x, i) => Math.Abs(x.Score - scores[i])).Max();
            Threshold(error <= scoreLimit, $"Classification scores differ: maximum={error:R}, limit={scoreLimit:R}.");
            return new { maximumScoreError = error };
        }
        int count = Ints(Read(data, root, "num_detections"))[0];
        int[] classes = Ints(Read(data, root, "class_ids"));
        float[] expectedScores = Floats(Read(data, root, "scores"));
        if (result is Yolo26ObbResult obb)
        {
            Require(obb.Boxes.Count == count, "OBB count differs.");
            float[] boxes = Floats(Read(data, root, "obb_boxes"));
            double coordinate = 0, angle = 0, score = 0, rotatedMinimum = 1;
            for (int i = 0; i < count; i++)
            {
                var b = obb.Boxes[i];
                Require(b.ClassId == classes[i], "OBB classes/order differ.");
                float[] values = { b.CenterX, b.CenterY, b.Width, b.Height };
                for (int j = 0; j < 4; j++) coordinate = Math.Max(coordinate, Math.Abs(values[j] - boxes[i*5+j]));
                double angleError = Math.Abs(b.Angle - boxes[i*5+4]) % Math.PI;
                angle = Math.Max(angle, Math.Min(angleError, Math.PI - angleError));
                score = Math.Max(score, Math.Abs(b.Score - expectedScores[i]));
                rotatedMinimum = Math.Min(rotatedMinimum, RotatedIoU(new double[] { b.CenterX, b.CenterY, b.Width, b.Height, b.Angle },
                    boxes.AsSpan(i*5, 5).ToArray().Select(x => (double)x).ToArray()));
            }
            Threshold(rotatedMinimum >= (fp16 ? .990 : .995) && angle <= (fp16 ? .01 : .002) && score <= scoreLimit, "OBB final rotated IoU/angle/scores differ.");
            return new { maximumCoordinatePixels = coordinate, maximumAngleRadians = angle, maximumScoreError = score, minimumRotatedBoxIoU = rotatedMinimum };
        }
        var detections = result switch {
            Yolo26DetectionResult r => r.Detections,
            Yolo26PoseResult r => r.Poses.Select(x => x.Detection).ToArray(),
            Yolo26InstanceSegmentationResult r => r.Instances.Select(x => x.Detection).ToArray(),
            _ => throw new InvalidOperationException("Unknown task result.") };
        Require(detections.Count == count, "Detection count differs.");
        float[] horizontal = Floats(Read(data, root, "boxes"));
        double minimumIoU = 1, maximumScore = 0;
        for (int i = 0; i < count; i++)
        {
            var actual = detections[i]; int j = i*4;
            Require(actual.ClassId == classes[i], "Detection classes/order differ.");
            var a = actual.Box;
            double area = Math.Max(0,a.X2-a.X1)*Math.Max(0,a.Y2-a.Y1);
            double expectedArea = Math.Max(0,horizontal[j+2]-horizontal[j])*Math.Max(0,horizontal[j+3]-horizontal[j+1]);
            double intersection = Math.Max(0,Math.Min(a.X2,horizontal[j+2])-Math.Max(a.X1,horizontal[j]))*Math.Max(0,Math.Min(a.Y2,horizontal[j+3])-Math.Max(a.Y1,horizontal[j+1]));
            minimumIoU = Math.Min(minimumIoU, intersection / Math.Max(area+expectedArea-intersection,1e-12));
            maximumScore = Math.Max(maximumScore,Math.Abs(actual.Score-expectedScores[i]));
        }
        Threshold(minimumIoU >= (fp16 ? .995 : .999) && maximumScore <= scoreLimit,
            "Detection numeric thresholds failed: minimumIoU=" + minimumIoU + "; maximumScoreError=" + maximumScore + "; fp16=" + fp16);
        double taskError = 0, maximumKeypointConfidenceError = 0, minimumMaskIoU = 1;
        if (result is Yolo26PoseResult poses)
        {
            float[] points = Floats(Read(data, root, "keypoints"));
            for(int i=0;i<count;i++) for(int k=0;k<poses.Poses[i].Keypoints.Count;k++)
            {
                int j=(i*poses.Poses[i].Keypoints.Count+k)*3; var p=poses.Poses[i].Keypoints[k];
                if(points[j+2]>=.5) taskError=Math.Max(taskError,Math.Sqrt(Math.Pow(p.X-points[j],2)+Math.Pow(p.Y-points[j+1],2)));
                maximumKeypointConfidenceError = Math.Max(maximumKeypointConfidenceError, Math.Abs(p.Confidence-points[j+2]));
            }
            Threshold(maximumKeypointConfidenceError <= scoreLimit, "Keypoint confidence differs: maximum=" + maximumKeypointConfidenceError);
            Threshold(taskError<=(fp16 ? 4 : 1),"Visible keypoint coordinate threshold failed.");
        }
        if(result is Yolo26InstanceSegmentationResult instances)
        {
            byte[] masks=Read(data,root,"masks"); int pixels=result.Width*result.Height;
            double minimum=1;
            for(int i=0;i<count;i++)
            {
                byte[] actual=instances.Instances[i].Mask.ToArray(); long intersection=0,union=0;
                for(int p=0;p<pixels;p++){ if((actual[p]&masks[i*pixels+p])!=0)intersection++;if((actual[p]|masks[i*pixels+p])!=0)union++; }
                minimum=Math.Min(minimum,union==0?1:(double)intersection/union);
            }
            Threshold(minimum>=(fp16 ? .985 : .990),"Instance mask IoU failed.");taskError=1-minimum;minimumMaskIoU=minimum;
        }
        return new { minimumBoxIoU=minimumIoU,maximumScoreError=maximumScore,taskError,
            maximumKeypointConfidenceError = result is Yolo26PoseResult ? (double?)maximumKeypointConfidenceError : null,
            minimumMaskIoU = result is Yolo26InstanceSegmentationResult ? (double?)minimumMaskIoU : null };
    }

    private static double RotatedIoU(double[] first, double[] second)
    {
        var origin = ((first[0]+second[0])/2, (first[1]+second[1])/2);
        List<(double X,double Y)> Polygon(double[] b) => new[] { (-1,-1),(1,-1),(1,1),(-1,1) }.Select(p => {
            double x=p.Item1*b[2]/2,y=p.Item2*b[3]/2,c=Math.Cos(b[4]),s=Math.Sin(b[4]);
            return (x*c-y*s+b[0]-origin.Item1,x*s+y*c+b[1]-origin.Item2); }).ToList();
        double Cross((double X,double Y) a,(double X,double Y) b) => a.X*b.Y-a.Y*b.X;
        (double X,double Y) Sub((double X,double Y) a,(double X,double Y) b) => (a.X-b.X,a.Y-b.Y);
        var subject=Polygon(first);var clip=Polygon(second);
        for(int edgeIndex=0;edgeIndex<4 && subject.Count!=0;edgeIndex++)
        {
            var start=clip[edgeIndex];var edge=Sub(clip[(edgeIndex+1)%4],start);var source=subject;subject=new();
            var previous=source[^1];double previousSide=Cross(edge,Sub(previous,start));
            foreach(var point in source)
            {
                double side=Cross(edge,Sub(point,start));
                if((side>=0)!=(previousSide>=0)) {double t=previousSide/(previousSide-side);subject.Add((previous.X+t*(point.X-previous.X),previous.Y+t*(point.Y-previous.Y)));}
                if(side>=0)subject.Add(point);previous=point;previousSide=side;
            }
        }
        double twice=0;for(int i=0;i<subject.Count;i++)twice+=Cross(subject[i],subject[(i+1)%subject.Count]);
        double intersection=Math.Abs(twice)/2,union=first[2]*first[3]+second[2]*second[3]-intersection;
        return union>0?Math.Clamp(intersection/union,0,1):1;
    }

    internal static string Snapshot(Yolo26Result result)
    {
        // Dense payloads are hashed as their exact binary values, avoiding a
        // payload-sized JSON document in long-running validation hosts.
        if (result is Yolo26SemanticSegmentationResult semantic)
            return Convert.ToHexString(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(semantic.ClassMap.ToArray().AsSpan())));
        if (result is Yolo26DepthResult depth)
            return Convert.ToHexString(SHA256.HashData(System.Runtime.InteropServices.MemoryMarshal.AsBytes(depth.DepthMap.ToArray().AsSpan()))) +
                (depth.ValidMask == null ? "" : Convert.ToHexString(SHA256.HashData(depth.ValidMask.ToArray())));
        object value=result switch {
            Yolo26SemanticSegmentationResult r=>r.ClassMap.ToArray(),Yolo26DepthResult r=>r.DepthMap.ToArray(),
            Yolo26ClassificationResult r=>r.Classes,Yolo26ObbResult r=>r.Boxes,Yolo26DetectionResult r=>r.Detections,
            Yolo26PoseResult r=>r.Poses,Yolo26InstanceSegmentationResult r=>r.Instances.Select(x=>new{x.Detection,mask=Convert.ToHexString(SHA256.HashData(x.Mask.ToArray()))}).ToArray(),
            _=>throw new InvalidOperationException()};
        return Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(value)));
    }
    private static byte[] Read(JsonElement data,string root,string name)=>File.ReadAllBytes(Path.Combine(root,data.GetProperty(name).GetProperty("file").GetString()!));
    private static float[] Floats(byte[] bytes){var a=new float[bytes.Length/4];Buffer.BlockCopy(bytes,0,a,0,bytes.Length);return a;}
    private static int[] Ints(byte[] bytes){var a=new int[bytes.Length/4];Buffer.BlockCopy(bytes,0,a,0,bytes.Length);return a;}
    private static void Require(bool value,string message){if(!value)throw new InvalidOperationException(message);}
    private static void Expect(string code,Action action){try{action();}catch(Yolo26Exception e)when(e.Code==code){return;}throw new InvalidOperationException("Expected "+code);}
}
