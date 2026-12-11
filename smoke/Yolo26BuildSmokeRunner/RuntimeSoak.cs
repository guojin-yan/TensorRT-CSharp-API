using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using JYPPX.CudaSharp;
using JYPPX.TensorRtSharp;
using JYPPX.TensorRtSharp.Shared.Interop;
using JYPPX.TensorRtSharp.Tools;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

internal static class RuntimeSoak
{
    private const int Warmup = 32;
    private sealed class Transfer : IDisposable
    {
        internal readonly string Name;
        internal readonly bool Input;
        internal readonly CudaMemory Device;
        internal readonly CudaPinnedMemory Host;
        internal readonly byte[] Bytes;
        internal Transfer(string name, bool input, int size)
        {
            Name=name;Input=input;Bytes=new byte[size];Device=new CudaMemory(size);
            try { Host=new CudaPinnedMemory(size); }
            catch { Device.Dispose();throw; }
        }
        public void Dispose(){Host.Dispose();Device.Dispose();}
    }

    internal static int Run(string[] args)
    {
        if(args.Length!=4 || !int.TryParse(args[3],out int iterations) || iterations<1000 || iterations>100000)
            throw new ArgumentException("--soak <onnx-directory> <owned-cache> <report> <1000..100000 iterations>");
        var workloads=new List<object>();
        try
        {
            using var logger=new TensorRtLogger(TensorRtApiLine.TensorRt10);
            using var runtime=new TensorRtRuntime(logger);
            using(var builder=new TensorRtBuilder(logger))
            using(var config=builder.CreateBuilderConfig())
            using(var network=builder.CreateNetwork(TensorRtNetworkDefinitionCreationFlags.ExplicitBatch))
            {
                config.ClearFlag(TensorRtBuilderFlag.Tf32);config.SetMemoryPoolLimit(TensorRtMemoryPoolType.Workspace,67108864);
                config.SetMaxAuxStreams(0);
                using var left=network.AddInput("left",TensorRtDataType.Float,new TensorRtDims(new[]{-1,4}));
                using var right=network.AddInput("right",TensorRtDataType.Float,new TensorRtDims(new[]{-1,4}));
                using var sum=network.AddElementWise(left,right,TensorRtElementWiseOperation.Sum);
                using var sub=network.AddElementWise(left,right,TensorRtElementWiseOperation.Subtract);
                using var sumTensor=sum.GetOutput(0);using var subTensor=sub.GetOutput(0);
                sumTensor.Name="sum";subTensor.Name="difference";network.MarkOutput(sumTensor);network.MarkOutput(subTensor);
                using var profile=builder.CreateOptimizationProfile();
                foreach(string name in new[]{"left","right"}) profile.SetShape(name,new TensorRtDims(new[]{1,4}),new TensorRtDims(new[]{2,4}),new TensorRtDims(new[]{8,4}));
                config.AddOptimizationProfile(profile);
                using var serialized=builder.BuildSerializedNetwork(network,config);
                using var engine=runtime.Deserialize(serialized);
                workloads.Add(Measure(engine,iterations,true,null,null,Hash(serialized.ToArray())));
            }
            Save("numeric-passed");
            var built=new Yolo26EngineBuilder().Build(Path.Combine(args[0],"detect.e2e.onnx"),new Yolo26EngineBuildOptions{CacheDirectory=args[1]});
            string raw=Path.Combine(Path.GetDirectoryName(args[0])!,"cases.raw");
            RuntimeChecks.Run(built,raw,"detect");
            string fixture=Directory.GetFiles(raw,"detect.*.json").OrderBy(x=>x,StringComparer.Ordinal).First();
            using var reference=JsonDocument.Parse(File.ReadAllBytes(fixture));
            using(var engine=runtime.Deserialize(built.Cache.GetEngineBytes()))
                workloads.Add(Measure(engine,iterations,false,reference.RootElement,raw,built.Cache.EngineSha256));
            Save("passed");return 0;
        }
        catch(Exception error){Save("failed",error);Console.WriteLine(error);return 1;}
        void Save(string status,Exception? error=null)=>File.WriteAllText(args[2],JsonSerializer.Serialize(new{
            schemaVersion=1,status,recordedAtUtc=DateTimeOffset.UtcNow,warmup=Warmup,iterations,workloads,
            environment=new{os=System.Runtime.InteropServices.RuntimeInformation.OSDescription,gpu=CudaDevice.GetInfo(CudaDevice.Current).Name,
                cudaRuntime=CudaDevice.RuntimeVersion,cudaDriver=CudaDevice.DriverVersion,tensorRt=TensorRtEnvironmentProbe.GetGlobalRuntimeVersion(TensorRtApiLine.TensorRt10).ToString(),
                coreVersion=typeof(TensorRtEngine).Assembly.GetName().Version?.ToString(),toolsVersion=typeof(BoundedLatencyHistogram).Assembly.GetName().Version?.ToString()},
            failure=error?.ToString(),releaseGatesPromoted=false},new JsonSerializerOptions{WriteIndented=true}));
    }

    internal static object Measure(TensorRtEngine engine,int iterations,bool numeric,JsonElement? fixture,string? raw,string engineSha,
        string visualTask="detect",long transferBudgetBytes=16777216)
    {
        Console.WriteLine("Soak starting "+(numeric?"numeric-add-sub":"yolo26-"+visualTask));
        var before=Resource();
        var transfers=new List<Transfer>();
        var stages=Enumerable.Range(0,6).Select(_=>new BoundedLatencyHistogram()).ToArray();
        var samples=Enumerable.Range(0,stages.Length).Select(_=>new double[iterations]).ToArray();
        var resources=new List<object>(12);
        long allocated=0;double wall=0;bool disposed=false;long ownedBytes=0;
        try
        {
            using var context=engine.CreateExecutionContext();using var bindings=new TensorRtInferenceBindings(engine,context);
            using var stream=new CudaStream();using var start=new CudaEvent();using var h2d=new CudaEvent();using var gpu=new CudaEvent();using var d2h=new CudaEvent();
            var shapes=new[]{new TensorRtDims(new[]{1,4}),new TensorRtDims(new[]{2,4}),new TensorRtDims(new[]{8,4}),new TensorRtDims(new[]{1,4})};
            if(numeric)
            {
                foreach(var item in new[]{("right",true),("left",true),("sum",false),("difference",false)})transfers.Add(new Transfer(item.Item1,item.Item2,128));
                foreach(var transfer in transfers.Where(x=>x.Input))
                {
                    float[] data=Enumerable.Range(0,32).Select(i=>transfer.Name=="left"?(float)(3*i-17):(float)(5-2*i)).ToArray();
                    Buffer.BlockCopy(data,0,transfer.Bytes,0,128);transfer.Host.CopyFrom(transfer.Bytes);
                }
            }
            else
            {
                JsonElement data=fixture!.Value;
                foreach(var tensor in bindings.Report.Tensors)
                {
                    var record=data.GetProperty(tensor.Name);byte[] values=File.ReadAllBytes(Path.Combine(raw!,record.GetProperty("file").GetString()!));
                    var transfer=new Transfer(tensor.Name,tensor.IOMode==TensorRtIOMode.Input,values.Length);transfers.Add(transfer);
                    var shape=new TensorRtDims(record.GetProperty("shape").EnumerateArray().Select(x=>x.GetInt32()).ToArray());
                    if(transfer.Input){values.CopyTo(transfer.Bytes,0);transfer.Host.CopyFrom(transfer.Bytes);bindings.SetInputShape(tensor.Name,shape);}
                    bindings.UseDeviceBuffer(tensor.Name,transfer.Device,shape);
                }
                bindings.BindAll();
            }
            ownedBytes=transfers.Sum(x=>(long)x.Bytes.Length*2);
            if(ownedBytes>transferBudgetBytes)throw new InvalidOperationException("Benchmark transfer budget exceeded "+transferBudgetBytes+" bytes.");
            var expectedVisual=new Dictionary<string,byte[]>(StringComparer.Ordinal);
            for(int step=-Warmup;step<iterations;step++)
            {
                int shapeIndex=(step+Warmup)%4,active=numeric?shapes[shapeIndex].Values[0]*16:0;
                long begin=Stopwatch.GetTimestamp();
                if(numeric)
                {
                    foreach(var transfer in transfers)
                    {
                        if(transfer.Input)bindings.SetInputShape(transfer.Name,shapes[shapeIndex]);
                        bindings.UseDeviceBuffer(transfer.Name,transfer.Device,shapes[shapeIndex]);
                        if(!transfer.Input){Array.Fill(transfer.Bytes,(byte)0xA5);transfer.Host.CopyFrom(transfer.Bytes);}
                    }
                    bindings.BindAll();
                }
                long submissionBegin=Stopwatch.GetTimestamp();
                start.Record(stream);
                foreach(var transfer in transfers.Where(x=>x.Input)) transfer.Device.CopyFromAsync(transfer.Host,numeric?active:transfer.Bytes.Length,stream);
                h2d.Record(stream);context.EnqueueAsync(stream);gpu.Record(stream);
                foreach(var transfer in transfers.Where(x=>!x.Input)) transfer.Device.CopyToAsync(transfer.Host,numeric?active:transfer.Bytes.Length,stream);
                d2h.Record(stream);long submitted=Stopwatch.GetTimestamp();d2h.Synchronize();long completed=Stopwatch.GetTimestamp();
                foreach(var transfer in transfers.Where(x=>!x.Input))
                {
                    transfer.Host.CopyTo(transfer.Bytes);
                    if(numeric)
                    {
                        for(int i=0;i<active/4;i++)
                        {
                            float left=3*i-17,right=5-2*i,expected=transfer.Name=="sum"?left+right:left-right;
                            if(BitConverter.ToSingle(transfer.Bytes,i*4)!=expected)throw new InvalidOperationException("Named Add/Sub reference mismatch.");
                        }
                        for(int i=active;i<128;i++)if(transfer.Bytes[i]!=0xA5)throw new InvalidOperationException("Shape shrink overwrote inactive output tail.");
                    }
                    else if(step==-Warmup)expectedVisual.Add(transfer.Name,(byte[])transfer.Bytes.Clone());
                    else if(!transfer.Bytes.AsSpan().SequenceEqual(expectedVisual[transfer.Name]))throw new InvalidOperationException("Steady visual result changed.");
                }
                long end=Stopwatch.GetTimestamp();
                if(step>=0)
                {
                    double[] values={h2d.ElapsedTimeSince(start),gpu.ElapsedTimeSince(h2d),d2h.ElapsedTimeSince(gpu),
                        (end-begin)*1000.0/Stopwatch.Frequency,(submitted-submissionBegin)*1000.0/Stopwatch.Frequency,
                        (end-completed)*1000.0/Stopwatch.Frequency};
                    for(int index=0;index<stages.Length;index++){stages[index].Add(values[index]);samples[index][step]=values[index];}
                    if(step%Math.Max(1,iterations/10)==0 && resources.Count<11)resources.Add(new{iteration=step,transferAllocationCount=transfers.Count*2,ownedTransferBytes=ownedBytes,sample=Resource()});
                }
                if(step==-1){allocated=GC.GetAllocatedBytesForCurrentThread();wall=Stopwatch.GetTimestamp();}
            }
            wall=(Stopwatch.GetTimestamp()-wall)/Stopwatch.Frequency;allocated=GC.GetAllocatedBytesForCurrentThread()-allocated;
            context.Dispose();bindings.Dispose();
        }
        finally{foreach(var transfer in transfers)transfer.Dispose();disposed=true;}
        GC.Collect();GC.WaitForPendingFinalizers();GC.Collect();
        string[] names={"h2dGpuMilliseconds","executionGpuMilliseconds","d2hGpuMilliseconds","endToEndHostMilliseconds","submissionHostMilliseconds","hostReadbackAndValidationMilliseconds"};
        var timing=new List<object>();
        for(int stage=0;stage<stages.Length;stage++)
        {
            Array.Sort(samples[stage]);var quantiles=new List<object>();
            foreach(double probability in new[]{.5,.9,.95,.99})
            {
                var interval=stages[stage].Quantile(probability);double exact=samples[stage][(int)Math.Ceiling(probability*iterations)-1];
                if(exact<interval.LowerMilliseconds || exact>interval.UpperMilliseconds)throw new InvalidOperationException("Histogram quantile bucket missed exact offline sample.");
                quantiles.Add(new{probability,exactMilliseconds=exact,bucket=interval});
            }
            timing.Add(new{name=names[stage],count=stages[stage].Count,meanMilliseconds=stages[stage].MeanMilliseconds,maximumMilliseconds=stages[stage].MaximumMilliseconds,quantiles});
        }
        Console.WriteLine("Soak passed "+(numeric?"numeric-add-sub":"yolo26-"+visualTask));
        return new{workload=numeric?"numeric-add-sub":"yolo26-"+visualTask,status="passed",engineSha256=engineSha,shapeSequence=numeric?"L=1,2,8,1":"fixed raw-reference image",warmup=Warmup,iterations,
            timing,totalWallSeconds=wall,throughputPerSecond=iterations/wall,managedAllocatedBytes=allocated,failures=0,
            histogramBuckets=stages[0].BucketCount,perCallSamplesRetainedByCollector=false,offlineAuditSamplesPreallocated=true,
            transferBudgetBytes,ownedTransferBytes=ownedBytes,resources,before,after=Resource(),
            trackedTransferAllocationsAfterDispose=disposed?0:transfers.Count*2,trackedTransferBytesAfterDispose=disposed?0:ownedBytes,
            engineContextVendorInternalAllocationsSeparatelyUnobservable=true,modelDigestReusedWithoutPerCallReads=true,
            API="explicit bindings with reusable pinned/device buffers and CUDA Events; full Yolo26Session contract checked before soak"};
    }
    private static object Resource()
    {
        using var process=Process.GetCurrentProcess();process.Refresh();var device=CudaDevice.GetMemoryInfo();
        return new{processWorkingSetBytes=process.WorkingSet64,processPrivateBytes=process.PrivateMemorySize64,deviceFreeBytes=device.FreeBytes,deviceTotalBytes=device.TotalBytes,managedBytes=GC.GetTotalMemory(false)};
    }
    private static string Hash(byte[] bytes)=>Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
}
