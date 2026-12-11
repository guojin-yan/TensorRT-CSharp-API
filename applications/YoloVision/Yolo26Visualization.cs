#if JYPPX_YOLO26_TOOLS || JYPPX_PROJECT_QUALITY_SOURCE_HOST
using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Xml.Linq;
using JYPPX.SampleSupport;
using JYPPX.TensorRtSharp.Tools.Models.Yolo26;

namespace YoloVisionSample;

// Display only: every box, map, keypoint and probability comes from the Tools result.
internal static class Yolo26Visualization
{
    private static readonly XNamespace Svg = "http://www.w3.org/2000/svg";
    internal static void Write(string path, SampleRgbImage source, Yolo26Result result, Yolo26ModelContract contract)
    {
        byte[] rgb = (byte[])source.Pixels.Clone();
        void Blend(int pixel, int id)
        {
            int c = unchecked(id * 1103515245 + 12345);
            for (int channel = 0; channel < 3; channel++)
                rgb[pixel * 3 + channel] = (byte)((rgb[pixel * 3 + channel] + 64 + ((c >> (channel * 8)) & 127)) / 2);
        }
        if (result is Yolo26SemanticSegmentationResult semantic)
        {
            int[] map = semantic.ClassMap.ToArray();
            for (int i = 0; i < map.Length; i++) Blend(i, map[i]);
        }
        if (result is Yolo26DepthResult depth)
        {
            float[] map = depth.DepthMap.ToArray();
            float minimum = map.Min(), maximum = map.Max();
            for (int i = 0; i < map.Length; i++)
            {
                byte value = (byte)Math.Clamp(255 * (map[i] - minimum) / Math.Max(maximum - minimum, .0001f), 0, 255);
                rgb[i*3] = value; rgb[i*3+1] = (byte)(255-value); rgb[i*3+2] = 128;
            }
        }
        if (result is Yolo26InstanceSegmentationResult segment)
            for (int instance = 0; instance < segment.Instances.Count; instance++)
            {
                byte[] mask = segment.Instances[instance].Mask.ToArray();
                for (int i = 0; i < mask.Length; i++) if (mask[i] != 0) Blend(i, instance + 1);
            }
        var root = new XElement(Svg + "svg", new XAttribute("viewBox", $"0 0 {source.Width} {source.Height}"),
            new XAttribute("width", source.Width), new XAttribute("height", source.Height),
            new XElement(Svg + "image", new XAttribute("width", source.Width), new XAttribute("height", source.Height),
                new XAttribute("href", "data:image/bmp;base64," + Convert.ToBase64String(Bitmap(source.Width, source.Height, rgb)))));
        void Label(float x, float y, string text) => root.Add(new XElement(Svg + "text", new XAttribute("x", F(x)), new XAttribute("y", F(Math.Max(16,y))),
            new XAttribute("fill", "#ffcc00"), new XAttribute("font-size", "16"), text));
        string Name(int id) => contract.Data.GetProperty("labels")[id].GetString() ?? id.ToString(CultureInfo.InvariantCulture);
        void Box(Yolo26Detection detection)
        {
            var b = detection.Box;
            root.Add(new XElement(Svg + "rect", new XAttribute("x", F(b.X1)), new XAttribute("y", F(b.Y1)),
                new XAttribute("width", F(b.X2-b.X1)), new XAttribute("height", F(b.Y2-b.Y1)),
                new XAttribute("fill", "none"), new XAttribute("stroke", "#ffcc00"), new XAttribute("stroke-width", "2")));
            Label(b.X1, b.Y1-3, Name(detection.ClassId)+" "+F(detection.Score));
        }
        if(result is Yolo26DetectionResult detect) foreach(var detection in detect.Detections) Box(detection);
        if(result is Yolo26InstanceSegmentationResult instances) foreach(var instance in instances.Instances) Box(instance.Detection);
        if(result is Yolo26PoseResult poses) foreach(var pose in poses.Poses)
        {
            Box(pose.Detection);
            foreach(var point in pose.Keypoints) if(point.Confidence >= .5f)
                root.Add(new XElement(Svg+"circle",new XAttribute("cx",F(point.X)),new XAttribute("cy",F(point.Y)),new XAttribute("r",3),new XAttribute("fill","#ff3344")));
        }
        if(result is Yolo26ClassificationResult classification)
            for(int i=0;i<classification.Classes.Count;i++) Label(8,22+i*22,Name(classification.Classes[i].ClassId)+" "+F(classification.Classes[i].Score));
        if(result is Yolo26ObbResult obb) foreach(var box in obb.Boxes)
        {
            double c=Math.Cos(box.Angle),s=Math.Sin(box.Angle);
            string points=string.Join(" ",new[]{(-.5,-.5),(.5,-.5),(.5,.5),(-.5,.5)}.Select(p=>
                F(box.CenterX+p.Item1*box.Width*c-p.Item2*box.Height*s)+","+F(box.CenterY+p.Item1*box.Width*s+p.Item2*box.Height*c)));
            root.Add(new XElement(Svg+"polygon",new XAttribute("points",points),new XAttribute("fill","none"),new XAttribute("stroke","#ffcc00"),new XAttribute("stroke-width",2)));
            Label(box.CenterX,box.CenterY,Name(box.ClassId)+" "+F(box.Score));
        }
        string absolute=Path.GetFullPath(path);Directory.CreateDirectory(Path.GetDirectoryName(absolute)!);
        new XDocument(root).Save(absolute);
    }
    private static string F(double value)=>value.ToString("0.###",CultureInfo.InvariantCulture);
    private static byte[] Bitmap(int width,int height,byte[] rgb)
    {
        int stride=checked((width*3+3)/4*4);byte[] bytes=new byte[checked(54+stride*height)];
        using var stream=new MemoryStream(bytes);using var writer=new BinaryWriter(stream,Encoding.UTF8,true);
        writer.Write((byte)'B');writer.Write((byte)'M');writer.Write(bytes.Length);writer.Write(0);writer.Write(54);writer.Write(40);writer.Write(width);writer.Write(height);
        writer.Write((short)1);writer.Write((short)24);writer.Write(0);writer.Write(stride*height);writer.Write(0);writer.Write(0);writer.Write(0);writer.Write(0);
        for(int y=0;y<height;y++)for(int x=0;x<width;x++){int p=(y*width+x)*3,q=54+(height-y-1)*stride+x*3;bytes[q]=rgb[p+2];bytes[q+1]=rgb[p+1];bytes[q+2]=rgb[p];}
        return bytes;
    }
}
#endif
