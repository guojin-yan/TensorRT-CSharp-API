"""Prepare a repository-external Linux package consumer and a Bridge-only local package."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
from xml.sax.saxutils import escape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--feed", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--repository", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--linux-distro-version", choices=("22.04", "24.04"), required=True,
                        help="Actual Ubuntu version used to build this local Bridge")
    parser.add_argument("--core-only", action="store_true")
    args = parser.parse_args()
    if args.root.exists() or not (args.feed / f"JYPPX.TensorRT.CSharp.API.{args.version}.nupkg").is_file():
        parser.error("A new consumer directory and exact managed candidate feed are required")
    bridge_id = f"JYPPX.TensorRT.CSharp.API.Runtime.linux-x64.ubuntu{args.linux_distro_version}.trt10.11.cuda12.9.cudnn9.22.Bridge"
    args.root.mkdir(parents=True)
    (args.root / "owner.txt").write_text("TensorRtSharp401-linux-package-consumer")
    bridge_package = args.feed / f"{bridge_id}.{args.version}.nupkg"
    nuspec = f'''<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://schemas.microsoft.com/packaging/2013/05/nuspec.xsd"><metadata>
<id>{bridge_id}</id><version>{args.version}</version><authors>JYPPX</authors>
<license type="expression">Apache-2.0</license><description>Project-owned local development Linux Bridge; vendor runtime externally installed.</description>
<dependencies><group targetFramework="net8.0" /></dependencies></metadata></package>'''
    if not bridge_package.exists():
        with zipfile.ZipFile(bridge_package, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(bridge_id + ".nuspec", nuspec)
            archive.writestr("[Content_Types].xml", '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="nuspec" ContentType="application/octet"/><Default Extension="so" ContentType="application/octet"/></Types>')
            archive.writestr("_rels/.rels", f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Type="http://schemas.microsoft.com/packaging/2010/07/manifest" Target="/{bridge_id}.nuspec" Id="manifest"/></Relationships>')
            archive.write(args.bridge, "runtimes/linux-x64/native/libjyppxtrtbridge.so")
    references = ("JYPPX.TensorRT.CSharp.API", bridge_id) if args.core_only else ("JYPPX.TensorRT.CSharp.API", "JYPPX.TensorRT.CSharp.API.Tools", bridge_id)
    project = '''<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType><TargetFramework>net8.0</TargetFramework>
<ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable><UseSharedCompilation>false</UseSharedCompilation><UseAppHost>false</UseAppHost></PropertyGroup><ItemGroup>'''
    project += "".join(f'<PackageReference Include="{name}" Version="[{args.version}]" />' for name in references)
    project += "</ItemGroup></Project>"
    (args.root / "Yolo26.LinuxPackageConsumer.csproj").write_text(project)
    source = "smoke/TensorIoSmokeRunner" if args.core_only else "smoke/Yolo26BuildSmokeRunner"
    for path in (args.repository / source).glob("*.cs"):
        shutil.copyfile(path, args.root / path.name)
    (args.root / "NuGet.Config").write_text(f'<configuration><packageSources><clear/><add key="local" value="{escape(str(args.feed))}"/></packageSources></configuration>')
    print(json.dumps({"consumer": str(args.root), "bridgePackage": str(bridge_package), "packageIds": references,
                      "linuxDistroVersion": args.linux_distro_version,
                      "vendorRuntimeBundled": False, "gpuRuntimeValidated": False}))


if __name__ == "__main__":
    main()
