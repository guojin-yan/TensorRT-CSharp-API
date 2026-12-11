"""Acquire only hash-pinned official assets into the caller's owned workspace."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import zipfile


def acquire(url, path, expected):
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "TensorRtSharp-4.0.1-preflight"})
            with urllib.request.urlopen(request, timeout=45) as response, path.open("wb") as output:
                while block := response.read(1048576):
                    output.write(block)
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Asset SHA256 mismatch: {path.name}")
            return
        except Exception:
            if attempt == 2:
                raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporary", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if not (args.temporary / "owner.txt").is_file():
        parser.error("Temporary directory ownership marker missing")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if manifest["upstream"]["commit"] != "b103ba8d0944bfd8de69bfded9778ac5daadd956":
        raise ValueError("Unexpected upstream snapshot")
    wheel = next(x for x in manifest["packageArtifacts"] if x["filename"].endswith(".whl"))
    wheel_path = args.temporary / wheel["filename"]
    acquire(wheel["url"], wheel_path, wheel["sha256"])
    with zipfile.ZipFile(wheel_path) as archive:
        archive.extractall(args.temporary / "upstream")
    for asset in manifest["models"]:
        acquire(asset["downloadUrl"], args.temporary / "models" / asset["model"], asset["sha256"])
        print("Verified", asset["task"], flush=True)
    acquire("https://raw.githubusercontent.com/ultralytics/assets/428939c3e501f70ab2a0ded889663efcf5bfbe6c/im/boats.jpg",
            args.temporary / "boats.jpg", "8c5ada657cf8110a9f8aaac954c1dd96cde0187315b581276c32b0d1863e756f")


if __name__ == "__main__":
    main()
