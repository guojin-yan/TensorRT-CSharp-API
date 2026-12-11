"""Retain small integrity/build records before deleting real managed smoke caches."""
import argparse
import hashlib
import json
from pathlib import Path


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--runtime-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args()
    runtime = json.loads(args.runtime_report.read_text(encoding="utf-8-sig"))
    tasks = []
    for task in runtime["tasks"]:
        entry = args.cache_root / task["task"] / task["CacheKey"]
        if entry.is_symlink() or not entry.is_dir():
            raise ValueError("Unexpected managed smoke cache entry")
        manifest = entry / "engine-manifest.json"
        complete = (entry / "complete.sha256").read_text()
        if complete != sha256(manifest):
            raise ValueError("Completion/manifest hash mismatch")
        assets = json.loads(manifest.read_text())
        for name, expected in assets["files"].items():
            path = entry / name
            if path.parent != entry or path.is_symlink() or sha256(path) != expected:
                raise ValueError("Cache asset integrity mismatch: " + name)
        layers = json.loads((entry / "layer-info.json").read_text()).get("Layers", [])
        layer_types = {}
        for layer in layers:
            layer = layer.get("Information", layer)
            kind = layer.get("LayerType", "unknown")
            layer_types[kind] = layer_types.get(kind, 0) + 1
        tasks.append({"task": task["task"], "cacheKey": task["CacheKey"], "manifest": assets,
                      "identity": json.loads((entry / "identity.json").read_text()),
                      "build": json.loads((entry / "build-report.json").read_text()),
                      "timing": json.loads((entry / "timing-cache.manifest.json").read_text()),
                      "layerInfoSha256": sha256(entry / "layer-info.json"),
                      "layerCount": len(layers), "layerTypes": layer_types})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"schemaVersion": 1, "scope": args.scope,
        "runtimeReportSha256": sha256(args.runtime_report), "status": runtime["status"],
        "tasks": tasks, "releaseGatesPromoted": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
