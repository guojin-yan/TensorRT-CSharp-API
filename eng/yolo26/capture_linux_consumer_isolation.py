"""Retain small isolation and file fingerprints from both offline package consumers."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import xml.etree.ElementTree as ET

parser = argparse.ArgumentParser()
parser.add_argument('--version', required=True)
parser.add_argument('--tools-root', type=Path, required=True)
parser.add_argument('--core-root', type=Path, required=True)
parser.add_argument('--feed', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
records = []
for kind, root in (('core', args.core_root), ('tools', args.tools_root)):
    if (root / 'owner.txt').read_text() != 'TensorRtSharp401-linux-package-consumer':
        raise ValueError('Linux consumer ownership mismatch')
    project = ET.parse(root / 'Yolo26.LinuxPackageConsumer.csproj')
    if project.findall('.//ProjectReference'):
        raise ValueError('Offline consumer unexpectedly references source projects')
    assets = json.loads((root / 'obj/project.assets.json').read_text())
    libraries = assets['libraries']
    sources = list(assets['project']['restore']['sources'])
    expected_count = 2 if kind == 'core' else 3
    if len(libraries) != expected_count or sources != [str(args.feed)]:
        raise ValueError('Offline package/source count mismatch')
    for name, library in libraries.items():
        if library['type'] != 'package' or name.split('/')[-1] != args.version:
            raise ValueError('Offline package version/type mismatch')
    output = root / 'bin/Release/net8.0'
    records.append({'consumer': kind, 'root': str(root), 'packageCache': list(assets['packageFolders']),
        'projectReferences': False, 'sources': sources, 'libraries': {name: value['sha512'] for name, value in libraries.items()},
        'managedDllSha256': {path.name: hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() for path in output.glob('*.dll')},
        'rawSourceConsumer': False})
result = {'schemaVersion': 1, 'status': 'passed', 'version': args.version, 'records': records,
    'networkInterfaces': [name for _, name in socket.if_nameindex()], 'runtimeValidated': False,
    'packages': [{'name': path.name, 'bytes': path.stat().st_size, 'sha256': hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()} for path in sorted(args.feed.glob('*.nupkg'))],
    'releaseGatesPromoted': False}
args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': result['status'], 'networkInterfaces': result['networkInterfaces']}))
