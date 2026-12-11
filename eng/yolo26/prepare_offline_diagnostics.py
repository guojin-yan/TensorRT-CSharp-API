"""Create disposable negative deployments from the already restored Core consumer."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('--work-root', type=Path, required=True)
parser.add_argument('--expected-owner', required=True)
parser.add_argument('--consumer-output', type=Path, required=True)
args = parser.parse_args()
root = args.work_root.resolve()
if (root / 'owner.txt').read_text().strip() != args.expected_owner:
    raise ValueError('Task owner mismatch')
target = root / 'linux/deployment-probe-fixtures'
if target.exists() or target.is_symlink():
    raise ValueError('Diagnostic fixture root must be new')
target.mkdir()
(target / 'owner.txt').write_text(args.expected_owner)
records = []
for name in ('missing-bridge', 'abi-mismatch', 'missing-vendor'):
    directory = target / name
    shutil.copytree(args.consumer_output, directory)
    bridge = directory / 'runtimes/linux-x64/native/libjyppxtrtbridge.so'
    original_sha = hashlib.file_digest(bridge.open('rb'), 'sha256').hexdigest()
    if not bridge.resolve().is_relative_to(target) or bridge.is_symlink():
        raise ValueError('Diagnostic native fixture escaped its owned root')
    if name == 'missing-bridge':
        bridge.unlink()
    if name == 'abi-mismatch':
        source = target / 'incompatible-abi.cpp'
        source.write_text('extern "C" int jyppx_common_get_abi_version() { return 999; }\n')
        subprocess.run(['g++', '-shared', '-fPIC', '-o', str(bridge), str(source)], check=True)
    records.append({'case': name, 'originalBridgeSha256': original_sha,
        'fixtureBridgeSha256': hashlib.file_digest(bridge.open('rb'), 'sha256').hexdigest() if bridge.exists() else None,
        'isCopiedNegativeDeployment': True, 'isPackageConsumerProof': False})
(target / 'fixtures.json').write_text(json.dumps(records, indent=2) + '\n')
print(json.dumps({'root': str(target), 'records': records}, indent=2))
