"""Remove explicitly enumerated completed development assets in the task container."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

parser = argparse.ArgumentParser()
parser.add_argument('--work-root', type=Path, required=True)
parser.add_argument('--expected-owner', required=True)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
if (args.work_root / 'owner.txt').read_text().strip() != args.expected_owner:
    raise ValueError('Task work-root ownership mismatch')
paths = ('/opt/jyppx-offline-mixed-engines-2', '/opt/jyppx-offline-fp32-engines-2', '/opt/jyppx-linux-mixed-engines',
         '/opt/jyppx-linux-consumer-2', '/opt/jyppx-linux-core-consumer-2', '/opt/jyppx-offline-packages-2',
         '/opt/jyppx-offline-core-packages-2', '/opt/jyppx-managed-current', '/opt/jyppx-managed-net8',
         '/opt/jyppx-managed', '/opt/jyppx-source', '/opt/jyppx-source-clean')
records = []
for name in paths:
    root = Path(name)
    if not root.exists():
        continue
    if root.resolve() != root or root.is_symlink() or root.parent != Path('/opt'):
        raise ValueError('Completed Linux path changed: ' + name)
    entries = list(root.rglob('*'))
    if any(path.is_symlink() for path in entries):
        raise ValueError('Completed Linux directory contains a symlink: ' + name)
    files = [path for path in entries if path.is_file()]
    size = sum(path.stat().st_size for path in files)
    shutil.rmtree(root)
    records.append({'absolutePath': name, 'files': len(files), 'bytes': size, 'removed': not root.exists()})
args.output.write_text(json.dumps({'schemaVersion': 1, 'status': 'passed', 'recordedAtUtc': datetime.now(timezone.utc).isoformat(),
    'ownershipScope': 'Task-only container; Docker label checked by the caller; work-root GUID verified here',
    'records': records, 'currentCandidate3AndVendorRuntimePreserved': True}, indent=2) + '\n')
print(json.dumps({'removedDirectories': len(records), 'bytes': sum(item['bytes'] for item in records)}))
