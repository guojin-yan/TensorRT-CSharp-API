"""Retain direct frozen .pt references for existing raw input fixtures; no GPU is used."""
import argparse
import hashlib
import json
from pathlib import Path

from contract import TASKS
from export import configure_task_environment, file_hash, upstream_reference, write_json

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--fixtures', type=Path, required=True)
parser.add_argument('--baseline-evidence', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
args = parser.parse_args()
if not (args.source / 'owner.txt').is_file() or not args.fixtures.resolve().is_relative_to(args.source.resolve()):
    raise ValueError('Raw reference fixtures must belong to the existing task root')
configure_task_environment(args.source)
import numpy as np
import torch
from ultralytics import YOLO

torch.set_num_threads(2)
names = dict(zip(TASKS, ('yolo26n.pt','yolo26n-seg.pt','yolo26n-sem.pt','yolo26n-depth.pt',
                        'yolo26n-cls.pt','yolo26n-pose.pt','yolo26n-obb.pt')))
destination = args.fixtures / 'pytorch'
destination.mkdir(exist_ok=True)
records = []
for task in args.tasks:
    fixtures = sorted(args.fixtures.glob(task + '.*.json'))
    if not fixtures:
        raise ValueError('No raw input fixtures found for requested task: ' + task)
    baseline = json.loads((args.baseline_evidence / (task + '.json')).read_text(encoding='utf-8-sig'))
    contract = json.loads((args.baseline_evidence / (task + '.contract.json')).read_text(encoding='utf-8-sig'))
    model = args.source / 'models' / names[task]
    if file_hash(model) != baseline['modelSha256']:
        raise ValueError('Frozen .pt identity changed: ' + task)
    yolo = YOLO(str(model))
    for path in fixtures:
        print('Direct .pt reference', path.stem, flush=True)
        fixture = json.loads(path.read_text())
        image_info = fixture['images']
        if image_info['dtype'] != 'uint8':
            raise ValueError('Expected decoded UInt8 source pixels')
        image = np.fromfile(args.fixtures / image_info['file'], dtype=np.uint8).reshape(image_info['shape'])[0]
        expected = upstream_reference(yolo, image, task, contract['preprocess']['targetHeight'],
            contract['maxDetCapacity'], contract['topKCapacity'])
        output = {'images': image_info, 'referenceKind': 'ultralytics-8.4.120-pt', 'modelSha256': baseline['modelSha256']}
        for name, value in expected.items():
            if value.nbytes > 536870912:
                raise ValueError('Reference output exceeds the per-tensor 512 MiB limit')
            filename = path.stem + '.' + name + '.bin'
            value.tofile(destination / filename)
            output[name] = {'file': 'pytorch/' + filename, 'dtype': str(value.dtype), 'shape': list(value.shape)}
        write_json(destination / path.name, output)
        records.append({'task': task, 'fixture': path.name, 'inputShape': image_info['shape'],
            'inputSha256': hashlib.sha256(image).hexdigest(), 'modelSha256': baseline['modelSha256'],
            'referenceManifestSha256': file_hash(destination / path.name)})
        del expected, image
        write_json(args.output, {'schemaVersion': 1, 'status': 'running', 'records': records, 'gpuExecuted': False})
    del yolo
write_json(args.output, {'schemaVersion': 1, 'status': 'passed', 'records': records, 'gpuExecuted': False,
    'releaseGatesPromoted': False, 'purpose': 'Direct TensorRT-to-.pt accuracy comparisons; does not replace the independent ORT comparison'})
