"""Check two fresh exports against each other and retained ORT fixtures, using only CPU."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
from types import SimpleNamespace

from contract import TASKS, UPSTREAM_VERSION, canonical_json, digest
from export import export_task, file_hash, graph_io, write_json


def remove_owned(directory, root, owner):
    directory = directory.absolute()
    root = root.resolve()
    if not directory.resolve().is_relative_to(root) or directory.is_symlink():
        raise ValueError('Repeat-export cleanup escaped its owned root')
    if (directory / 'owner.txt').read_text().strip() != owner:
        raise ValueError('Repeat-export cleanup owner mismatch')
    entries = list(directory.rglob('*'))
    if any(entry.is_symlink() or (hasattr(entry, 'is_junction') and entry.is_junction()) for entry in entries):
        raise ValueError('Repeat-export cleanup contains a link')
    size = sum(entry.stat().st_size for entry in entries if entry.is_file())
    count = sum(entry.is_file() for entry in entries)
    shutil.rmtree(directory)
    return {'absolutePath': str(directory), 'ownerVerified': True,
            'removedFiles': count, 'removedBytes': size, 'removed': not directory.exists()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--expected-owner', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    if (source / 'owner.txt').read_text().strip() != args.expected_owner:
        raise ValueError('Source ownership mismatch')
    work = source / 'repeat-exports'
    if work.exists() or args.output.resolve().is_relative_to(work):
        raise ValueError('Repeat-export workspace must be new and separate from evidence')
    work.mkdir()
    (work / 'owner.txt').write_text(args.expected_owner)
    os.environ['YOLO_CONFIG_DIR'] = str(work / 'ultralytics-config')
    (work / 'ultralytics-config' / 'Ultralytics').mkdir(parents=True)
    os.environ['MPLCONFIGDIR'] = str(work / 'matplotlib')
    os.environ['YOLO_AUTOINSTALL'] = 'false'
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import ultralytics
    from compare import compare
    if ultralytics.__version__ != UPSTREAM_VERSION:
        raise ValueError('Unpinned Ultralytics')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    environment = {'python': platform.python_version(), 'platform': platform.platform(),
                   'packages': dict(sorted((dist.metadata['Name'].lower(), dist.version)
                                          for dist in importlib.metadata.distributions())), 'seed': 0,
                   'requirementsLockSha256': file_hash(Path(__file__).with_name('requirements-win-x64-py312.lock'))}
    assets = json.loads(args.manifest.read_text(encoding='utf-8-sig'))['models']
    evidence = args.output.parent / 'repeat-export-runs'
    evidence.mkdir(exist_ok=False)
    (evidence / 'environment.json').write_bytes(canonical_json(environment))
    records, cleanup = [], []
    report = {'schemaVersion': 1, 'status': 'running', 'scope': 'WP0 two consecutive fresh n exports on CPU',
              'runnerSha256': file_hash(Path(__file__)),
              'exporterSha256': file_hash(Path(__file__).with_name('export.py')),
              'graphComposerSha256': file_hash(Path(__file__).with_name('onnx_graph.py')),
              'comparatorSha256': file_hash(Path(__file__).with_name('compare.py')),
              'environmentSha256': digest(environment), 'tasks': records, 'cleanup': cleanup,
              'gpuExecuted': False, 'releaseGatesPromoted': False}
    try:
        for task in TASKS:
            print('Repeated export starting', task, flush=True)
            task_root = work / task
            task_root.mkdir()
            (task_root / 'owner.txt').write_text(args.expected_owner)
            (task_root / 'models').mkdir()
            asset = next(asset for asset in assets if asset['task'] == task)
            original_model = source / 'models' / asset['model']
            if file_hash(original_model) != asset['sha256']:
                raise ValueError('Frozen .pt bytes changed: ' + task)
            shutil.copyfile(original_model, task_root / 'models' / asset['model'])
            exports = []
            for index in (1, 2):
                run_evidence = evidence / task / str(index)
                run_evidence.mkdir(parents=True)
                options = SimpleNamespace(temporary=task_root, evidence=run_evidence, scale='n', skip_reference=True)
                exported = export_task(task, asset, options, digest(environment))
                generated = task_root / 'onnx' / (task + '.e2e.onnx')
                retained = task_root / ('repeat-' + str(index) + '.onnx')
                generated.replace(retained)
                graph = onnx.load(str(retained), load_external_data=False)
                operators = sorted(Counter((node.domain or 'ai.onnx') + '::' + node.op_type
                                           for node in graph.graph.node).items())
                exports.append({'file': retained, 'sha256': file_hash(retained), 'inputs': graph_io(graph.graph.input),
                                'outputs': graph_io(graph.graph.output), 'operators': operators,
                                'contractSha256': exported['contractSha256'], 'checker': exported['onnxChecker']})
                del graph
                gc.collect()
            first, second = exports
            if any(first[key] != second[key] for key in ('inputs', 'outputs', 'operators', 'contractSha256')):
                raise ValueError('Repeated export graph/contract identity differs: ' + task)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            options.inter_op_num_threads = 1
            sessions = [ort.InferenceSession(str(item['file']), sess_options=options,
                                           providers=['CPUExecutionProvider']) for item in exports]
            names = [output.name for output in sessions[0].get_outputs()]
            contract = json.loads((evidence / task / '1' / (task + '.contract.json')).read_text())
            cases = []
            for fixture in sorted((source / 'cases').glob(task + '.*.npz')):
                with np.load(fixture) as values:
                    reference = {name: values[name] for name in names}
                    outputs = [dict(zip(names, session.run(None, {'images': values['images']}))) for session in sessions]
                    exact = all(np.array_equal(outputs[0][name], outputs[1][name]) for name in names)
                    metrics = [compare(task, output, reference, contract['classCount']) for output in outputs]
                    if not exact or not all(item['passed'] for item in metrics):
                        raise ValueError('Repeated export numerical result differs: ' + fixture.name)
                    cases.append({'fixture': fixture.name, 'fixtureSha256': file_hash(fixture),
                                  'inputShape': list(values['images'].shape), 'repeatedOutputsExactlyEqual': exact,
                                  'firstVsRetainedOrt': metrics[0], 'secondVsRetainedOrt': metrics[1]})
                    del outputs, reference
            if not cases:
                raise ValueError('No retained reference cases: ' + task)
            del sessions
            gc.collect()
            records.append({'task': task, 'status': 'passed', 'modelSha256': asset['sha256'],
                            'firstOnnxSha256': first['sha256'], 'secondOnnxSha256': second['sha256'],
                            'onnxBytesEqual': first['sha256'] == second['sha256'],
                            'graphInputsOutputsEqual': True, 'contractEqual': True, 'operatorCountsEqual': True,
                            'cases': cases})
            cleanup.append(remove_owned(task_root, work, args.expected_owner))
            write_json(args.output, report)
            print('Repeated export passed and cleaned', task, flush=True)
        cleanup.append(remove_owned(work, source, args.expected_owner))
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed', failure={'type': type(error).__name__, 'message': str(error)},
                      retainedWorkspaceForDiagnosis=str(work))
        raise
    finally:
        report['recordedAtUtc'] = datetime.now(timezone.utc).isoformat()
        write_json(args.output, report)


if __name__ == '__main__':
    main()
