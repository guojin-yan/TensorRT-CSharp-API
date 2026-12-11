"""Check the actual local Core/Tools package XML and stage audited net8 API inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument('--candidate', type=Path, required=True)
parser.add_argument('--repository', type=Path, required=True)
parser.add_argument('--evidence', type=Path, required=True)
args = parser.parse_args()
manifest = json.loads((args.evidence / 'candidate-build.json').read_text(encoding='utf-8-sig'))
if (args.candidate / 'owner.txt').read_text().strip() != manifest['owner']:
    raise ValueError('Candidate ownership mismatch')
for item in manifest['sourceFiles']:
    path = args.repository / item['path']
    if hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
        raise ValueError('Product source changed since candidate snapshot: ' + item['path'])
frameworks = ('net46','net461','net462','net47','net471','net472','net48','net481','netcoreapp3.1',
              'net5.0','net6.0','net7.0','net8.0','net9.0','net10.0')
records = []
stage = args.candidate / 'docs-assemblies'
if stage.exists():
    raise ValueError('Audited documentation staging directory must be new')
for package, names, tfms in (
    ('JYPPX.TensorRT.CSharp.API', ('JYPPX.Shared','JYPPX.CudaSharp','JYPPX.TensorRtSharp'), frameworks),
    ('JYPPX.TensorRT.CSharp.API.Tools', ('JYPPX.TensorRtSharp.Tools',), ('net8.0',))):
    with zipfile.ZipFile(args.candidate / 'feed' / f"{package}.{manifest['version']}.nupkg") as archive:
        for tfm in tfms:
            for name in names:
                prefix = f'lib/{tfm}/{name}'
                dll, xml = archive.read(prefix + '.dll'), archive.read(prefix + '.xml')
                document = ET.fromstring(xml)
                members = document.findall('./members/member')
                if not members:
                    raise ValueError('Empty package XML: ' + prefix)
                for member in members:
                    summary = ''.join(member.findtext('summary', default='')).strip()
                    if not summary and member.find('inheritdoc') is None:
                        raise ValueError('Empty summary: ' + member.attrib['name'])
                    if package == 'JYPPX.TensorRT.CSharp.API':
                        for element in member:
                            if element.tag not in ('summary','remarks','returns','param','typeparam'):
                                continue
                            text = ''.join(element.itertext()).strip()
                            if text and (not re.search('[A-Za-z]', text) or not re.search('[\u4e00-\u9fff]', text)):
                                raise ValueError('Core bilingual documentation missing: ' + member.attrib['name'])
                records.append({'assembly': name, 'framework': tfm, 'members': len(members),
                    'dllSha256': hashlib.sha256(dll).hexdigest(), 'xmlSha256': hashlib.sha256(xml).hexdigest()})
                if tfm == 'net8.0':
                    configuration = 'release' if package.endswith('.Tools') else 'release_net8.0'
                    destination = stage / 'bin' / name / configuration
                    destination.mkdir(parents=True)
                    (destination / (name + '.dll')).write_bytes(dll)
                    (destination / (name + '.xml')).write_bytes(xml)
result = {'schemaVersion': 1, 'status': 'passed', 'candidate': manifest['version'],
    'sourceSnapshotMatchesProductFiles': True, 'coreFrameworks': list(frameworks), 'assets': records,
    'coreXmlBilingual': True, 'toolsXmlNonemptySummaries': True, 'documentationStagedFromActualPackages': True,
    'releaseGatesPromoted': False}
(args.evidence / 'package-assets-and-xml.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'status': result['status'], 'auditedAssets': len(records), 'stage': str(stage)}))
