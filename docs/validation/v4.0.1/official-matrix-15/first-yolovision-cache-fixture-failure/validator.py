import argparse, hashlib, json, os, pathlib, subprocess, sys, xml.etree.ElementTree as ET
from datetime import datetime, timezone
root=pathlib.Path(r'E:\GitSpace\TensorRT-CSharp-API-4.0\.codex-tmp\v401-controls-linux-15')
repo=root.parent.parent/'TensorRtSharp4.0'; official=root/'official'; evidence=repo/'docs/validation/v4.0.1/official-matrix-15'
sys.path.insert(0,str(repo/'eng/yolo26'))
import numpy as np
from PIL import Image
from compare import compare
parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
tasks=['detect','segment','semantic','depth','classify','pose','obb']
output=official/'yolovision-results';output.mkdir(exist_ok=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def write(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
def fixture(task,pt=False):
    directory=official/'matrix/cases.raw';manifest=read(directory/('pytorch/' if pt else '')/(task+'.01.opt.json'))
    return {name:np.fromfile(directory/info['file'],dtype=info['dtype']).reshape(info['shape']) for name,info in manifest.items() if isinstance(info,dict) and name!='images'}
inputs=[]
for task in tasks:
    info=read(official/'matrix/cases.raw'/(task+'.01.opt.json'))['images'];pixels=official/'matrix/cases.raw'/info['file']
    h,w=info['shape'][1:3];digest=sha(pixels);png=output/(digest+'.png')
    if not png.exists():Image.fromarray(np.fromfile(pixels,dtype=np.uint8).reshape(h,w,3),'RGB').save(png)
    assert np.array_equal(np.asarray(Image.open(png).convert('RGB')).reshape(-1),np.fromfile(pixels,dtype=np.uint8))
    inputs.append(dict(task=task,width=w,height=h,raw=str(pixels),decodedRgbSha256=digest,png=str(png),pngSha256=sha(png)))
write(evidence/'yolovision-inputs.json',dict(schemaVersion=1,status='prepared',inputs=inputs,imageFormat='Lossless RGB PNG; application .png dispatch must call OpenCvSampleRgbImageDecoder, not managed BMP/PPM fallback'))
if args.prepare_only:
    print('Prepared seven task inputs using two unique lossless PNG files; decoded pixels checked against raw RGB.');raise SystemExit(0)
assert read(evidence/'linux-matrix-execution.json')['status']=='completed-awaiting-report-audit'
assert read(evidence/'windows-matrix-execution.json')['status']=='passed'
app=official/'yolovision/bin/Release/net8.0/YoloVision.dll'
record=dict(schemaVersion=1,status='running',candidate='4.0.1-dev.20261210.15',startedAtUtc=datetime.now(timezone.utc).isoformat(),scope='Current YoloVision application sources, five exact local PackageReferences, raw RGB and actual OpenCV PNG decode, fixed ORT/direct PT thresholds and SVG output',runs=[],formalGatesPromoted=False)
def dense(descriptor,parent,dtype,shape):
    path=parent/descriptor['file'];assert sha(path)==descriptor['sha256'];assert descriptor['width']==shape[-1] and descriptor['height']==shape[-2]
    return np.fromfile(path,dtype=dtype).reshape(shape)
def payload(task,result,path,expected):
    actual={key:np.zeros_like(value) for key,value in expected.items()}
    if 'class_ids' in actual:actual['class_ids'].fill(-1)
    data=result['result']
    if task=='semantic':actual['class_map']=dense(data['classMap'],path.parent,np.int32,expected['class_map'].shape);return actual
    if task=='depth':
        assert data['unit']=='meter';actual['depth_map']=dense(data['depthMap'],path.parent,np.float32,expected['depth_map'].shape)
        if 'valid_mask' in actual:actual['valid_mask']=dense(data['validMask'],path.parent,np.uint8,expected['valid_mask'].shape)
        return actual
    entries=data[dict(detect='detections',segment='instances',classify='classes',pose='poses',obb='boxes')[task]]
    actual['topk_count' if task=='classify' else 'num_detections'][0]=len(entries)
    for index,item in enumerate(entries):
        detection=item['Detection'] if task in ['segment','pose'] else item
        actual['class_ids'][0,index]=detection['ClassId'];actual['scores'][0,index]=detection['Score']
        if task=='classify':continue
        if task=='obb':actual['obb_boxes'][0,index]=[item[k] for k in ['CenterX','CenterY','Width','Height','Angle']]
        else:actual['boxes'][0,index]=[detection['Box'][k] for k in ['X1','Y1','X2','Y2']]
        if task=='pose':actual['keypoints'][0,index]=[[p[k] for k in ['X','Y','Confidence']] for p in item['Keypoints']]
        if task=='segment':actual['masks'][0,index]=dense(item['mask'],path.parent,np.uint8,expected['masks'].shape[-2:])
    return actual
try:
    for precision in ['fp32','fp16']:
        for item in inputs:
            task=item['task'];previous=None;ort=fixture(task);pt=fixture(task,True);contract=read(evidence/'exports'/(task+'.contract.json'))
            for mode in ['raw','png']:
                prefix=f'{precision}-{task}-{mode}';path=output/(prefix+'.json');svg=output/(prefix+'.svg');log=output/(prefix+'.log')
                command=['dotnet',str(app),'--yolo26','--onnx',str(official/'matrix/onnx'/(task+'.e2e.onnx')),'--cache',str(official/('windows-engines-'+precision)),'--output',str(path),'--visualization',str(svg)]
                command+=['--input-data',item['raw'],'--width',str(item['width']),'--height',str(item['height'])] if mode=='raw' else ['--image',item['png']]
                if precision=='fp16':command+=['--fp16']
                with log.open('wb') as destination:completed=subprocess.run(command,stdout=destination,stderr=subprocess.STDOUT,timeout=240,check=False)
                assert completed.returncode==0,(prefix,log.read_text(encoding='utf-8-sig')[-3000:])
                result=read(path);assert result['task']==task and result['hostModelSemantics'] is False and result['additionalNms'] is False
                assert result['CacheHit'] is True and (result['Width'],result['Height'])==(item['width'],item['height'])
                actual=payload(task,result,path,ort);metrics=compare(task,actual,ort,contract['classCount'],precision);pt_metrics=compare(task,actual,pt,contract['classCount'],precision)
                assert metrics['passed'] and pt_metrics['passed'],(prefix,metrics,pt_metrics)
                if previous is not None:assert actual.keys()==previous.keys() and all(np.array_equal(actual[k],previous[k]) for k in actual)
                previous=actual;svg_root=ET.parse(svg).getroot();assert svg_root.tag=='{http://www.w3.org/2000/svg}svg'
                assert svg_root.attrib['width']==str(item['width']) and svg_root.attrib['height']==str(item['height'])
                assert 'SynchronousCompleted=True' in log.read_text(encoding='utf-8-sig')
                record['runs'].append(dict(task=task,precision=precision,inputMode=mode,passed=True,cacheHit=True,cacheKey=result['CacheKey'],onnxRuntime=metrics,directPytorch=pt_metrics,rawAndPngExact=mode=='png',resultJsonSha256=sha(path),svgSha256=sha(svg),logSha256=sha(log)))
                write(evidence/'yolovision-seven-runtime.json',record);print(prefix,'passed',flush=True)
    record.update(status='passed',finishedAtUtc=datetime.now(timezone.utc).isoformat(),actualGpuRuns=len(record['runs']),pngDecodeRuns=14,rawRgbRuns=14,rawPngExactComparisons=14,thresholdsUnchanged=True)
    write(evidence/'yolovision-seven-runtime.json',record)
except Exception as error:
    record.update(status='failed',failure=dict(type=type(error).__name__,message=str(error)));write(evidence/'yolovision-seven-runtime.json',record);raise
