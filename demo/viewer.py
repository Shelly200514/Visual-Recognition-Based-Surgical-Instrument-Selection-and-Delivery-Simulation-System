"""Generate a portable offline case viewer; no server, model training or robot control."""
from __future__ import annotations
import argparse
import base64
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from evaluation.run import read_index, read_frame, draw, COLORS
from evaluation.metrics import SCANS, visible_centroid

METHODS = ('A', 'B', 'C')
FAMILY = ('手术刀', '手术剪', '镊子')
MODES = {'single': '单器械', 'multi': '多器械', 'dense': '密集摆放', 'complex': '复杂场景'}
WEIGHTS = [ROOT / 'training/runs' / p for p in ('exp_yolo9/weights/best.pt', 'exp_yolo3/weights/best.pt',
                                              'exp_resnet18/best.pt', 'exp_deit_tiny/best.pt')]


def load_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def measured_config(run, raw, split_dir):
    """Fail closed: don't turn health checks, partial runs or another split into results."""
    res_path = run / 'results.json'
    if not res_path.is_file():
        raise ValueError('未找到正式 results.json；不接受 oracle、冒烟实验或未完成的评估。')
    result, state = load_json(res_path), load_json(run / 'status.json')
    c = result['config']
    valid = (state.get('state') == 'completed' and state.get('config') == c
             and c.get('kind') == 'MEASURED_MODEL' and c.get('split') == split_dir.name == 'test'
             and c.get('full_split') is True and c.get('images') == c.get('total_split_images') == 450)
    if not valid:
        raise ValueError('只接受已完成的 450 帧正式测试集比较，不能混用其他输出。')
    for k in ('A','BC','B','C'):
        if not re.fullmatch('[0-9a-f]{64}', c.get('checkpoints', {}).get(k, {}).get('sha256','')):
            raise ValueError('缺少可信的权重记录：'+k)
    if c['data_config_sha256'] != sha(raw/'dataset_config.json') or c['frame_index_sha256'] != sha(split_dir/'frames.jsonl'):
        raise ValueError('采集数据和评估记录的指纹不一致，停止拼接。')
    return result


def choose_rows(rows, frame_ids=None, preferred=()):
    by_id = {r['frame']:r for r in rows}
    if frame_ids:
        if len(set(frame_ids)) != len(frame_ids) or not set(frame_ids) <= set(by_id):
            raise ValueError('帧号不存在或重复；请使用六位编号，如 000001。')
        return [by_id[k] for k in frame_ids]
    pref = [by_id[k] for k in sorted(set(preferred)) if k in by_id]
    if pref:
        return pref[:6]  # saved contact sheets carry actual predicted masks
    selected = []
    for mode in MODES:
        first = next((r for r in rows if r['mode']==mode), None)
        if first is not None:
            selected.append(first)
    if not selected:
        raise ValueError('没有可展示的帧。')
    return selected


def image_uri(image):
    h,w = image.shape[:2]
    if w > 800:
        image = cv2.resize(image, (800, round(h*800/w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY,88])
    if not ok:
        raise ValueError('无法压缩预览影像')
    return 'data:image/jpeg;base64,' + base64.b64encode(buf).decode('ascii')


def gt_view(image, truth):
    out = image.copy()
    for obj in truth:
        color = COLORS[obj.label]; mask=obj.mask
        out[mask] = .42 * out[mask] + .58 * np.array(color)
        contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,color,1)
        x,y,_,_=cv2.boundingRect(mask.astype(np.uint8))
        at=(x,max(18,y-4))
        for ink,thick in [((20,25,25),3),((250,250,250),1)]:
            cv2.putText(out,SCANS[obj.label],at,cv2.FONT_HERSHEY_SIMPLEX,.52,ink,thick,cv2.LINE_AA)
    return out


def item(label,pixels,xyz=None,score=None,det=None):
    if not isinstance(label,(int,np.integer)) or not 0<=label<len(SCANS):
        raise ValueError('未知器械分类编号')
    if xyz is not None:
        xyz=[float(v) for v in xyz]
        if len(xyz)!=3 or not all(math.isfinite(v) for v in xyz):
            raise ValueError('世界坐标必须是三个有限数或 null')
    if int(pixels)<1 or any(v is not None and not 0<=float(v)<=1 for v in (score,det)):
        raise ValueError('无效像素数或置信度')
    return {'label':f'{FAMILY[label//3]} · {SCANS[label]}','pixels':int(pixels),'xyz':xyz,
            'score':None if score is None else float(score), 'det_score':None if det is None else float(det)}


def lookup_records(run, ids):
    records,times = {},{}
    with (run/'prediction_records.jsonl').open(encoding='utf-8-sig') as f:
        for line in f:
            r=json.loads(line); key=(r['frame'],r['pipeline'])
            if key[0] in ids and key[1] in METHODS:
                if key in records: raise ValueError('重复预测记录')
                records[key]=r
    if set(records)!={(i,k) for i in ids for k in METHODS}:
        raise ValueError('预测记录不完整，不能把缺失误报成零检测')
    with (run/'latency.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['frame'] in ids and r['kind'] in ('cold_first_call','warm_measured'):
                times[r['frame'],r['pipeline']]=(float(r['pipeline_ms']),{'cold_first_call':'冷启动首帧','warm_measured':'预热后实测'}[r['kind']])
    return records,times


def tile_uris(path, shape):
    """Evaluator's saved order is GT/A above B/C. Don't reconstruct masks from boxes."""
    if not path.is_file(): return {}
    m=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
    h,w=shape
    if m is None or m.shape[:2]!=(2*h,2*w): raise ValueError('预存四宫格尺寸与原帧不符')
    return dict(zip(METHODS,(image_uri(m[:h,w:]),image_uri(m[h:,:w]),image_uri(m[h:,w:]))))


def e2e_metrics(op):
    """Read new results, or derive primary TP/GT from the old report's counts.

    The historical e2e_accuracy measured the *union* denominator, never TP/GT.
    If old counts are missing or have no GT, the primary value stays unavailable.
    """
    if 'e2e_success_rate' in op:
        success = op['e2e_success_rate']
    else:
        correct, gt = op.get('correct'), op.get('gt')
        success = (correct / gt if type(correct) is int and type(gt) is int
                   and 0 <= correct <= gt and gt > 0 else None)
    union = op.get('e2e_union_accuracy', op.get('e2e_accuracy'))
    return {'e2e_success_rate': success, 'e2e_union_accuracy': union}


def aggregate(result):
    return {k:{**e2e_metrics(v['operating']), 'ap':v['AP']['mask_AP50_95'],
               'xyz':v['operating']['localization_geometry']['mae_mm'],
               'ms':(result['latency']['summary'][k]['warm']['pipeline_ms'] or {}).get('median')}
            for k,v in ((k,result['models'][k]) for k in METHODS)}


def build(raw, frames=None, run=None, live=False, weights=None):
    split='test' if run else 'val'
    folder,rows=read_index(raw, split)
    result=measured_config(run,raw,folder) if run else None
    selected=choose_rows(rows,frames,(p.stem for p in (run/'previews').glob('*.jpg')) if run else ())
    records,times=lookup_records(run,{r['frame'] for r in selected}) if run else ({},{})
    pipes=None
    if live:
        paths=weights if weights is not None else WEIGHTS
        missing=[str(p) for p in paths if not p.is_file()]
        if missing: raise ValueError('缺少本地训练权重，不会生成预测：'+'；'.join(missing))
        from evaluation.predictors import Pipelines
        pipes=Pipelines(*paths,device='cpu',imgsz=960,nms_iou=.7,max_det=30)
    status=('正式测试集回放：使用已完成评估保存的预测，示例并不代表全体样本。'
            if run else 'CPU 实例演示：使用本地模型对验证帧推理。本页未计算整个测试集结果。'
            if live else '数据预览：本页未加载模型。下方是真实采集的仿真影像与真值，不是训练成绩。')
    source=f'{raw.name} / {split}' + (f' / {run.name}' if run else '')
    if run: status+=f" 评估设备：{result['config']['device']}；操作点：检测置信度 ≥ {result['config']['fixed_detector_conf']}。"
    data={'source':source,'status':status,'summary':aggregate(result) if run else None,'frames':[]}
    for row in selected:
        image,depth,gt=read_frame(folder,row)
        fid=row['frame']
        data_gt=[item(g.label,int(g.mask.sum()),visible_centroid(g.mask,depth,row['camera'])) for g in gt]
        blocks={'GT':{'image':image_uri(gt_view(image,gt)),'items':data_gt}}
        if run:
            pictures=tile_uris(run/'previews'/f'{fid}.jpg',image.shape[:2])
            conf=result['config']['fixed_detector_conf']
            for k in METHODS:
                record=records[fid,k]
                counts=sorted((g.label,int(g.mask.sum())) for g in gt)
                if sorted((g['label'],g['pixels']) for g in record['truth'])!=counts or row['mode']!=record['mode']:
                    raise ValueError('真值与帧记录不吻合：'+fid)
                preds=[p for p in record['pred'] if p['det_score']>=conf]
                ms,kind=times.get((fid,k),(None,None))
                blocks[k]={'items':[item(p['label'],p['pixels'],p['world_m'],p['score'],p['det_score']) for p in preds],
                           'image':pictures.get(k),'pipeline_ms':ms,'timing_kind':kind}
        elif pipes is not None:
            preds,points,timing=pipes.process(image,depth,row['camera'],det_conf=.25)
            for k in METHODS:
                if len(preds[k])!=len(points[k]): raise ValueError('模型实例数和世界坐标数量不一致')
                blocks[k]={'items':[item(p.label,int(p.mask.sum()),xyz,p.score,p.det_score) for p,xyz in zip(preds[k],points[k])],
                           'image':image_uri(draw(image,preds[k],k+' prediction',.25)),
                           'pipeline_ms':float(timing[k]['pipeline_ms']), 'timing_kind':'本机 CPU，含初次调用'}
        data['frames'].append({'id':fid,'mode':MODES.get(row['mode'],row['mode']),'rgb':image_uri(image),'blocks':blocks})
    return data


def render(payload):
    data=json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return (HERE/'viewer.html.in').read_text(encoding='utf-8').replace('__PAYLOAD__',data.replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=ROOT/'Capture/Image/dataset_20261223')
    p.add_argument('--frames',nargs='+',help='Six-digit frame IDs in the selected split.')
    g=p.add_mutually_exclusive_group()
    g.add_argument('--run',type=Path,help='Completed formal test run directory (evaluation/runs/...).')
    g.add_argument('--live',action='store_true',help='Explicit CPU inference on validation frames.')
    p.add_argument('--weights',nargs=4,type=Path,metavar=('A','COARSE','B','C'),help='Trusted local checkpoints for --live only.')
    p.add_argument('--out',type=Path,help='Output HTML; default demo/output/<mode>.html')
    args=p.parse_args()
    if args.weights and not args.live: p.error('--weights 仅用于 --live')
    try:
        data=build(args.raw,args.frames,args.run,args.live,args.weights)
        dest=args.out or HERE/'output'/('evaluation.html' if args.run else 'live.html' if args.live else 'preview.html')
        document=render(data)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(document,encoding='utf-8')
    except (OSError,ValueError,KeyError,ImportError) as e:
        p.exit(2,f'无法生成演示：{e}\n')
    print(f"{len(data['frames'])} frames | {dest.resolve()}")


if __name__=='__main__':
    main()
