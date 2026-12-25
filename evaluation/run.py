"""Run the frozen ScrubRelay A/B/C comparison. Usage: python -m evaluation.run --help."""
from pathlib import Path
import argparse, csv, hashlib, json, time
import cv2
import numpy as np
from .metrics import (SCANS,LABELS,Instance,frame_record,visible_centroid,operating,
                      summarize,mask_ap,strata,paired_bootstrap,paired_size_recall,paired_latency_intervals)
from .predictors import Pipelines
from .provenance import MANIFEST, settings_from, verify

ROOT=Path(__file__).resolve().parent.parent
NAMES=('A','B','C')
COLORS=[(20,160,245),(50,75,220),(210,170,70),(220,120,60),(50,220,120),(130,100,240),(200,95,120),(100,210,210),(180,160,60)]

def sha(path):
    with Path(path).open('rb') as stream:
        h=hashlib.sha256()
        for b in iter(lambda:stream.read(2**20),b''): h.update(b)
    return h.hexdigest()

def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')

def read_png(path, flag):
    a=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),flag)
    if a is None: raise ValueError(f'Cannot decode {path}')
    return a

def read_index(raw,split):
    config=json.loads((raw/'dataset_config.json').read_text(encoding='utf-8-sig'))
    cls=config['classes']
    if [(c['fine_id'],c['scan'],c['mask_value']) for c in cls]!=[(i,s,i+1) for i,s in enumerate(SCANS)]:
        raise ValueError('Raw label mapping differs from training mapping')
    folder=raw/split
    rows=[json.loads(line) for line in (folder/'frames.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if len({r['frame'] for r in rows})!=len(rows): raise ValueError('Duplicate metadata IDs')
    expected=sum(config['split_plan'][split])  # preserves recorded stratified split counts
    if len(rows)!=expected: raise ValueError(f'Incomplete {split} split: actual {len(rows)}, expected {expected}')
    return folder,rows

def read_frame(folder,row):
    k=row['frame']; image=read_png(folder/'rgb'/f'{k}.png',cv2.IMREAD_COLOR)
    labels=read_png(folder/'mask'/f'{k}.png',cv2.IMREAD_UNCHANGED)
    depth=np.load(folder/'depth'/f'{k}.npy',allow_pickle=False)
    if labels.ndim!=2 or labels.dtype!=np.uint8 or depth.dtype!=np.float32 or image.shape[:2]!=labels.shape or depth.shape!=labels.shape:
        raise ValueError(f'Invalid RGB/mask/depth shape/type {k}')
    ids=[int(v) for v in np.unique(labels) if v]
    truth=[]
    if any(not 1<=v<=9 for v in ids): raise ValueError(f'Invalid mask IDs {k}')
    for v in ids:
        mask=labels==v
        if int(mask.sum())!=int(row['visible_pixels'][SCANS[v-1]]):
            raise ValueError(f'GT pixel count mismatch {k}:{v}')
        truth.append(Instance(v-1,mask))
    if set(SCANS[v-1] for v in ids)!=set(row['visible_pixels']):
        raise ValueError(f'GT instances mismatch {k}')
    return image,depth,truth

def draw(image,objects,title,conf=0):
    out=image.copy()
    for p in objects:
        if p.det_score < conf: continue
        color=COLORS[p.label]; m=p.mask
        out[m]=np.asarray(out[m]*.48+np.array(color)*.52,np.uint8)
        contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,contours,-1,color,1)
        x,y,w,h=cv2.boundingRect(m.astype(np.uint8))
        cv2.putText(out,f'{SCANS[p.label]} {p.score:.2f}',(x,max(18,y-4)),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    cv2.rectangle(out,(0,0),(290,33),(20,20,20),-1)
    cv2.putText(out,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(240,240,240),1,cv2.LINE_AA)
    return out

def save_preview(path,image,truth,preds,conf):
    views=[draw(image,truth,'GT raw instance masks')]+[draw(image,preds[n],n+' prediction',conf) for n in NAMES]
    mosaic=cv2.vconcat([cv2.hconcat(views[:2]),cv2.hconcat(views[2:])])
    ok,b=cv2.imencode('.jpg',mosaic,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok: raise RuntimeError('Preview encode failed')
    path.write_bytes(b.tobytes())

def classifier_summary(rows):
    result={}
    for n in ('B','C'):
        a=[r for r in rows if r['pipeline']==n]
        c=np.zeros((9,9),int); g=np.zeros((9,9),int)
        for r in a:
            c[r['truth'],r['prediction']]+=1
            g[r['truth'],r['oracle_coarse_prediction']]+=1
        result[n]={'crops':len(a),'global_accuracy':float(np.trace(c)/len(a)) if a else None,
                   'true_coarse_gated_accuracy':float(np.trace(g)/len(a)) if a else None,
                   'global_confusion':c.tolist(),'true_coarse_gated_confusion':g.tolist()}
    return result

def benchmark(pipelines,folder,rows,conf,n_warm,n_frames):
    # Benchmark at operating threshold, not the lower AP ranking cutoff. Excludes disk I/O.
    warm=min(n_warm,max(0,len(rows)-2))
    timing=[]
    for i,row in enumerate(rows[:warm+1]):
        image,d,_=read_frame(folder,row)
        _,_,times=pipelines.process(image,d,row['camera'],conf)
        if i==0:
            timing.append({'frame':row['frame'],'kind':'cold_first_call','mode':row['mode'],'times':times})
    available=rows[warm+1:]
    count=len(available) if n_frames==0 else min(n_frames,len(available))
    indices=np.linspace(0,len(available)-1,count,dtype=int) if count else []
    for i in indices:
        row=available[int(i)];image,d,_=read_frame(folder,row)
        _,_,times=pipelines.process(image,d,row['camera'],conf)
        timing.append({'frame':row['frame'],'kind':'warm_measured','mode':row['mode'],'times':times})
    summary={}
    for n in NAMES:
        warmrows=[r['times'][n] for r in timing if r['kind']=='warm_measured']
        data={}
        for k in ('detector_ms','crop_ms','classifier_ms','xyz_ms','pipeline_ms','objects'):
            v=np.array([r[k] for r in warmrows])
            data[k]={'mean':float(v.mean()),'median':float(np.median(v)),'p95':float(np.quantile(v,.95))} if len(v) else None
        summary[n]={'first_call':timing[0]['times'][n], 'warm':data,'warm_count':len(warmrows)}
    return {'load_ms':pipelines.load_ms,'warmup_frames_after_first':warm,'measured':timing,'summary':summary,
            'scope':'read RGB/depth already in RAM; includes detector pre/postprocess, CPU mask transfer, all accepted-object crop/classification and world centroid. B/C share measured coarse+crop+centroid, add own classifier time; pipeline_ms is sum of non-overlapping timed stages. Synchronize CUDA. FP32, image batch 1 and ROI batch all objects. First call is model load excluded and sequential A/coarse/B/C on same process (not isolated process cold start).'}

def save_csv(path,header,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def export_csv(output,results,conf,threshold,crop_rows,timing,all_metrics):
    perframe=[]; details=[]; failures=[]; byclass=[]
    for n,records in results.items():
        for r in records:
            op=operating(r,conf,threshold)
            perframe.append([n,r['frame'],r['mode'],r['overlap_requested']]+[op[k] for k in ('gt','pred','matched','correct','wrong','miss','unmatched_pred')])
            for d in op['detail']:
                g=r['truth'][d['gt']] if d['gt'] is not None else None
                p=r['pred'][d['pred']] if d['pred'] is not None else None
                vals=[n,r['frame'],r['mode'],r['overlap_requested'],d['status'],SCANS[g['label']] if g else None,SCANS[p['label']] if p else None,g['pixels'] if g else None,p['score'] if p else None,p['det_score'] if p else None,d['iou'],d['error_mm']]
                details.append(vals)
                if d['status']!='correct' or (d['error_mm'] is not None and d['error_mm']>20): failures.append(vals)
        m=all_metrics[n]['operating']; ap=all_metrics[n]['AP']
        save_csv(output/f'confusion_{n}.csv',['truth/pred']+list(LABELS),[[l]+row for l,row in zip(LABELS,m['confusion'])])
        for scan,v in m['per_class_operating'].items():
            byclass.append([n,scan,v['gt'],v['pred'],v['matched'],v['correct'],v['geometry_recall'],v['precision'],v['recall'],v['f1'],ap['by_class'][scan]['AP50'],ap['by_class'][scan]['AP50_95']])
    save_csv(output/'per_frame.csv',['pipeline','frame','complexity','overlap_requested','gt','pred','matched','correct','wrong_class','misses','unmatched_pred'],perframe)
    fields=['pipeline','frame','complexity','overlap_requested','status','gt_scan','pred_scan','gt_visible_pixels','fine_score','detector_score','raw_mask_iou','visible_centroid_error_mm']
    save_csv(output/'per_instance.csv',fields,details)
    save_csv(output/'failures.csv',fields,failures)
    save_csv(output/'per_class.csv',['pipeline','scan','gt','pred','matched','correct','geometry_recall','precision','recall','f1','mask_ap50','mask_ap50_95'],byclass)
    save_csv(output/'classifier_crop_audit.csv',['pipeline','frame','gt_scan','global_pred','true_coarse_pred'],[[r['pipeline'],r['frame'],SCANS[r['truth']],SCANS[r['prediction']],SCANS[r['oracle_coarse_prediction']]] for r in crop_rows])
    if timing:
        metrics=['detector_ms','crop_ms','classifier_ms','xyz_ms','pipeline_ms','objects']
        save_csv(output/'latency.csv',['pipeline','frame','kind','complexity']+metrics,[[n,r['frame'],r['kind'],r['mode']]+[r['times'][n][k] for k in metrics] for r in timing['measured'] for n in NAMES])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--raw',type=Path,default=ROOT/'Capture'/'Image'/'dataset_20261223')
    p.add_argument('--split',choices=['val','test'],default='test')
    p.add_argument('--name',required=True)
    p.add_argument('--a-weights',type=Path,default=ROOT/'training/runs/exp_yolo9/weights/best.pt')
    p.add_argument('--coarse-weights',type=Path,default=ROOT/'training/runs/exp_yolo3/weights/best.pt')
    p.add_argument('--b-weights',type=Path,default=ROOT/'training/runs/exp_resnet18/best.pt')
    p.add_argument('--c-weights',type=Path,default=ROOT/'training/runs/exp_deit_tiny/best.pt')
    p.add_argument('--manifest',type=Path,default=ROOT/MANIFEST,help='frozen final checkpoint manifest from evaluation.provenance')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--conf',type=float,default=.25,help='operating detector confidence fixed before final test')
    p.add_argument('--ap-conf',type=float,default=.001)
    p.add_argument('--iou',type=float,default=.5,help='operating geometry IoU')
    p.add_argument('--nms-iou',type=float,default=.7)
    p.add_argument('--max-det',type=int,default=30)
    p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--benchmark-frames',type=int,default=60,help='0 benchmarks all frames except warmup')
    p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--previews',type=int,default=6)
    p.add_argument('--limit',type=int,default=None,help='optional incomplete split check, not final result')
    p.add_argument('--mock-smoke',action='store_true',help='VAL only, <=10 frames, oracle masks; check plumbing, NOT model accuracy')
    p.add_argument('--adapter-smoke',action='store_true',help='VAL-only actual smoke checkpoints; NOT final comparison')
    a=p.parse_args()
    if not a.name.isidentifier() or not 0<a.ap_conf<=a.conf<=1 or not 0<a.iou<=1: raise ValueError('Invalid name or thresholds')
    if a.mock_smoke and (a.split!='val' or not a.limit or a.limit>10):
        raise ValueError('Mock smoke requires explicit --split val --limit 1..10; NEVER score the test split with mock predictions.')
    if a.adapter_smoke and (a.mock_smoke or a.split!='val' or not a.limit or a.limit>10 or a.device!='cpu'):
        raise ValueError('Adapter smoke requires --split val --limit 1..10 --device cpu; not mock or test.')
    if a.limit is not None and a.limit<1: raise ValueError('Positive limit required')
    if min(a.previews,a.warmup,a.benchmark_frames,a.bootstrap)<0: raise ValueError('Nonnegative counts required')
    weights={'A':a.a_weights,'BC':a.coarse_weights,'B':a.b_weights,'C':a.c_weights}
    provenance=None
    if a.split=='test':
        if a.limit is not None:
            raise ValueError('The held-out test must be evaluated in full; use validation for partial checks')
        # This gate must run before read_index opens the held-out frame index.
        provenance=verify(a.manifest,ROOT,a.raw,weights,settings_from(a))
    folder,rows=read_index(a.raw,a.split)
    total=len(rows)
    if a.split=='test' and total!=450:
        raise ValueError(f'Expected 450 frozen test frames, got {total}')
    if a.limit: rows=rows[:a.limit]
    output=ROOT/'evaluation'/'runs'/a.name
    output.mkdir(parents=True,exist_ok=False)
    kind='ORACLE_SMOKE_NOT_REAL' if a.mock_smoke else 'SMOKE_MODEL_NOT_COMPARISON' if a.adapter_smoke else 'MEASURED_MODEL'
    cfg={'kind':kind,'split':a.split,'full_split':len(rows)==total,'images':len(rows),'total_split_images':total,
         'fixed_detector_conf':a.conf,'AP_detection_conf_floor':a.ap_conf,'geometry_iou':a.iou,'nms_iou':a.nms_iou,
         'max_detections_per_image':a.max_det,'imgsz':a.imgsz,'device':a.device,'labels':SCAN_INFO,
         'data_config_sha256':sha(a.raw/'dataset_config.json'),'frame_index_sha256':sha(folder/'frames.jsonl'),
         'scope':'closed synthetic scan ID, one mesh each; no clinical validation or unseen-instrument claim',
         'fine_decision':'B/C restrict to predicted coarse subclass trio; AP score=detector confidence times conditional fine softmax; operating acceptance by detector score',
         'localization':'mean visible world surface points using true depth; no physical grasp or object centre claim'}
    if provenance is not None: cfg['checkpoint_provenance']=provenance
    write_json(output/'status.json',{'state':'running','config':cfg})
    pipes=None; timing=None
    if not a.mock_smoke:
        cfg['checkpoints']={k:{'name':v.name,'sha256':sha(v)} for k,v in weights.items()}
        if provenance is not None and any(cfg['checkpoints'][k]['sha256']!=entry['sha256']
                for k,entry in provenance['manifest']['checkpoints'].items()):
            raise RuntimeError('A checkpoint changed after the provenance gate')
        pipes=Pipelines(a.a_weights,a.coarse_weights,a.b_weights,a.c_weights,a.device,a.imgsz,a.nms_iou,a.max_det)
        print('Benchmark fixed operating point',flush=True)
        timing=benchmark(pipes,folder,rows,a.conf,a.warmup,a.benchmark_frames)
        write_json(output/'benchmark.json',timing)
    results={n:[] for n in NAMES};crop_rows=[]
    if a.previews: (output/'previews').mkdir()
    start=time.perf_counter()
    with (output/'prediction_records.jsonl').open('w',encoding='utf-8') as log:
        for i,row in enumerate(rows):
            image,d,gt=read_frame(folder,row);cam=row['camera']
            true_xyz=[visible_centroid(g.mask,d,cam) for g in gt]
            if a.mock_smoke:
                preds={n:[Instance(g.label,g.mask.copy(),.99,.99) for g in gt] for n in NAMES}
                pred_xyz={n:true_xyz for n in NAMES}
                audit={n:[{'truth':g.label,'prediction':g.label,'oracle_coarse_prediction':g.label} for g in gt] for n in ('B','C')}
            else:
                preds,pred_xyz,_=pipes.process(image,d,cam,a.ap_conf)
                audit=pipes.crop_audit(image,gt)
            if len(preds['B'])!=len(preds['C']) or any(not np.array_equal(b.mask,c.mask) or b.det_score!=c.det_score for b,c in zip(preds['B'],preds['C'])):
                raise RuntimeError('B/C geometry differs')
            for n in NAMES:
                record=frame_record(row['frame'],gt,preds[n],d,cam,row['mode'],row['overlap_requested'],true_xyz,pred_xyz[n])
                results[n].append(record)
                log.write(json.dumps({'pipeline':n,**record},allow_nan=False,separators=(',',':'))+'\n')
            for n,entries in audit.items(): crop_rows.extend({'pipeline':n,'frame':row['frame'],**x} for x in entries)
            if i<a.previews: save_preview(output/'previews'/f"{row['frame']}.jpg",image,gt,preds,a.conf)
            if (i+1)%25==0 or i+1==len(rows):
                log.flush(); print(f'Measured {i+1}/{len(rows)} frames ({time.perf_counter()-start:.1f}s)',flush=True)
    all_metrics={}
    for n,recs in results.items():
        print('Summarizing',n,flush=True)
        all_metrics[n]={'operating':summarize(recs,a.conf,a.iou),'AP':mask_ap(recs),
                        'strata':strata(recs,a.conf,a.iou)}
    comparison=paired_bootstrap(results,a.conf,a.iou,a.bootstrap)
    if comparison:
        groups={}
        for mode in sorted({r['mode'] for r in results['A']}):
            groups[mode]=paired_bootstrap({n:[r for r in recs if r['mode']==mode] for n,recs in results.items()},a.conf,a.iou,a.bootstrap)
        for overlap in (False,True):
            groups[f'overlap_requested_{overlap}']=paired_bootstrap({n:[r for r in recs if r['overlap_requested']==overlap] for n,recs in results.items()},a.conf,a.iou,a.bootstrap)
        comparison['frame_groups']=groups
        comparison['gt_visible_area_recall']=paired_size_recall(results,a.conf,a.iou,a.bootstrap)
    if timing is not None:
        timing['paired_warm_latency_ci']=paired_latency_intervals(timing['measured'],a.bootstrap)
        write_json(output/'benchmark.json',timing)
    out={'config':cfg,'models':all_metrics,'classifier_GT_crop_oracle_audit':classifier_summary(crop_rows),
         'latency':None if timing is None else {k:v for k,v in timing.items() if k!='measured'},
         'paired_frame_bootstrap':comparison,
         'definitions':{'e2e_success_rate':'primary end-to-end success: correct geometry-matched 9-class labels / all GT (equal to recall)',
                        'e2e_union_accuracy':'correct geometry-matched 9-class labels / (all GT + unmatched predictions); extra predictions penalized',
                        'e2e_accuracy':'legacy alias of e2e_union_accuracy',
                        'macro_f1':'mean of per-class F1 across scan classes with GT or kept predictions; neither present is NA',
                        'localization_bootstrap':'coverage = valid error count / all GT; MAE is conditional on valid matches, possibly different object subsets per pipeline; paired resampling by identical frame IDs',
                        'precision_recall_f1':'correct geo-matched classes / kept predictions, GT; F1=2correct/(G+P)',
                        'mask_AP':'class-aware confidence matching, 101 recall samples; original raster labels, no polygon approximation or crowd handling',
                        'small_objects':'GT visible area < 32^2 original px; medium <96^2; recall-based groups',
                        'overlap_requested':'sample intended near-overlap, not measured occlusion fraction',
                        'failures_csv':'miss/wrong/unmatched or valid centroid error >20 mm (review heuristic, not clinical tolerance)'}}
    if not a.mock_smoke:
        b=all_metrics['B']['operating']; c=all_metrics['C']['operating']
        if b['localization_geometry']!=c['localization_geometry']:
            raise RuntimeError('B/C raw geometry localization differs despite shared masks')
    write_json(output/('SMOKE_ONLY.json' if a.mock_smoke else 'SMOKE_ADAPTER_ONLY.json' if a.adapter_smoke else 'results.json'),out)
    export_csv(output,results,a.conf,a.iou,crop_rows,timing,all_metrics)
    write_json(output/'status.json',{'state':'completed','config':cfg})
    print('COMPLETE',kind,output,flush=True)

SCAN_INFO=[{'fine_id':i,'scan':s,'coarse_id':i//3} for i,s in enumerate(SCANS)]
if __name__=='__main__': main()



