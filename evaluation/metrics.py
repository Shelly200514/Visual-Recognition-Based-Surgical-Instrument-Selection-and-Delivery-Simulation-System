"""ScrubRelay metric core: raw masks, matching, AP, localization, and paired summaries.

Uses NumPy only; no model weights, GPU, or dataset I/O required.
"""
from dataclasses import dataclass
import math
import numpy as np


SCANS = ('054','058','062','063','071','079','093','095','098')
LABELS = SCANS + ('background/miss',)

@dataclass
class Instance:
    label: int
    mask: np.ndarray
    score: float = 1.0
    det_score: float = 1.0

def mask_iou(pred, truth):
    """Pairwise P x G IoU over the original raster; no polygon reconstructions."""
    out = np.zeros((len(pred), len(truth)), dtype=float)
    pa = [int(np.count_nonzero(p.mask)) for p in pred]
    ga = [int(np.count_nonzero(g.mask)) for g in truth]
    for i, p in enumerate(pred):
        for j, g in enumerate(truth):
            if p.mask.shape != g.mask.shape:
                raise ValueError('Masks must have equal original-image shape')
            inter = int(np.count_nonzero(np.logical_and(p.mask, g.mask)))
            union = pa[i] + ga[j] - inter
            out[i,j] = inter / union if union else 0.
    return out

def _assignment_min(cost):
    """Exact rectangular Hungarian assignment (minimization, no SciPy dependency).

    Each of the smaller dimension is assigned once. Standard shortest
    augmenting-path primal-dual algorithm with row/column potentials.
    """
    a=np.asarray(cost,dtype=float)
    if a.ndim!=2: raise ValueError('Assignment cost must be a matrix')
    if not a.size: return np.empty(0,dtype=int),np.empty(0,dtype=int)
    if not np.isfinite(a).all(): raise ValueError('Assignment cost must be finite')
    transposed=a.shape[0]>a.shape[1]
    if transposed: a=a.T
    n,m=a.shape
    u=np.zeros(n+1);v=np.zeros(m+1)
    p=np.zeros(m+1,dtype=int);way=np.zeros(m+1,dtype=int)
    for row in range(1,n+1):
        p[0]=row; col=0
        dist=np.full(m+1,np.inf);used=np.zeros(m+1,dtype=bool)
        while True:
            used[col]=True; active=p[col]
            reduced=a[active-1]-u[active]-v[1:]
            better=(~used[1:])&(reduced<dist[1:])
            dist[1:][better]=reduced[better]
            way[1:][better]=col
            options=np.where(~used[1:],dist[1:],np.inf)
            next_col=int(options.argmin())+1
            delta=options[next_col-1]
            u[p[used]]+=delta;v[used]-=delta;dist[~used]-=delta
            col=next_col
            if p[col]==0: break
        while col:
            previous=way[col];p[col]=p[previous];col=previous
    jj=np.flatnonzero(p[1:])+1
    rr=p[jj]-1;cc=jj-1
    if transposed: rr,cc=cc,rr
    order=np.argsort(rr)
    return rr[order],cc[order]

def match_geometry(iou, threshold=.5):
    """Maximize number of valid matches, then total IoU; labels/scores are not used."""
    iou = np.asarray(iou, dtype=float)
    if iou.ndim != 2:
        raise ValueError('IoU must be a matrix')
    if not iou.size:
        return []
    bonus = min(iou.shape) + 1
    valid = iou >= threshold
    reward = np.where(valid, bonus+iou, 0.0)
    pp, gg = _assignment_min(-reward)
    return [(int(p),int(g)) for p,g in zip(pp,gg) if valid[p,g]]

def rotation_matrix(q):
    """Unit quaternion w,x,y,z to world-from-camera rotation; MuJoCo convention."""
    q = np.asarray(q, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) == 0:
        raise ValueError('Invalid camera quaternion')
    w,x,y,z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])

def visible_centroid(mask, depth_m, camera):
    """World coordinates of mean visible surface pixel points, or None.

    MuJoCo depth is optical-axis distance (metres), camera looks -Z and +Y up.
    Image rows increase downward. No pose truth, bbox centre or depth extrapolation.
    """
    mask = np.asarray(mask, bool)
    depth_m = np.asarray(depth_m)
    if mask.shape != depth_m.shape:
        raise ValueError('Depth/mask shapes differ')
    zz, uu = np.nonzero(mask & np.isfinite(depth_m) & (depth_m>0))
    if len(zz) < 3:
        return None
    d = depth_m[zz,uu].astype(np.float64)
    k = camera['intrinsics']
    fx, fy = float(k['fx']),float(k['fy'])
    if fx <= 0 or fy <= 0:
        raise ValueError('Invalid focal length')
    # Computing mean before rigid transform is equivalent to mean world points.
    local = np.array([np.mean((uu-float(k['cx']))*d/fx),
                      np.mean(-(zz-float(k['cy']))*d/fy),-np.mean(d)])
    world = rotation_matrix(camera['quat_wxyz'])@local + np.asarray(camera['position_m'],float)
    return world.tolist() if np.isfinite(world).all() else None

def frame_record(frame, truth, pred, depth, camera, mode, overlap, gt_points=None, pred_points=None):
    gt = [{'label':int(g.label),'pixels':int(np.count_nonzero(g.mask)),
           'world_m':visible_centroid(g.mask,depth,camera) if gt_points is None else gt_points[i]}
          for i,g in enumerate(truth)]
    pp = [{'label':int(p.label),'pixels':int(np.count_nonzero(p.mask)),
           'score':float(p.score),'det_score':float(p.det_score),
           'world_m':visible_centroid(p.mask,depth,camera) if pred_points is None else pred_points[i]}
          for i,p in enumerate(pred)]
    if any(not 0<=x['label']<len(SCANS) for x in gt+pp):
        raise ValueError('Invalid fine label')
    return {'frame':str(frame),'mode':str(mode),'overlap_requested':bool(overlap),
            'truth':gt,'pred':pp,'iou':mask_iou(pred,truth).tolist()}

def pairwise_matrix(record):
    return np.asarray(record['iou'],float).reshape(len(record['pred']),len(record['truth']))

def operating(record, conf=.25, threshold=.5):
    """One fixed operating point: keep by detector confidence; always classify kept masks."""
    pp, gg = record['pred'], record['truth']
    valid = [i for i,p in enumerate(pp) if p['det_score'] >= conf]
    mat = pairwise_matrix(record)
    pairs = [(valid[p],g) for p,g in match_geometry(mat[valid,:], threshold)]
    pm, gm = {p for p,_ in pairs},{g for _,g in pairs}
    confmat = np.zeros((10,10),dtype=int)
    detail = []
    correct = 0
    for p,g in pairs:
        pc,gc = pp[p]['label'],gg[g]['label']
        confmat[gc,pc] += 1
        same = pc==gc
        correct += int(same)
        a,b=pp[p]['world_m'],gg[g]['world_m']
        error_mm = float(1000*np.linalg.norm(np.asarray(a)-np.asarray(b))) if a is not None and b is not None else None
        detail.append({'gt':g,'pred':p,'status':'correct' if same else 'wrong_class',
                       'iou':float(mat[p,g]),'error_mm':error_mm})
    for g in range(len(gg)):
        if g not in gm:
            confmat[gg[g]['label'],9] += 1
            detail.append({'gt':g,'pred':None,'status':'miss','iou':None,'error_mm':None})
    for p in valid:
        if p not in pm:
            confmat[9,pp[p]['label']] += 1
            detail.append({'gt':None,'pred':p,'status':'false_positive','iou':None,'error_mm':None})
    return {'gt':len(gg),'pred':len(valid),'matched':len(pairs),'correct':correct,
            'wrong':len(pairs)-correct,'miss':len(gg)-len(pairs),
            'unmatched_pred':len(valid)-len(pairs),'confusion':confmat,'detail':detail}

def ratio(a,b):
    return float(a/b) if b else None

def prf(correct,pred,gt):
    return {'precision':ratio(correct,pred),'recall':ratio(correct,gt),
            'f1':ratio(2*correct,pred+gt)}

def summarize_errors(errors, denom):
    x=np.asarray(errors,float)
    return {'count':int(len(x)),'coverage':ratio(len(x),denom),
            'mae_mm':float(np.mean(x)) if len(x) else None,
            'rmse_mm':float(np.sqrt(np.mean(x**2))) if len(x) else None,
            'median_mm':float(np.median(x)) if len(x) else None,
            'p95_mm':float(np.quantile(x,.95)) if len(x) else None}

def summarize(records, conf=.25, threshold=.5):
    totals=dict.fromkeys(('gt','pred','matched','correct','wrong','miss','unmatched_pred'),0)
    confusion=np.zeros((10,10),int)
    ious=[]; allerr=[]; okerr=[]
    for record in records:
        op=operating(record,conf,threshold)
        for k in totals: totals[k]+=op[k]
        confusion+=op['confusion']
        for d in op['detail']:
            if d['iou'] is not None: ious.append(d['iou'])
            if d['error_mm'] is not None:
                allerr.append(d['error_mm'])
                if d['status']=='correct': okerr.append(d['error_mm'])
    per_class={}
    for i,scan in enumerate(SCANS):
        support=int(confusion[i,:].sum())
        preds=int(confusion[:,i].sum())
        correctly=int(confusion[i,i])
        matched=int(confusion[i,:9].sum())
        per_class[scan]={'gt':support,'pred':preds,'matched':matched,'correct':correctly,
                         'geometry_recall':ratio(matched,support),**prf(correctly,preds,support)}
    m=totals['matched']; n=totals['gt']; c=totals['correct']; p=totals['pred']
    class_f1=[v['f1'] for v in per_class.values() if v['f1'] is not None]
    union_accuracy=ratio(c,n+totals['unmatched_pred'])
    return {**totals,'frames':len(records),**prf(c,p,n),
            'macro_f1':float(np.mean(class_f1)) if class_f1 else None,
            'macro_f1_class_count':len(class_f1),
            'geometry_recall':ratio(m,n),'classification_given_match':ratio(c,m),
            'e2e_success_rate':ratio(c,n),
            'e2e_union_accuracy':union_accuracy,
            'e2e_accuracy':union_accuracy,  # compatibility with earlier viewer/reports
            'matched_mask_mean_iou':float(np.mean(ious)) if ious else None,
            'localization_geometry':summarize_errors(allerr,n),
            'localization_correct_class':summarize_errors(okerr,n),
            'confusion':confusion.tolist(),'per_class_operating':per_class}

def ap_at_iou(records, label, threshold):
    """COCO-style 101 recall-point interpolated AP, one class/IoU threshold.

    Class-aware, confidence-ranked greedy matching per frame. No crowd or area
    ignore (all nine scan IDs and all visible GT instances are evaluated).
    """
    true = []; matrix = []; ranking = []
    for i,rec in enumerate(records):
        ids = [j for j,g in enumerate(rec['truth']) if g['label']==label]
        true.append(ids)
        matrix.append(pairwise_matrix(rec))
        ranking.extend((float(p['score']),i,j) for j,p in enumerate(rec['pred']) if p['label']==label)
    n=sum(len(ids) for ids in true)
    if not n:
        return None
    # Python stable sort preserves deterministic frame/list order for score ties.
    ranking.sort(key=lambda r:-r[0]); used=[set() for _ in true]
    hits=[]
    for _,i,j in ranking:
        eligible=[g for g in true[i] if g not in used[i] and matrix[i][j,g]>=threshold]
        if not eligible: hits.append(0);continue
        g=max(eligible,key=lambda g:matrix[i][j,g]); used[i].add(g); hits.append(1)
    if not hits: return 0.0
    tp=np.cumsum(hits)
    recall=tp/n; prec=tp/np.arange(1,len(tp)+1)
    envelope=np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.mean([envelope[np.searchsorted(recall,r,side='left')]
                          if r<=recall[-1] else 0. for r in np.linspace(0,1,101)]))

def mask_ap(records):
    thresholds=[round(x,2) for x in np.linspace(.5,.95,10)]
    table={}
    for i,scan in enumerate(SCANS):
        a=[ap_at_iou(records,i,t) for t in thresholds]
        table[scan]={'support':sum(g['label']==i for r in records for g in r['truth']),
                     'AP50':a[0], 'AP50_95':float(np.mean(a)) if a[0] is not None else None}
    valid=[x for x in table.values() if x['AP50'] is not None]
    return {'mask_AP50':float(np.mean([x['AP50'] for x in valid])) if valid else None,
            'mask_AP50_95':float(np.mean([x['AP50_95'] for x in valid])) if valid else None,
            'by_class':table,'thresholds':thresholds}

def strata(records, conf=.25, threshold=.5):
    # Frame-level groups retain both precision and recall; object sizes use GT-only metrics.
    groups={s:summarize([r for r in records if r['mode']==s],conf,threshold) for s in sorted({r['mode'] for r in records})}
    groups.update({f'overlap_requested_{s}':summarize([r for r in records if r['overlap_requested']==s],conf,threshold) for s in (False,True)})
    sizes={}
    for key in ('small','medium','large'):
        n=matched=correct=0; ious=[]; errors=[]
        for r in records:
            op=operating(r,conf,threshold)
            for d in op['detail']:
                if d['gt'] is None: continue
                px=r['truth'][d['gt']]['pixels']
                size='small' if px<32**2 else 'medium' if px<96**2 else 'large'
                if size!=key: continue
                n+=1
                if d['pred'] is not None:
                    matched+=1; correct+=int(d['status']=='correct'); ious.append(d['iou'])
                    if d['error_mm'] is not None: errors.append(d['error_mm'])
        sizes[key]={'gt':n,'matched':matched,'correct':correct,'geometry_recall':ratio(matched,n),
                    'correct_class_recall':ratio(correct,n),'mean_matched_iou':float(np.mean(ious)) if ious else None,
                    'localization_geometry':summarize_errors(errors,n)}
    return {'frame_groups':groups,'gt_visible_area':sizes}

def paired_bootstrap(results, conf=.25, threshold=.5, n_boot=1000, seed=20261224):
    """Resample identical image IDs for each pipeline; paired percentile CIs."""
    names=list(results)
    if not names or not results[names[0]] or n_boot<=0: return {}
    ids=[r['frame'] for r in results[names[0]]]
    if any([r['frame'] for r in results[k]]!=ids for k in names):
        raise ValueError('Paired bootstrap requires same ordered frame IDs')
    metrics={}
    n_class=len(SCANS)
    for k in names:
        values=[]
        for r in results[k]:
            op=operating(r,conf,threshold)
            cm=op['confusion']
            errors=[d['error_mm'] for d in op['detail'] if d['error_mm'] is not None]
            correct_errors=[d['error_mm'] for d in op['detail']
                            if d['status']=='correct' and d['error_mm'] is not None]
            values.append(np.concatenate((
                [op['correct'],op['gt'],op['pred'],op['gt']+op['unmatched_pred']],
                np.diag(cm)[:n_class],cm[:,:n_class].sum(axis=0),cm[:n_class,:].sum(axis=1),
                [len(errors),sum(errors),len(correct_errors),sum(correct_errors)])))
        metrics[k]=np.asarray(values,float)
    rng=np.random.default_rng(seed)
    # One shared draw per bootstrap iteration, with whole scenes (frames) as units.
    # Count repeated scenes rather than materializing every per-class detail array.
    draw=rng.integers(0,len(ids),size=(n_boot,len(ids)))
    counts=np.asarray([np.bincount(row,minlength=len(ids)) for row in draw],float)
    def scores(v):
        c,g,p,e=np.moveaxis(v[...,:4],-1,0)
        def div(x,y):
            return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
        tp,cp,cg=np.split(v[...,4:4+3*n_class],3,axis=-1)
        class_f1=div(2*tp,cp+cg)
        macro=div(np.nansum(class_f1,axis=-1),np.isfinite(class_f1).sum(axis=-1))
        ng,eg,nc,ec=np.moveaxis(v[...,4+3*n_class:],-1,0)
        return np.stack([div(c,g),div(c,p),div(2*c,p+g),div(c,e),
                         div(c,g),div(c,e),macro,div(ng,g),div(eg,ng),
                         div(nc,g),div(ec,nc)],axis=-1)
    sample={k:scores(counts@v) for k,v in metrics.items()}
    point={k:scores(v.sum(axis=0)) for k,v in metrics.items()}
    metric_names=('recall','precision','f1','e2e_accuracy',
                  'e2e_success_rate','e2e_union_accuracy','macro_f1',
                  'localization_geometry_coverage','localization_geometry_mae_mm',
                  'localization_correct_class_coverage','localization_correct_class_mae_mm')
    def report(samples,points):
        out={}
        for i,m in enumerate(metric_names):
            vals=samples[:,i]; vals=vals[np.isfinite(vals)]; p=float(points[i])
            out[m]={'estimate':p if math.isfinite(p) else None,'ci95':[float(x) for x in np.quantile(vals,[.025,.975])] if len(vals) else None}
        return out
    individual={k:report(sample[k],point[k]) for k in names}
    paired={f'{b}_minus_{a}':report(sample[b]-sample[a],point[b]-point[a]) for i,a in enumerate(names) for b in names[i+1:]}
    return {'resamples':n_boot,'seed':seed,'unit':'frame','individual':individual,'paired_differences':paired,
            'localization_scope':'coverage uses all GT; MAE is conditional on valid matched positions (potentially different GT subsets by pipeline). Compare both, not errors alone.'}



def paired_size_recall(results, conf=.25, threshold=.5, n_boot=1000, seed=20261224):
    """Paired GT area-stratum recall intervals; frame-clustered, no precision by size."""
    names=list(results)
    if not names or not results[names[0]] or n_boot<=0: return {}
    ids=[r['frame'] for r in results[names[0]]]
    if any([r['frame'] for r in results[k]]!=ids for k in names):
        raise ValueError('Paired size bootstrap requires identical ordered frames')
    rng=np.random.default_rng(seed)
    draw=rng.integers(0,len(ids),size=(n_boot,len(ids)))
    output={}
    for size,lo,hi in [('small',0,32**2),('medium',32**2,96**2),('large',96**2,math.inf)]:
        rows={}
        for k,recs in results.items():
            arr=[]
            for r in recs:
                op=operating(r,conf,threshold)
                selected=[d for d in op['detail'] if d['gt'] is not None and lo<=r['truth'][d['gt']]['pixels']<hi]
                arr.append([len(selected),sum(d['pred'] is not None for d in selected),sum(d['status']=='correct' for d in selected)])
            rows[k]=np.asarray(arr,float)
        def scores(arr):
            v=arr.sum(axis=-2); g,m,c=np.moveaxis(v,-1,0)
            return np.stack([np.divide(m,g,out=np.full_like(g,np.nan),where=g>0),
                             np.divide(c,g,out=np.full_like(g,np.nan),where=g>0)],-1)
        points={k:scores(v) for k,v in rows.items()}; samples={k:scores(v[draw]) for k,v in rows.items()}
        def report(samples,point):
            ret={}
            for i,label in enumerate(('geometry_recall','correct_class_recall')):
                x=samples[:,i];x=x[np.isfinite(x)]
                ret[label]={'estimate':float(point[i]) if np.isfinite(point[i]) else None,
                            'ci95':[float(q) for q in np.quantile(x,[.025,.975])] if len(x) else None}
            return ret
        output[size]={'gt_support':int(rows[names[0]][:,0].sum()),
                      'individual':{k:report(samples[k],points[k]) for k in names},
                      'paired_differences':{f'{b}_minus_{a}':report(samples[b]-samples[a],points[b]-points[a]) for i,a in enumerate(names) for b in names[i+1:]}}
    return output

def paired_latency_intervals(timing_records, n_boot=1000, seed=20261224):
    """Paired warm mean/median latency differences on the same measured frames."""
    rows=[r for r in timing_records if r['kind']=='warm_measured']
    if not rows or n_boot<=0:return {}
    names=list(rows[0]['times'])
    vals={n:np.array([r['times'][n]['pipeline_ms'] for r in rows],float) for n in names}
    idx=np.random.default_rng(seed).integers(0,len(rows),size=(n_boot,len(rows)))
    result={}
    for i,a in enumerate(names):
        for b in names[i+1:]:
            result[f'{b}_minus_{a}']={}
            for label,func in [('mean_ms',np.mean),('median_ms',np.median)]:
                delta=func(vals[b][idx],axis=1)-func(vals[a][idx],axis=1)
                result[f'{b}_minus_{a}'][label]={'estimate':float(func(vals[b])-func(vals[a])),
                    'ci95':[float(x) for x in np.quantile(delta,[.025,.975])]}
    return {'frame_count':len(rows),'resamples':n_boot,'paired_differences':result}


