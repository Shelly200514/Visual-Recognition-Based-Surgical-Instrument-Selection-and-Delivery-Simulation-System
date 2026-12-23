"""Export aligned YOLO9/YOLO3 segmentation polygons and nine-class RGB crops."""
from pathlib import Path
import argparse, collections, csv, json, os, shutil
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
SCANS=['054','058','062','063','071','079','093','095','098']
COARSE=['scalpel','scissors','tweezers']
SPLITS=['train','val','test']

def decode(path,flag):
    im=cv2.imdecode(np.frombuffer(path.read_bytes(),dtype=np.uint8),flag)
    if im is None: raise ValueError(f'Cannot decode {path}')
    return im

def png(path,im):
    ok,b=cv2.imencode('.png',im)
    if not ok: raise RuntimeError('Encode failed')
    path.write_bytes(b.tobytes())

def link_file(src,dst):
    # NTFS hardlinks avoid duplicating multi-GB image data. Read only; don't modify linked images.
    try: os.link(src,dst)
    except OSError: shutil.copy2(src,dst)

def bridge_rings(binary):
    # YOLO row format allows one polygon per instance. Join disconnected contours
    # and hole boundaries by doubled shortest bridges; preserve raw mask for evaluation.
    contours,_=cv2.findContours(binary.astype(np.uint8),cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    rings=[c.reshape(-1,2) for c in contours if len(c)>=3 and abs(cv2.contourArea(c))>=0.5]
    if not rings: raise ValueError('No valid polygon contour')
    rings.sort(key=lambda x:abs(cv2.contourArea(x)),reverse=True)
    polygon=rings[0]
    for ring in rings[1:]:
        dist=((polygon[:,None,:].astype(np.float32)-ring[None,:,:])**2).sum(axis=2)
        i,j=np.unravel_index(dist.argmin(),dist.shape)
        ring=np.concatenate([ring[j:],ring[:j+1]])
        polygon=np.concatenate([polygon[:i+1],ring,polygon[i:i+1],polygon[i+1:]])
    return polygon.astype(np.int32),len(rings)

def square_crop(rgb, xyxy, padding=.15):
    # Same function is used for GT training crops and predicted inference crops.
    x0,y0,x1,y1=map(float,xyxy)
    side=max(2,int(np.ceil(max(x1-x0,y1-y0)*(1+2*padding))))
    cx,cy=(x0+x1)/2,(y0+y1)/2
    l,t=int(np.floor(cx-side/2)),int(np.floor(cy-side/2))
    r,b=l+side,t+side
    h,w=rgb.shape[:2]
    crop=rgb[max(t,0):min(b,h),max(l,0):min(r,w)]
    if crop.size==0: raise ValueError('Empty crop')
    return cv2.copyMakeBorder(crop,max(0,-t),max(0,b-h),max(0,-l),max(0,r-w),cv2.BORDER_CONSTANT,value=(114,114,114))

def write_yaml(path, names):
    text='train: images/train\nval: images/val\ntest: images/test\nnames:\n'
    text+=''.join(f'  {i}: "{name}"\n' for i,name in enumerate(names))
    path.write_text(text,encoding='utf-8')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',default='dataset_20261223')
    ap.add_argument('--name',required=True)
    ap.add_argument('--smoke',action='store_true')
    a=ap.parse_args()
    if not a.name.isidentifier() or not a.source.isidentifier(): raise ValueError('Simple folder name required')
    source=ROOT/'Capture'/'Image'/a.source
    output=ROOT/'training'/'datasets'/a.name
    output.mkdir(parents=True,exist_ok=False)
    for task,names in [('yolo9',SCANS),('yolo3',COARSE)]:
        for split in SPLITS:
            for kind in ['images','labels']: (output/task/kind/split).mkdir(parents=True)
        write_yaml(output/task/'data.yaml',names)
    for split in SPLITS:
        for scan in SCANS: (output/'classification'/split/scan).mkdir(parents=True)
    report={}
    with (output/'polygon_audit.csv').open('w',newline='',encoding='utf-8') as audit_file:
        audit=csv.writer(audit_file)
        audit.writerow(['split','frame','scan_id','pixels','contours','polygon_vertices','iou','fill_extra_pixels','missing_pixels'])
        for split in SPLITS:
            inp=source/split
            frames=[json.loads(line) for line in (inp/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
            if a.smoke: frames=frames[:15]
            ious=[]; per_scan=collections.Counter(); low=[]; holes=0
            for idx,fr in enumerate(frames):
                st=fr['frame']; rgb_file=inp/'rgb'/f'{st}.png'
                img=decode(rgb_file,cv2.IMREAD_COLOR)
                mask=decode(inp/'mask'/f'{st}.png',cv2.IMREAD_GRAYSCALE)
                height,width=mask.shape
                assert img.shape[:2]==mask.shape
                rows9=[]; rows3=[]
                for value in sorted(int(x) for x in np.unique(mask) if x):
                    fine=value-1; scan=SCANS[fine]; coarse=fine//3
                    binary=(mask==value).astype(np.uint8)
                    poly,rings=bridge_rings(binary)
                    # Verify the exact serialized normalized points, at original image resolution.
                    norm=poly.astype(np.float64)/np.array([width,height])
                    coords=' '.join(f'{v:.8f}' for v in norm.ravel())
                    recon=np.zeros_like(binary)
                    restored=np.rint(np.array([float(x) for x in coords.split()]).reshape(-1,2)*[width,height]).astype(np.int32)
                    cv2.fillPoly(recon,[restored],1)
                    inter=int((recon&binary).sum()); union=int((recon|binary).sum())
                    extra=int((recon&~binary.astype(bool)).sum())
                    missing=int((binary&~recon.astype(bool)).sum())
                    iou=inter/union
                    ious.append(iou); per_scan[scan]+=1; holes+=int(rings>1)
                    audit.writerow([split,st,scan,int(binary.sum()),rings,len(poly),round(iou,6),extra,missing])
                    if iou<.90: low.append({'frame':st,'scan':scan,'iou':iou})
                    rows9.append(f'{fine} {coords}')
                    rows3.append(f'{coarse} {coords}')
                    x,y,w,h=cv2.boundingRect(binary)
                    crop=square_crop(img,(x,y,x+w,y+h))
                    png(output/'classification'/split/scan/f'{st}_{scan}.png',crop)
                assert len(rows9)==len(fr['visible_pixels'])
                for task,rows in [('yolo9',rows9),('yolo3',rows3)]:
                    link_file(rgb_file,output/task/'images'/split/rgb_file.name)
                    (output/task/'labels'/split/f'{st}.txt').write_text('\n'.join(rows)+'\n',encoding='utf-8')
                if (idx+1)%200==0 or idx+1==len(frames): print(split,idx+1,'/',len(frames),flush=True)
            vals=np.array(ious)
            report[split]={'images':len(frames),'instances':sum(per_scan.values()),'scan_counts':dict(sorted(per_scan.items())),'multi_ring_instances':holes,'polygon_iou_mean':float(vals.mean()),'polygon_iou_min':float(vals.min()),'polygon_iou_p01':float(np.quantile(vals,.01)),'polygon_iou_below_0_90':len(low),'low_iou':low[:40]}
            print(split,'mean/min/p01 polygon IoU', report[split]['polygon_iou_mean'], report[split]['polygon_iou_min'], report[split]['polygon_iou_p01'], 'low',len(low),flush=True)
    (output/'export_summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',output,flush=True)

if __name__=='__main__': main()
