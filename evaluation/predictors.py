"""Inference adapters for the same checkpoints and crop transforms used in training."""
from pathlib import Path
import time
import cv2
import numpy as np
from .metrics import SCANS, Instance, visible_centroid

COARSE=('scalpel','scissors','tweezers')

def ordered_names(names):
    if isinstance(names,dict): return tuple(str(names[i]) for i in range(len(names)))
    return tuple(str(n) for n in names)

class Detector:
    def __init__(self, path, labels, device, imgsz=960, nms_iou=.7, max_det=30):
        from ultralytics import YOLO
        self.path=Path(path)
        if not self.path.is_file(): raise FileNotFoundError(self.path)
        self.model=YOLO(str(self.path))
        if self.model.task!='segment': raise ValueError('YOLO checkpoint must perform instance segmentation')
        if ordered_names(self.model.names)!=tuple(labels):
            raise ValueError(f'Checkpoint class order {self.model.names} != {labels}')
        self.device=device;self.imgsz=imgsz;self.nms_iou=nms_iou;self.max_det=max_det
    def predict(self,bgr,conf):
        r=self.model.predict(source=bgr,device=self.device,imgsz=self.imgsz,conf=conf,
                             iou=self.nms_iou,max_det=self.max_det,retina_masks=True,
                             half=False,save=False,verbose=False)[0]
        if r.boxes is None or len(r.boxes)==0: return []
        if r.masks is None: raise RuntimeError('Returned boxes have no masks')
        masks=r.masks.data.detach().cpu().numpy()>0.5
        if masks.shape[1:]!=bgr.shape[:2] or len(masks)!=len(r.boxes):
            raise RuntimeError(f'Original-size mask/box mismatch: {masks.shape}, {bgr.shape}')
        names=r.boxes.cls.detach().cpu().numpy().astype(int)
        scores=r.boxes.conf.detach().cpu().numpy()
        out=[]
        for m,n,s in zip(masks,names,scores):
            if not m.any(): continue
            out.append(Instance(int(n),m,float(s),float(s)))
        return out

class Classifier:
    def __init__(self,path,model_name,device):
        import torch
        from training.train_classifiers import model_for, transforms_for
        self.path=Path(path)
        if not self.path.is_file(): raise FileNotFoundError(self.path)
        ck=torch.load(self.path,map_location='cpu',weights_only=True)
        if ck['model']!=model_name or tuple(ck['classes'])!=SCANS:
            raise ValueError(f'Classifier checkpoint type/class mismatch: {model_name}')
        self.device=torch.device(device)
        self.model=model_for(model_name,pretrained=False)
        self.model.load_state_dict(ck['state_dict'])
        self.model.to(self.device).eval()
        self.transform=transforms_for(False)
        self.epoch=int(ck['epoch'])
        self.val_accuracy=float(ck['val_accuracy'])
    def logits(self,crops_bgr):
        if not crops_bgr: return np.empty((0,len(SCANS)),dtype=float)
        import torch
        from PIL import Image
        batch=torch.stack([self.transform(Image.fromarray(cv2.cvtColor(c,cv2.COLOR_BGR2RGB))) for c in crops_bgr])
        with torch.inference_mode():
            out=self.model(batch.to(self.device))
        return out.float().detach().cpu().numpy()

def crops_for(bgr,instances):
    from training.export_datasets import square_crop
    out=[]
    for obj in instances:
        x,y,w,h=cv2.boundingRect(obj.mask.astype(np.uint8))
        if not w or not h: raise ValueError('Empty predicted mask')
        out.append(square_crop(bgr,(x,y,x+w,y+h)))
    return out

def hierarchical(pred, logits):
    """Classifier fine prediction is constrained to predicted coarse's three IDs."""
    if logits.shape!=(len(pred),len(SCANS)): raise ValueError('Invalid classifier output shape')
    out=[]
    for p,row in zip(pred,logits):
        coarse=int(p.label)
        if coarse<0 or coarse>=3: raise ValueError('Invalid detected coarse label')
        sub=row[coarse*3:coarse*3+3].astype(float)
        if not np.isfinite(sub).all(): raise ValueError('Non-finite fine logits')
        proba=np.exp(sub-sub.max()); proba/=proba.sum()
        offset=int(np.argmax(proba))
        out.append(Instance(3*coarse+offset,p.mask,p.det_score*float(proba[offset]),p.det_score))
    return out

def classifier_choices(truth,logits):
    """Independent GT-crop audit (unconstrained 9-way, and oracle coarse gate)."""
    if logits.shape!=(len(truth),len(SCANS)): raise ValueError('Invalid crop logits')
    global_labels=np.argmax(logits,axis=1)
    gated=[3*(g.label//3)+int(np.argmax(row[3*(g.label//3):3*(g.label//3)+3])) for g,row in zip(truth,logits)]
    return [{'truth':int(g.label),'prediction':int(p),'oracle_coarse_prediction':int(q)}
            for g,p,q in zip(truth,global_labels,gated)]

class Pipelines:
    """A and common coarse detector; B/C share exactly the same mask objects."""
    def __init__(self,a_weights,coarse_weights,b_weights,c_weights,device,imgsz,nms_iou,max_det):
        import torch
        self.torch_device=torch.device(device)
        self.load_ms={}
        self.a,self.load_ms['A_detector']=self.timed(lambda:Detector(a_weights,SCANS,device,imgsz,nms_iou,max_det))
        self.coarse,self.load_ms['BC_detector']=self.timed(lambda:Detector(coarse_weights,COARSE,device,imgsz,nms_iou,max_det))
        self.b,self.load_ms['B_classifier']=self.timed(lambda:Classifier(b_weights,'resnet18',device))
        self.c,self.load_ms['C_classifier']=self.timed(lambda:Classifier(c_weights,'deit_tiny',device))
    def sync(self):
        import torch
        if self.torch_device.type=='cuda': torch.cuda.synchronize(self.torch_device)
    def timed(self,action):
        self.sync()
        start=time.perf_counter()
        value=action()
        self.sync()
        return value,(time.perf_counter()-start)*1000
    def process(self,bgr,depth,cam,det_conf):
        pa,a_det=self.timed(lambda:self.a.predict(bgr,det_conf))
        xyz_a,a_xyz=self.timed(lambda:[visible_centroid(p.mask,depth,cam) for p in pa])
        pc,bc_det=self.timed(lambda:self.coarse.predict(bgr,det_conf))
        crop,bc_crop=self.timed(lambda:crops_for(bgr,pc))
        xyz_bc,bc_xyz=self.timed(lambda:[visible_centroid(p.mask,depth,cam) for p in pc])
        pb,b_cls=self.timed(lambda:hierarchical(pc,self.b.logits(crop)))
        pd,c_cls=self.timed(lambda:hierarchical(pc,self.c.logits(crop)))
        timings={'A':{'detector_ms':a_det,'crop_ms':0.,'classifier_ms':0.,'xyz_ms':a_xyz,'pipeline_ms':a_det+a_xyz,'objects':len(pa)},
                 'B':{'detector_ms':bc_det,'crop_ms':bc_crop,'classifier_ms':b_cls,'xyz_ms':bc_xyz,'pipeline_ms':bc_det+bc_crop+b_cls+bc_xyz,'objects':len(pb)},
                 'C':{'detector_ms':bc_det,'crop_ms':bc_crop,'classifier_ms':c_cls,'xyz_ms':bc_xyz,'pipeline_ms':bc_det+bc_crop+c_cls+bc_xyz,'objects':len(pd)}}
        return {'A':pa,'B':pb,'C':pd},{'A':xyz_a,'B':xyz_bc,'C':xyz_bc},timings
    def crop_audit(self,bgr,truth):
        crops=crops_for(bgr,truth)
        return {'B':classifier_choices(truth,self.b.logits(crops)),
                'C':classifier_choices(truth,self.c.logits(crops))}

