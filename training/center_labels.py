"""Generate YOLO pixel-center labels without modifying the original export. No training or test-set scoring."""
import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "training" / "datasets"
SCANS = ["054", "058", "062", "063", "071", "079", "093", "095", "098"]
SPLITS = ["train", "val", "test"]


def shape(p):
    with p.open("rb") as f:
        header = f.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise ValueError(f"Not a PNG: {p}")
    return struct.unpack(">II", header[16:24])


def centered(line, wh):
    words = line.split()
    cls = int(words[0])
    pts = np.array(words[1:], np.float64).reshape(-1, 2)
    pix = pts * wh
    orig = np.rint(pix)
    if len(pts) < 3 or np.max(np.abs(pix-orig)) > .001 or np.any(orig < 0) or np.any(orig >= wh):
        raise ValueError("Only unshifted valid native integer-pixel contour vertices are supported")
    return cls, ((orig + .5) / wh)


def build(src, dst, raw):
    # Fail closed: never resume a partial export or mutate an existing dataset.
    stage = dst.with_name(dst.name + "_building")
    if dst.exists() or stage.exists():
        raise FileExistsError(f"Output/staging directory already exists: {dst} / {stage}")
    stage.mkdir()
    manifest = {"original": src.name, "derived": dst.name, "raw": raw.name,
                "coordinates": "((x+0.5)/width, (y+0.5)/height), original raw integer pixel indices",
                "geometry_checks": "per-image dimensions, native integer indices, persisted fine/coarse equivalence, exact row-to-class mapping",
                "frames": {}, "instances": {}, "labels_sha256": {}, "hardlinks": 0, "copies": 0}
    def link(p, q):
        q.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p,q)
            manifest["hardlinks"] += 1
        except OSError:
            shutil.copy2(p,q)
            manifest["copies"] += 1
    for task in ("yolo3","yolo9"):
        shutil.copytree(src/task,stage/task,ignore=lambda d, names: names if Path(d).name in ("images","labels") else [n for n in names if n.endswith((".cache",".npy"))])
    for split in SPLITS:
        lk=lambda t: src/t/"labels"/split
        im=lambda t: src/t/"images"/split
        names=sorted(p.stem for p in lk("yolo9").glob("*.txt"))
        if not names or any({p.stem for p in d.glob(ext)} != set(names) for d,ext in [(lk("yolo3"),"*.txt"),(im("yolo9"),"*.png"),(im("yolo3"),"*.png")]):
            raise ValueError(f"split manifest mismatch: {split}")
        digest=hashlib.sha256(); count=0
        for task in ("yolo9","yolo3"):
            (stage/task/"labels"/split).mkdir(parents=True)
        for stem in names:
            key=stem+".txt"; wh=np.array(shape(im("yolo9")/(stem+".png")))
            fine=(lk("yolo9")/key).read_text().splitlines(); coarse=(lk("yolo3")/key).read_text().splitlines()
            if len(fine)!=len(coarse): raise ValueError(key)
            write={"yolo9":[],"yolo3":[]}
            for row9,row3 in zip(fine,coarse):
                c,xy=centered(row9,wh)
                sc,coords=row3.split(maxsplit=1)
                if not(0<=c<9) or int(sc)!=c//3 or coords!=row9.split(maxsplit=1)[1]: raise ValueError(f"Hierarchy/geometry disagreement: {key}")
                text=" ".join(f"{v:.8f}" for v in xy.ravel())
                parsed=np.fromstring(text,sep=" ").reshape(-1,2)
                if np.max(np.abs((parsed-xy)*wh))>.00002: raise ValueError("serialization precision")
                write["yolo9"].append(f"{c} {text}");write["yolo3"].append(f"{c//3} {text}")
                count+=1
            for t in write:
                f=stage/t/"labels"/split/key; f.write_bytes(("\n".join(write[t])+"\n").encode())
                read=f.read_text().splitlines()
                if read!=write[t]: raise ValueError(f)
                digest.update(f"{t}/{split}/{key}\n".encode());digest.update(f.read_bytes())
                link(im(t)/(stem+".png"),stage/t/"images"/split/(stem+".png"))
        manifest["frames"][split]=len(names);manifest["instances"][split]=count;manifest["labels_sha256"][split]=digest.hexdigest()
        print(split,len(names),count,flush=True)
    for p in (src/"classification").rglob("*.png"): link(p,stage/p.relative_to(src))
    if sum(1 for _ in (stage/"classification").rglob("*.png"))!=sum(manifest["instances"].values()): raise ValueError("crop count")
    (stage/"centered_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    # Windows indexers may temporarily hold a handle to the populated directory.
    import time
    for attempt in range(8):
        try:
            stage.rename(dst)
            break
        except PermissionError:
            if attempt == 7:
                raise PermissionError(f"Build verified in {stage}; after file handles close, rename it to {dst} without overwriting anything")
            time.sleep(1.5)
    print("COMPLETE",dst,flush=True)


def audit(src,raw,split,stride,affine):
    # Touch train/val only. Never read test masks or tune against a held-out test set.
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    os.environ["YOLO_AUTOINSTALL"]="false"
    os.environ["YOLO_CONFIG_DIR"]=str(ROOT/"training/pretrained/ultralytics_config")
    from types import SimpleNamespace
    from collections import defaultdict
    import cv2, torch, ultralytics
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.augment import Format, LetterBox, RandomPerspective, RandomFlip
    from ultralytics.utils.ops import segments2boxes
    torch.set_num_threads(1);cv2.setNumThreads(1)
    ds=SimpleNamespace(use_obb=False,use_segments=True,format_class=Format)
    files=sorted((src/"yolo9"/"labels"/split).glob("*.txt"))[::stride]
    if not files:raise ValueError("No labels")
    acc=defaultdict(list)
    aff=RandomPerspective(degrees=10,translate=.05,scale=.20)
    for seq,p in enumerate(files):
        mask=cv2.imdecode(np.frombuffer((raw/split/"mask"/(p.stem+".png")).read_bytes(),np.uint8),0);h,w=mask.shape
        assert (h,w)==(720,960)
        lines=p.read_text().splitlines()
        for shift in (False,True):
            seg=[];classes=[]
            for row in lines:
                c,xy=centered(row,np.array([w,h]))
                seg.append((xy if shift else np.fromstring(row.split(maxsplit=1)[1],sep=" ").reshape(-1,2)).astype(np.float32));classes.append(c)
            for ratio in (1,2):
                lab={"segments":seg.copy(),"bboxes":segments2boxes(seg),"cls":np.array(classes,np.float32)[:,None],
                     "bbox_format":"xywh","normalized":True,"img":np.zeros((h,w,3),np.uint8)}
                lab=LetterBox(new_shape=(960,960),scaleup=False)(YOLODataset.update_labels_info(ds,lab))
                gold=cv2.copyMakeBorder(mask,120,120,0,0,cv2.BORDER_CONSTANT,value=0)
                if affine:
                    random.seed(1974+seq)
                    params=aff.get_params(lab)
                    lab=aff.apply_image(lab,params);lab=aff.apply_instances(lab,params)
                    gold=cv2.warpAffine(gold,params["M"][:2],(960,960),flags=cv2.INTER_NEAREST)
                    if seq%2:
                        lab=RandomFlip(p=1.,direction="horizontal")(lab);gold=cv2.flip(gold,1)
                out=Format(return_mask=True,mask_ratio=ratio,mask_overlap=True)(lab); mp=out["masks"][0].numpy()
                for i,c in enumerate(out["cls"].numpy().ravel().astype(int)):
                    pred=mp==i+1; orig=gold==c+1
                    gt=cv2.resize(orig.astype(np.uint8),(960//ratio,960//ratio)).astype(bool)
                    res=cv2.resize(pred.astype(np.uint8),(960,960),interpolation=cv2.INTER_NEAREST).astype(bool)
                    a=((gt&pred).sum()/max(1,(gt|pred).sum()),(res&orig).sum()/max(1,(res|orig).sum()))
                    acc[shift,ratio].append(a)
    for k,v in acc.items():
        x=np.array(v);print("offset",k[0],"ratio",k[1],"frames",len(files),"n",len(x),"grid_mean",x[:,0].mean(),"grid_p05",np.quantile(x[:,0],.05),"native_mean",x[:,1].mean())
    print("library",ultralytics.__version__,"affine+alternate_flip",affine)
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["build","audit"])
    p.add_argument("--source",default="prepared_20261223")
    p.add_argument("--dest",default="prepared_centered_20261223")
    p.add_argument("--raw",default="dataset_20261223")
    p.add_argument("--split",choices=["train","val"],default="train")
    p.add_argument("--stride",type=int,default=90)
    p.add_argument("--affine",action="store_true")
    a=p.parse_args()
    if not all(x.isidentifier() for x in (a.source,a.dest,a.raw)) or a.stride<=0: p.error("Expected simple local directory names and positive stride")
    raw=ROOT/"Capture/Image"/a.raw
    if a.action=="build":build(DATA/a.source,DATA/a.dest,raw)
    else:audit(DATA/a.source,raw,a.split,a.stride,a.affine)


