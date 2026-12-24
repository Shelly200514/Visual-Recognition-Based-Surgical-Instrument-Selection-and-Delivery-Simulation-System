"""Train pretrained ResNet18 or DeiT-Tiny on the same nine-class crop dataset."""
from pathlib import Path
import argparse
import json
import os
import random
import time

ROOT=Path(__file__).resolve().parent
PRE=ROOT/"pretrained"
RUNS=ROOT/"runs"
# Set cache before importing huggingface_hub via timm.
os.environ.setdefault("HF_HOME", str(PRE/"huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import timm

SCANS=["054","058","062","063","071","079","093","095","098"]
MEAN=(.485,.456,.406)
STD=(.229,.224,.225)


def model_for(name, pretrained=True):
    if name=="resnet18":
        m=models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc=nn.Linear(m.fc.in_features,len(SCANS))
        return m
    if name=="deit_tiny":
        return timm.create_model("deit_tiny_patch16_224.fb_in1k", pretrained=pretrained, num_classes=len(SCANS))
    raise ValueError(name)


def transforms_for(train=False):
    ops=[transforms.Resize((224,224),antialias=True)]
    if train:
        ops.extend([transforms.RandomHorizontalFlip(),
                    transforms.RandomRotation(8,fill=114),
                    transforms.ColorJitter(brightness=.15,contrast=.15,saturation=.10)])
    ops.extend([transforms.ToTensor(),transforms.Normalize(MEAN,STD)])
    return transforms.Compose(ops)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    train=optimizer is not None
    model.train(train)
    loss_sum=correct=total=0
    with torch.set_grad_enabled(train):
        for images,labels in loader:
            images,labels=images.to(device,non_blocking=True),labels.to(device,non_blocking=True)
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda",enabled=True,dtype=torch.float16):
                outputs=model(images)
                loss=criterion(outputs,labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite classifier loss")
            if train:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            n=labels.shape[0]
            loss_sum+=float(loss.detach())*n
            correct+=int((outputs.argmax(1)==labels).sum().item())
            total+=n
    return loss_sum/total,correct/total


def atomic_json(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2),encoding="utf-8")
    os.replace(tmp,path)


def atomic_checkpoint(path, data):
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(data,tmp)
    os.replace(tmp,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",required=True,choices=["resnet18","deit_tiny"])
    p.add_argument("--dataset",default="prepared_20261223")
    p.add_argument("--name",required=True)
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--patience",type=int,default=8)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable")
    if not a.name.isidentifier() or not a.dataset.isidentifier():
        raise ValueError("Use simple names")
    PRE.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    torch.hub.set_dir(str(PRE/"torch"))
    random.seed(20261224)
    np.random.seed(20261224)
    torch.manual_seed(20261224)
    torch.cuda.manual_seed_all(20261224)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda:0")
    root=ROOT/"datasets"/a.dataset/"classification"
    train_ds=datasets.ImageFolder(root/"train",transform=transforms_for(True))
    val_ds=datasets.ImageFolder(root/"val",transform=transforms_for(False))
    if train_ds.classes!=SCANS or val_ds.classes!=SCANS:
        raise ValueError("Train/validation crop classes do not match the frozen scan IDs")
    gen=torch.Generator().manual_seed(20261224)
    kwargs={"batch_size":a.batch,"num_workers":a.workers,"pin_memory":True,
            "persistent_workers":a.workers>0}
    train_loader=DataLoader(train_ds,shuffle=True,generator=gen,**kwargs)
    val_loader=DataLoader(val_ds,shuffle=False,**kwargs)
    run=RUNS/a.name
    config={"model":a.model,"dataset":a.dataset,"epochs":a.epochs,"batch":a.batch,
            "patience":a.patience,"image_size":224,"train_count":len(train_ds),
            "val_count":len(val_ds),"classes":SCANS,"optimizer":"AdamW",
            "learning_rate":3e-4,"weight_decay":.01,
            "torch":str(torch.__version__),"cuda":torch.version.cuda}
    if not a.resume:
        run.mkdir(exist_ok=False)
        atomic_json(run/"config.json",config)
    else:
        if json.loads((run/"config.json").read_text(encoding="utf-8")) != config:
            raise ValueError("Resume configuration differs from initial training")
    model=model_for(a.model,not a.resume).to(device)
    criterion=nn.CrossEntropyLoss()
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=a.epochs)
    scaler=torch.amp.GradScaler("cuda")
    start,best,plateau,history=0,-1.,0,[]
    if a.resume:
        ck=torch.load(run/"last.pt",map_location=device,weights_only=True)
        if ck["model"]!=a.model or ck["classes"]!=SCANS:
            raise ValueError("Checkpoint model/classes mismatch")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        start,best,plateau,history=ck["epoch"],ck["best_val"],ck["plateau"],ck["history"]
        # Preserve parent-process random state; persistent worker augmentations may
        # differ after a resumed run, so resume is not claimed bit-for-bit identical.
        torch.set_rng_state(ck["torch_rng"].cpu())
        torch.cuda.set_rng_state(ck["cuda_rng"].cpu())
        gen.set_state(ck["loader_rng"].cpu())
    for epoch in range(start,a.epochs):
        if plateau>=a.patience:
            break
        t=time.perf_counter()
        tl,ta=run_epoch(model,train_loader,criterion,device,opt,scaler)
        vl,va=run_epoch(model,val_loader,criterion,device)
        scheduler.step()
        rec={"epoch":epoch+1,"train_loss":tl,"train_accuracy":ta,
             "val_loss":vl,"val_accuracy":va,"seconds":time.perf_counter()-t}
        history.append(rec)
        improved=va>best+1e-6
        if improved:
            best,plateau=va,0
        else:
            plateau+=1
        minimal={"model":a.model,"classes":SCANS,"state_dict":model.state_dict(),
                 "epoch":epoch+1,"val_accuracy":va}
        if improved:
            atomic_checkpoint(run/"best.pt",minimal)
        atomic_checkpoint(run/"last.pt",{**minimal,"optimizer":opt.state_dict(),
            "scheduler":scheduler.state_dict(),"scaler":scaler.state_dict(),
            "best_val":best,"plateau":plateau,"history":history,
            "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(),
            "loader_rng":gen.get_state()})
        atomic_json(run/"history.json",history)
        print(json.dumps(rec),flush=True)
    if not (run/"best.pt").is_file() or not history:
        raise RuntimeError("Best checkpoint or training history missing")
    atomic_json(run/"scrubrelay_run.json",{"status":"complete","model":a.model,
        "dataset":a.dataset,"epochs_trained":len(history),"best_val_accuracy":best,
        "best_epoch":max(history,key=lambda r:r["val_accuracy"])["epoch"],
        "resumed":a.resume,"config":config})
    print("COMPLETE",a.model,"best validation accuracy",best,flush=True)


if __name__=="__main__":
    main()

