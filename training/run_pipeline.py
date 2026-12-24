"""Run the four ScrubRelay vision models sequentially with persistent logs/checkpoints."""
from pathlib import Path
import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
import msvcrt
import psutil

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/"runs"
LOGS=RUNS/"pipeline_logs"
STATUS=RUNS/"pipeline_status.json"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def put_status(data):
    options=data["args"]
    key=f'{data["phase"]}{options.get("tag","")}_{options.get("only","all")}'
    payload=json.dumps(data,indent=2)
    for target in (STATUS, RUNS/f"pipeline_status_{key}.json"):
        tmp=target.with_suffix(".json.tmp")
        tmp.write_text(payload,encoding="utf-8")
        os.replace(tmp,target)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_for(phase, yolo_epochs, cls_epochs, yolo_batch, cls_batch, imgsz, workers, mask_ratio=2, tag="", dataset=None, mosaic=None):
    ds=dataset or ("export_smoke_20261223" if phase=="smoke" else "prepared_centered_20261223")
    prefix="smoke" if phase=="smoke" else "exp"
    mosaic=(.25 if phase=="smoke" else 0.) if mosaic is None else mosaic
    out=[]
    for task in ("yolo9","yolo3"):
        name=f"{prefix}_{task}{tag}"
        out.append((name, "train_yolo.py", ["--task",task,"--dataset",ds,"--name",name,
            "--epochs",str(1 if phase=="smoke" else yolo_epochs),"--batch",str(yolo_batch),
            "--imgsz",str(imgsz),"--workers",str(workers),"--mask-ratio",str(mask_ratio),"--mosaic",str(mosaic)], "weights/last.pt","weights/best.pt"))
    for model in ("resnet18","deit_tiny"):
        name=f"{prefix}_{model}{tag}"
        out.append((name,"train_classifiers.py", ["--model",model,"--dataset",ds,"--name",name,
            "--epochs",str(1 if phase=="smoke" else cls_epochs),"--batch",str(cls_batch),
            "--workers",str(workers)], "last.pt","best.pt"))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=["smoke","formal"],required=True)
    p.add_argument("--dataset",help="Override frozen dataset directory name (relative to training/datasets)")
    p.add_argument("--yolo-epochs",type=int,default=50)
    p.add_argument("--cls-epochs",type=int,default=30)
    p.add_argument("--yolo-batch",type=int,default=2)
    p.add_argument("--cls-batch",type=int,default=32)
    p.add_argument("--imgsz",type=int,default=960)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--mask-ratio",type=int,choices=[1,2,4],default=2)
    p.add_argument("--mosaic",type=float,default=None,help="Explicit common mosaic probability (formal default 0)")
    p.add_argument("--tag",default="",help="Optional suffix for an intentional new run, e.g. _retry")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--only",choices=["all","yolo","classifiers"],default="all")
    args=p.parse_args()
    if args.dataset and not args.dataset.isidentifier(): raise ValueError("Simple dataset directory name required")
    if args.tag and not ("x"+args.tag).isidentifier():
        raise ValueError("Tag must be a simple suffix")
    RUNS.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    # Windows file lock automatically released if this process exits.
    lock=RUNS/"pipeline.lock"
    with lock.open("a+b") as mutex:
        mutex.seek(0)
        if mutex.read(1)==b"":
            mutex.write(b"0"); mutex.flush()
        mutex.seek(0)
        try:
            msvcrt.locking(mutex.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            raise SystemExit("An existing pipeline process holds the GPU lock; refusing duplicate run")
        try:
            run(args)
        finally:
            mutex.seek(0)
            msvcrt.locking(mutex.fileno(),msvcrt.LK_UNLCK,1)


def run(args):
    jobs=plan_for(args.phase,args.yolo_epochs,args.cls_epochs,
                  args.yolo_batch,args.cls_batch,args.imgsz,args.workers,args.mask_ratio,args.tag,args.dataset,args.mosaic)
    if args.only!="all": jobs=jobs[:2] if args.only=="yolo" else jobs[2:]
    if STATUS.exists():
        old=read_json(STATUS)
        stage=old.get("stages",{}).get(old.get("active_stage"),{})
        # Manager normally owns the lock. If it was unexpectedly killed, refuse
        # while its recorded training child is still alive rather than duplicate GPU work.
        if old.get("state")=="running" and stage.get("child_pid"):
            try:
                proc=psutil.Process(stage["child_pid"])
                if proc.is_running() and any("train_yolo.py" in x or "train_classifiers.py" in x for x in proc.cmdline()):
                    raise RuntimeError("Recorded prior training child is still active; not launching another GPU job")
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
    status={"phase":args.phase,"state":"running","started":now(),
            "pid":os.getpid(),"args":vars(args),"stages":{}}
    put_status(status)
    env=os.environ.copy()
    env.update({"PYTHONUTF8":"1","PYTHONUNBUFFERED":"1","WANDB_MODE":"disabled"})
    for name,script,params,last,best in jobs:
        directory=RUNS/name
        done=directory/"scrubrelay_run.json"
        logfile=LOGS/(name+".log")
        st={"state":"running","started":now(),"log":str(logfile.relative_to(ROOT))}
        status["stages"][name]=st
        status["active_stage"]=name
        put_status(status)
        if done.exists() and (directory/best).is_file():
            if read_json(done).get("status")!="complete":
                raise RuntimeError(f"Unexpected marker {done}")
            st.update({"state":"complete","skipped":True,"finished":now()})
            put_status(status)
            continue
        if directory.exists():
            if args.resume and (directory/last).is_file():
                params=params+["--resume"]
            else:
                st.update({"state":"blocked","reason":"Existing stage without usable resume checkpoint; preserve artifacts and choose a new tag",
                           "finished":now()})
                status["state"]="blocked"
                put_status(status)
                return 2
        cmd=[sys.executable,str(ROOT/script),*params]
        print("START",name,flush=True)
        with logfile.open("a",encoding="utf-8") as log:
            log.write("\n=== "+now()+" ===\n"+" ".join(cmd)+"\n")
            log.flush()
            process=subprocess.Popen(cmd,cwd=str(ROOT),env=env,stdout=log,stderr=subprocess.STDOUT)
            st["child_pid"]=process.pid
            put_status(status)
            rc=process.wait()
        st["returncode"]=rc
        st["finished"]=now()
        if rc or not done.is_file() or not (directory/best).is_file():
            st["state"]="failed"
            status["state"]="failed"
            put_status(status)
            print("FAILED",name,"exit",rc,"; see",logfile,flush=True)
            return rc or 1
        st["state"]="complete"
        put_status(status)
        print("DONE",name,flush=True)
    status.update({"state":"complete","finished":now(),"active_stage":None})
    put_status(status)
    print("COMPLETE",args.phase,flush=True)
    return 0


if __name__=="__main__":
    sys.exit(main())

