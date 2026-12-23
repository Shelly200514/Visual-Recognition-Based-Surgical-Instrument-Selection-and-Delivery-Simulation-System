"""Collect a reproducible small RGB-D/instance-mask pilot, not a final dataset."""
from pathlib import Path
import argparse, json
import mujoco
import numpy as np
import cv2

ROOT=Path(__file__).resolve().parent.parent
XML=ROOT/'models'/'Train scene'/'instruments_train.xml'
IMAGE=ROOT/'Capture'/'Image'
SCANS=['054','058','062','063','071','079','093','095','098']

def save_png(path, image):
    ok, buffer=cv2.imencode('.png',image)
    if not ok: raise RuntimeError(f'Cannot encode {path}')
    path.write_bytes(buffer.tobytes())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--per-class',type=int,default=4)
    parser.add_argument('--mixed',type=int,default=9)
    parser.add_argument('--name',default='pilot_20261223')
    parser.add_argument('--seed',type=int,default=20261223)
    args=parser.parse_args()
    if args.per_class<1 or args.mixed<0 or not args.name.isidentifier():
        raise ValueError('Use positive per-class, nonnegative mixed, simple name')
    out=IMAGE/args.name
    out.mkdir(exist_ok=False)
    for sub in ['rgb','mask','depth','overlay']: (out/sub).mkdir()
    rng=np.random.default_rng(args.seed)
    model=mujoco.MjModel.from_xml_path(str(XML))
    data=mujoco.MjData(model)
    bodies=[model.body(f'tool_{scan}').id for scan in SCANS]
    geoms=[model.geom(f'instrument_{scan}').id for scan in SCANS]
    colors=np.array([[255,80,80],[255,180,30],[180,70,255],[50,210,60],[40,220,220],[70,120,255],[255,90,185],[180,220,80],[240,240,50]], dtype=np.uint8)
    table_id=model.geom('table').id
    schedule=[([i],j) for i in range(9) for j in range(args.per_class)]
    schedule += [([j,(j+3)%9,(j+6)%9],args.per_class) for j in range(args.mixed)]
    records=[]
    with mujoco.Renderer(model,height=480,width=640) as renderer:
        for frame,(active,variant) in enumerate(schedule):
            model.body_pos[bodies]=[1.5,0,0]
            model.body_quat[bodies]=[1,0,0,0]
            poses=[]
            for k,i in enumerate(active):
                # Separate multi-object locations, with modest jitter.
                if len(active)==1:
                    x,y=rng.uniform(-.08,.08,2) if variant else (0.,0.)
                else:
                    x,y=((-0.16,0.12),(0.16,0.12),(0.,-0.12))[k%3]
                    x,y=np.array([x,y])+rng.uniform(-.025,.025,2)
                theta=float(rng.uniform(-np.pi,np.pi)) if variant else 0.
                model.body_pos[bodies[i]]=[x,y,0]
                model.body_quat[bodies[i]]=[np.cos(theta/2),0,0,np.sin(theta/2)]
                poses.append({'scan':SCANS[i], 'position_m':[float(x),float(y),0], 'yaw_rad':theta})
            # Background variations are shared by all classes.
            model.geom_rgba[table_id,:3]=np.clip(np.array([.2,.3,.4])+rng.uniform(-.08,.08,3),.05,.85)
            mujoco.mj_forward(model,data)
            renderer.update_scene(data,camera='top')
            rgb=renderer.render().copy()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data,camera='top')
            seg=renderer.render().copy()
            renderer.disable_segmentation_rendering()
            mask=np.zeros(rgb.shape[:2],dtype=np.uint8)
            counts={}
            for i in active:
                pix=(seg[:,:,0]==geoms[i]) & (seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
                mask[pix]=i+1
                counts[SCANS[i]]=int(pix.sum())
                if counts[SCANS[i]]<25:
                    raise RuntimeError(f'Frame {frame}: {SCANS[i]} has too few visible pixels: {counts}')
            renderer.enable_depth_rendering()
            renderer.update_scene(data,camera='top')
            depth=renderer.render().copy()
            renderer.disable_depth_rendering()
            overlay=rgb.copy()
            for i in active:
                pix=mask==i+1
                overlay[pix]=(0.45*rgb[pix]+0.55*colors[i]).astype(np.uint8)
            stem=f'{frame:05d}'
            save_png(out/'rgb'/f'{stem}.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
            save_png(out/'mask'/f'{stem}.png',mask)
            np.save(out/'depth'/f'{stem}.npy',depth.astype(np.float32))
            save_png(out/'overlay'/f'{stem}.png',cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
            records.append({'frame':stem,'poses':poses,'visible_pixels':counts})
            if frame%9==0: print(f'{frame+1}/{len(schedule)}',flush=True)
    metadata={'seed':args.seed,'width':640,'height':480,'camera':'top','mask_value':{'0':'background',**{str(i+1):scan for i,scan in enumerate(SCANS)}},'labels':{'fine_id':{scan:i for i,scan in enumerate(SCANS)},'coarse_id':{scan:i//3 for i,scan in enumerate(SCANS)}},'note':'Provisional scan IDs, not verified manufacturer model names. Single instance per scan. Pilot only; do not train/evaluate as final dataset.','frames':records}
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(f'Saved {len(records)} RGB-D+mask samples: {out}')

if __name__=='__main__':
    main()

