"""ScrubRelay: reproducible, stratified RGB-D and instance-mask capture."""
from pathlib import Path
import argparse, collections, hashlib, json, math, xml.etree.ElementTree as ET
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'models' / 'Train scene' / 'instruments_train.xml'
SCENE = BASE.with_name('instruments_dataset.xml')
OUT = ROOT / 'Capture' / 'Image'
SCANS = ['054','058','062','063','071','079','093','095','098']
WIDTH, HEIGHT = 960, 720
SPLITS = {'train':[420,840,630,210], 'val':[90,180,135,45], 'test':[90,180,135,45]}
MODES = ['single','multi','dense','complex']
COLORS = np.array([[255,80,80],[255,180,30],[180,70,255],[50,210,60],[40,220,220],[70,120,255],[255,90,185],[180,220,80],[240,240,50]],dtype=np.uint8)

def setup_scene():
    # Preserve the pilot scene. Formal scene differs in framebuffer and materials.
    if SCENE.exists():
        return
    tree=ET.parse(BASE)
    root=tree.getroot()
    root.set('model','scrubrelay_dataset')
    vis=root.find('visual')
    vis.find('global').set('offwidth',str(WIDTH))
    vis.find('global').set('offheight',str(HEIGHT))
    vis.find('quality').set('offsamples','0')
    ET.SubElement(vis,'headlight',ambient='0.20 0.20 0.20',diffuse='0.20 0.20 0.20',specular='0.08 0.08 0.08')
    asset=root.find('asset')
    for name,spec,shine in [('matte',.08,.1),('satin',.28,.3),('smooth',.45,.55)]:
        ET.SubElement(asset,'material',name='table_'+name,rgba='.25 .3 .35 1',specular=str(spec),shininess=str(shine))
    table=root.find(".//geom[@name='table']")
    table.set('size','0.43 0.35 0.01')
    table.set('material','table_matte')
    ET.indent(root,space='    ')
    tree.write(SCENE,encoding='utf-8',xml_declaration=True)

def write_png(path, arr):
    ok, buf=cv2.imencode('.png',arr)
    if not ok: raise RuntimeError('PNG encode failed')
    path.write_bytes(buf.tobytes())

def look_at(position,target):
    z=position-target
    z=z/np.linalg.norm(z)
    x=np.cross(np.array([0.,1.,0.]),z)
    x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    q=np.zeros(4)
    mujoco.mju_mat2Quat(q,np.column_stack([x,y,z]).ravel())
    return q

def frame_schedule(split,seed,smoke):
    rng=np.random.default_rng(seed)
    plan=[]
    for mode,num in zip(MODES, SPLITS[split]):
        for _ in range(4 if smoke else num): plan.append(mode)
    rng.shuffle(plan)
    return plan

def pick_count(mode,rng):
    low,high={'single':(1,1),'multi':(2,3),'dense':(4,6),'complex':(7,9)}[mode]
    return int(rng.integers(low,high+1))

def choose_tools(k, counts, rng):
    # Select underrepresented scans first; random tie-breaking.
    return list(np.argsort(counts+rng.random(9))[:k])

def randomize(model, data, rng, mode, active, bodies, geoms, table, cam, materials):
    n=len(active)
    model.body_pos[bodies]=[1.7,0,0]
    model.body_quat[bodies]=[1,0,0,0]
    h0,h1={'single':(.36,.65),'multi':(.52,.72),'dense':(.63,.79),'complex':(.71,.84)}[mode]
    cam_z=float(rng.uniform(h0,h1))
    pos=np.array([rng.uniform(-.055,.055),rng.uniform(-.055,.055),cam_z])
    q=look_at(pos,np.zeros(3))
    fov=float(rng.uniform(43,51))
    model.cam_pos[cam]=pos; model.cam_quat[cam]=q; model.cam_fovy[cam]=fov
    material=int(rng.choice(materials))
    model.geom_matid[table]=material
    base=rng.choice(np.array([[.20,.30,.38],[.22,.42,.40],[.42,.43,.40],[.27,.30,.29],[.52,.53,.55]]))
    model.geom_rgba[table,:3]=np.clip(base+rng.uniform(-.05,.05,3),.08,.7)
    model.geom_rgba[geoms,:3]=rng.uniform(.54,.76) # same appearance range regardless of class
    light_pos=np.array([rng.uniform(-.45,.45),rng.uniform(-.4,.4),rng.uniform(.65,1.15)])
    model.light_pos[0]=light_pos
    model.light_dir[0]=-light_pos/np.linalg.norm(light_pos)
    model.light_diffuse[0]=rng.uniform(.32,.68)
    model.light_ambient[0]=rng.uniform(.12,.30)
    model.light_specular[0]=rng.uniform(.03,.16)
    # Each instrument uses the same position distribution; no class-specific slots.
    if n==1:
        points=np.array([[rng.uniform(-.075,.075),rng.uniform(-.055,.055)]])
    else:
        grid=np.array([(x,y) for y in (-.15,0,.15) for x in (-.20,0,.20)])
        points=grid[rng.choice(9,n,replace=False)] + rng.uniform(-.025,.025,(n,2))
    # Controlled near-overlap, higher layer by ~18mm. Pure visual simulation, not contact physics.
    overlap=n>1 and rng.random()<{'single':0,'multi':.20,'dense':.35,'complex':.55}[mode]
    if overlap:
        points[-1]=points[0]+rng.uniform(-.08,.08,2)
    poses=[]
    for j,i in enumerate(active):
        theta=float(rng.uniform(-math.pi,math.pi))
        x,y=points[j]
        lift=.018 if overlap and j==n-1 else 0.
        model.body_pos[bodies[i]]=[x,y,lift]
        model.body_quat[bodies[i]]=[math.cos(theta/2),0,0,math.sin(theta/2)]
        poses.append({'scan':SCANS[i],'fine_class':int(i),'coarse_class':int(i//3),'body_pos_m':[float(x),float(y),lift],'body_quat_wxyz':[float(math.cos(theta/2)),0,0,float(math.sin(theta/2))]})
    mujoco.mj_forward(model,data)
    fy=HEIGHT/(2*math.tan(math.radians(fov)/2))
    info={'camera':{'position_m':pos.tolist(),'quat_wxyz':q.tolist(),'fovy_deg':fov,'intrinsics':{'fx':fy,'fy':fy,'cx':(WIDTH-1)/2,'cy':(HEIGHT-1)/2}},'table':{'rgb':model.geom_rgba[table,:3].tolist(),'material':mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_MATERIAL,material)},'light':{'position_m':light_pos.tolist(),'diffuse':model.light_diffuse[0].tolist(),'ambient':model.light_ambient[0].tolist()},'overlap_requested':bool(overlap),'poses':poses}
    return info

def get_mask(renderer,data,geoms,active):
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data,camera='top')
    seg=renderer.render().copy()
    renderer.disable_segmentation_rendering()
    mask=np.zeros((HEIGHT,WIDTH),np.uint8)
    counts={}
    for i in active:
        pix=(seg[:,:,0]==geoms[i]) & (seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
        mask[pix]=i+1
        area=int(pix.sum())
        counts[SCANS[i]]=area
        if area<70: return None,None
    if mask[0,:].any() or mask[-1,:].any() or mask[:,0].any() or mask[:,-1].any():
        return None,None
    return mask,counts

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument('--name',required=True)
    arg.add_argument('--seed',type=int,default=20261224)
    arg.add_argument('--smoke',action='store_true')
    a=arg.parse_args()
    if not a.name.isidentifier(): raise ValueError('Use a simple output folder name')
    setup_scene()
    output=OUT/a.name
    output.mkdir(parents=True,exist_ok=False)
    model=mujoco.MjModel.from_xml_path(str(SCENE))
    data=mujoco.MjData(model)
    assert model.vis.quality.offsamples==0
    bodies=[model.body('tool_'+s).id for s in SCANS]
    geoms=[model.geom('instrument_'+s).id for s in SCANS]
    table=model.geom('table').id; cam=model.camera('top').id
    materials=[model.material('table_'+s).id for s in ['matte','satin','smooth']]
    # Static metadata plus per-frame records, flushed as we go.
    config={'seed':a.seed,'width':WIDTH,'height':HEIGHT,'scene_file':SCENE.name,'scene_sha256':hashlib.sha256(SCENE.read_bytes()).hexdigest(),'classes':[{'fine_id':i,'coarse_id':i//3,'scan':s,'mask_value':i+1} for i,s in enumerate(SCANS)],'background_mask_value':0,'depth':'camera optical-axis meters, float32 npy','split_plan':SPLITS if not a.smoke else {'train':[4,4,4,4]},'scope':'synthetic scan-ID recognition, not clinical validation; one exemplar per subtype, not unseen-instrument generalization','rendering':'static mesh; optional raised overlapping visual instruments, no physical contact simulation'}
    (output/'dataset_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    splits=['train'] if a.smoke else ['train','val','test']
    report={}
    with mujoco.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        for si,split in enumerate(splits):
            folder=output/split
            for sub in ['rgb','mask','depth','overlay']: (folder/sub).mkdir(parents=True)
            rng=np.random.default_rng(a.seed+10007*si)
            plan=frame_schedule(split,a.seed+30011*si,a.smoke)
            counts=np.zeros(9,dtype=int)
            scenarios=collections.Counter()
            overlaps=collections.Counter()
            retries=0
            seen_preview=collections.Counter()
            with (folder/'frames.jsonl').open('w',encoding='utf-8') as records:
                for idx,mode in enumerate(plan):
                    active=choose_tools(pick_count(mode,rng),counts,rng)
                    for attempt in range(120):
                        info=randomize(model,data,rng,mode,active,bodies,geoms,table,cam,materials)
                        mask,pixels=get_mask(renderer,data,geoms,active)
                        if mask is not None: break
                        retries+=1
                    else: raise RuntimeError(f'Cannot create visible scene {split}/{idx}: {mode}')
                    renderer.update_scene(data,camera='top')
                    rgb=renderer.render().copy()
                    renderer.enable_depth_rendering()
                    renderer.update_scene(data,camera='top')
                    depth=renderer.render().copy().astype(np.float32)
                    renderer.disable_depth_rendering()
                    if not np.isfinite(depth[mask>0]).all() or depth[mask>0].min()<=0:
                        raise RuntimeError('Invalid foreground depth')
                    stem=f'{idx:06d}'
                    write_png(folder/'rgb'/f'{stem}.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                    write_png(folder/'mask'/f'{stem}.png',mask)
                    np.save(folder/'depth'/f'{stem}.npy',depth,allow_pickle=False)
                    if seen_preview[mode]<8:
                        overlay=rgb.copy()
                        for i in active:
                            pix=mask==i+1
                            overlay[pix]=(0.45*rgb[pix]+0.55*COLORS[i]).astype(np.uint8)
                        write_png(folder/'overlay'/f'{stem}_{mode}.png',cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
                        seen_preview[mode]+=1
                    counts[active]+=1
                    scenarios[mode]+=1
                    if info['overlap_requested']: overlaps[mode]+=1
                    info.update({'frame':stem,'mode':mode,'visible_pixels':pixels,'foreground_depth_range_m':[float(depth[mask>0].min()),float(depth[mask>0].max())]})
                    records.write(json.dumps(info,separators=(',',':'))+'\n')
                    records.flush()
                    if (idx+1)%50==0 or idx+1==len(plan): print(f'{split} {idx+1}/{len(plan)} accepted; {retries} rejected layouts',flush=True)
            report[split]={'images':len(plan),'modes':dict(scenarios),'instances_by_scan':dict(zip(SCANS,map(int,counts))),'overlap_requested':dict(overlaps),'rejected_layouts':retries}
            (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('COMPLETE',output,flush=True)

if __name__=='__main__':
    main()

