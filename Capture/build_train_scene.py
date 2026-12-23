"""Generate one MJCF with nine scanned instrument assets, at true scale."""
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MESHES = ROOT / 'models' / 'instruments_3dcosi' / 'mujoco_meshes'
SCENE = ROOT / 'models' / 'Train scene' / 'instruments_train.xml'
DTYPE = np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attribute','<u2')])

def numbers(values):
    return ' '.join(f'{float(v):.9g}' for v in values)

def flat_pose(path):
    # STL vertices are in mm. PCA chooses the longest and thinnest axes.
    raw = np.frombuffer(path.read_bytes(), offset=84, dtype=DTYPE)
    points = np.unique(raw['vertices'].reshape(-1,3),axis=0).astype(float)*0.001
    _, axes = np.linalg.eigh(np.cov(points.T))
    x, z = axes[:,2], axes[:,0]
    y = np.cross(z,x)
    rotation = np.stack([x,y,z])
    aligned = points @ rotation.T
    low, high = aligned.min(axis=0), aligned.max(axis=0)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.ravel())
    # Center XY and put the lowest point 2 mm above the table.
    pos = -(low+high)/2
    pos[2] = 0.012-low[2]
    return numbers(pos), numbers(quat)

def main():
    meshes = sorted(MESHES.glob('*.stl'))
    if len(meshes)!=9:
        raise RuntimeError(f'Expected nine STL meshes, found {len(meshes)}')
    root = ET.Element('mujoco', model='scrubrelay_train')
    ET.SubElement(root,'compiler',angle='degree')
    vis=ET.SubElement(root,'visual')
    ET.SubElement(vis,'global', offwidth='640', offheight='480')
    ET.SubElement(vis,'quality', offsamples='0')
    asset=ET.SubElement(root,'asset')
    world=ET.SubElement(root,'worldbody')
    ET.SubElement(world,'light',pos='0 0 1', dir='0 0 -1', diffuse='0.8 0.8 0.8')
    ET.SubElement(world,'geom',name='table',type='box',size='0.36 0.29 0.01',rgba='0.2 0.3 0.4 1')
    ET.SubElement(world,'camera',name='top',pos='0 0 0.64',fovy='45')
    for i,path in enumerate(meshes):
        scan=path.name[:3]
        ET.SubElement(asset,'mesh',name=f'mesh_{scan}',file=f'../instruments_3dcosi/mujoco_meshes/{path.name}',scale='0.001 0.001 0.001')
        body=ET.SubElement(world,'body',name=f'tool_{scan}',pos=numbers([(i%3-1)*0.22,(i//3-1)*0.16,0]))
        pos,quat=flat_pose(path)
        ET.SubElement(body,'geom',name=f'instrument_{scan}',type='mesh',mesh=f'mesh_{scan}',pos=pos,quat=quat,rgba='0.8 0.8 0.8 1',contype='0',conaffinity='0')
    ET.indent(root,space='    ')
    if SCENE.exists(): raise FileExistsError(SCENE)
    ET.ElementTree(root).write(SCENE, encoding='utf-8',xml_declaration=True)
    print('Created:',SCENE)

if __name__=='__main__':
    main()


