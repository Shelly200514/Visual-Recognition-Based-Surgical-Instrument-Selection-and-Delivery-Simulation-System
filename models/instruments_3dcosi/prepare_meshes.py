"""Prepare render-only MuJoCo meshes from the locally downloaded 3D-COSI scans.
Original scans are retained unchanged. Source units: millimetres; scale in MJCF: 0.001.
Run using the existing course virtual environment (no changes to its packages).
"""
from pathlib import Path
import sys, struct, json
import numpy as np
import mujoco
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '_mesh_tools'))
import fast_simplification
OUT = ROOT / 'mujoco_meshes'
OUT.mkdir(exist_ok=True)
FACE_TARGET = 80000
DTYPE = np.dtype([('normal','<f4',(3,)), ('vertices','<f4',(3,3)), ('attribute','<u2')])

def prepare(path):
    raw = path.read_bytes()
    n = struct.unpack_from('<I', raw, 80)[0]
    if len(raw) != 84 + n*50:
        raise ValueError('Invalid or non-binary STL: ' + path.name)
    arr = np.frombuffer(raw, dtype=DTYPE, count=n, offset=84)
    points, inv = np.unique(arr['vertices'].reshape(-1,3), axis=0, return_inverse=True)
    faces = inv.reshape(-1,3).astype(np.int32)
    if n > FACE_TARGET:
        points, faces = fast_simplification.simplify(points.astype(np.float64), faces, target_count=FACE_TARGET)
    points = np.asarray(points, dtype=np.float32)
    faces = np.asarray(faces, dtype=np.int32)
    tris = points[faces]
    normals = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = lengths > 1e-10
    tris, normals, lengths = tris[keep], normals[keep], lengths[keep]
    out = np.zeros(len(tris), dtype=DTYPE)
    out['vertices'] = tris
    out['normal'] = normals / lengths[:,None]
    if not 0 < len(out) <= 200000:
        raise ValueError('Face count incompatible with MuJoCo')
    name = path.name
    binary = b'3D-COSI render-only simplified mesh'.ljust(80,b'\x00') + struct.pack('<I',len(out)) + out.tobytes()
    xml = '<mujoco><asset><mesh name="instrument" file="mesh.stl" scale="0.001 0.001 0.001"/></asset><worldbody><geom type="mesh" mesh="instrument" contype="0" conaffinity="0"/></worldbody></mujoco>'
    model = mujoco.MjModel.from_xml_string(xml, {'mesh.stl': binary})
    p = OUT / name
    if not p.exists():
        p.write_bytes(binary)
    print(path.name, 'original_faces=', n, 'visual_faces=', model.nmeshface, 'extent_mm=', np.round(np.ptp(points,axis=0),2).tolist(), flush=True)

if __name__ == '__main__':
    for path in sorted(ROOT.glob('*_instrument3DCOSI_*.stl')):
        if (OUT / path.name).exists():
            continue
        try:
            prepare(path)
        except Exception as e:
            print('FAILED', path.name, str(e), flush=True)