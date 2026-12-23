import pathlib, json, hashlib, numpy as np, cv2, collections, argparse
parser=argparse.ArgumentParser()
parser.add_argument('--name',default='dataset_20261223')
args=parser.parse_args()
p=pathlib.Path(__file__).resolve().parent/'Image'/args.name
expected={'train':(2100,[420,840,630,210]),'val':(450,[90,180,135,45]),'test':(450,[90,180,135,45])}
modes=['single','multi','dense','complex']
sizes={'single':(1,1),'multi':(2,3),'dense':(4,6),'complex':(7,9)}
ids=['054','058','062','063','071','079','093','095','098']
all_hashes=set(); results={}
for sp,(n,expected_modes) in expected.items():
 folder=p/sp
 records=[json.loads(x) for x in (folder/'frames.jsonl').read_text().splitlines()]
 assert len(records)==n
 expected_stems={f'{i:06d}' for i in range(n)}
 for sub, ext in [('rgb','.png'),('mask','.png'),('depth','.npy')]:
  assert {x.stem for x in (folder/sub).glob('*'+ext)}==expected_stems
 counts=collections.Counter(); groups=collections.Counter(); dmin=1e9; dmax=0; bytesize=0
 for fr in records:
  st=fr['frame']; im=(folder/'rgb'/f'{st}.png').read_bytes(); mask_data=(folder/'mask'/f'{st}.png').read_bytes()
  h=hashlib.sha256(im).hexdigest(); assert h not in all_hashes, (sp,st,'duplicate RGB'); all_hashes.add(h)
  rgb=cv2.imdecode(np.frombuffer(im,np.uint8),cv2.IMREAD_COLOR)
  mask=cv2.imdecode(np.frombuffer(mask_data,np.uint8),cv2.IMREAD_GRAYSCALE)
  depth=np.load(folder/'depth'/f'{st}.npy',allow_pickle=False)
  assert rgb is not None and rgb.shape==(720,960,3) and mask.shape==depth.shape==(720,960) and depth.dtype==np.float32
  known={ids.index(x)+1 for x in fr['visible_pixels']}
  bc=np.bincount(mask.ravel(),minlength=10)
  assert set(np.flatnonzero(bc[1:])+1)==known and all(bc[ids.index(x)+1]==v>=70 for x,v in fr['visible_pixels'].items())
  assert not (mask[0].any() or mask[-1].any() or mask[:,0].any() or mask[:,-1].any())
  assert np.isfinite(depth[mask>0]).all() and depth[mask>0].min()>.15 and depth[mask>0].max()<1.5
  assert sizes[fr['mode']][0]<=len(known)<=sizes[fr['mode']][1]
  counts.update(fr['visible_pixels'].keys()); groups.update([fr['mode']])
  dmin=min(dmin,float(depth[mask>0].min())); dmax=max(dmax,float(depth[mask>0].max()))
 assert [groups[k] for k in modes]==expected_modes
 results[sp]={'images':n,'instances':sum(counts.values()),'scan_counts':dict(sorted(counts.items())),'modes':dict(groups),'depth_range_m':[dmin,dmax],'unique_rgb':n}
 print(sp,json.dumps(results[sp]),flush=True)
print('TOTAL',len(all_hashes),'unique RGB frame hashes')
