"""Freeze completed pre-test runs, without loading model weights or image data.

The manifest is generated once, after validation-based checkpoint selection.
It links the exact bytes subsequently evaluated to the completed training markers.
It is a reproducibility guard, not a cryptographic attestation by the trainer.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parent.parent
DATASET = 'prepared_centered_20261223'
RAW = Path('Capture/Image/dataset_20261223')
MANIFEST = Path('evaluation/runs/frozen_test_manifest.json')
WEIGHTS = {
    'A': ('task', 'yolo9', 'exp_yolo9', 'weights/best.pt'),
    'BC': ('task', 'yolo3', 'exp_yolo3', 'weights/best.pt'),
    'B': ('model', 'resnet18', 'exp_resnet18', 'best.pt'),
    'C': ('model', 'deit_tiny', 'exp_deit_tiny', 'best.pt'),
}
FIXED = dict(imgsz=960, conf=.25, ap_conf=.001, iou=.5, nms_iou=.7,
             max_det=30, bootstrap=1000)
SCANS = ['054','058','062','063','071','079','093','095','098']


def sha256(path):
    with Path(path).open('rb') as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def default_weights(root=ROOT):
    return {k: root/'training'/'runs'/name/filename
            for k, (_, _, name, filename) in WEIGHTS.items()}


def _check_config(values, expected, context):
    mismatches = {k: (values.get(k), v) for k,v in expected.items()
                  if values.get(k) != v}
    if mismatches:
        raise ValueError(f'{context} differs from frozen protocol: {mismatches}')


def _read_marker(root, key, path):
    kind, variant, name, filename = WEIGHTS[key]
    path = Path(path).resolve()
    runs = (root/'training'/'runs').resolve()
    try:
        rel = path.relative_to(runs)
    except ValueError:
        raise ValueError(f'{key}: checkpoint must be in training/runs') from None
    if (len(rel.parts) != len(Path(filename).parts)+1
            or not (rel.parts[0] == name or rel.parts[0].startswith(name+'_'))
            or Path(*rel.parts[1:]).as_posix() != filename):
        raise ValueError(f'{key}: expected a formal {name} run and {filename}, not {rel}')
    run = runs/rel.parts[0]
    marker = run/'scrubrelay_run.json'
    if not path.is_file() or not marker.is_file():
        raise ValueError(f'{key}: missing best.pt or completed training marker in {run}')
    info = json.loads(marker.read_text(encoding='utf-8-sig'))
    _check_config(info, {'status':'complete', kind:variant, 'dataset':DATASET}, key)
    if kind == 'task':
        _check_config(info, {'epochs_requested':50,'batch_requested':2,'batch_actual':2,
                             'imgsz':960,'mask_ratio':1,'mosaic':0.0,
                             'best_checkpoint':'best.pt','weight':'yolo26n-seg.pt'},key)
        if not (run/'results.csv').is_file():
            raise ValueError(f'{key}: missing detector training history')
    else:
        _check_config(info.get('config',{}), {
            'model':variant,'dataset':DATASET,'epochs':30,'batch':32,
            'patience':8,'image_size':224,'train_count':7302,'val_count':1578,
            'classes':SCANS,'optimizer':'AdamW'},key)
        if not (run/'history.json').is_file():
            raise ValueError(f'{key}: missing classifier training history')
        epoch = info.get('best_epoch')
        trained = info.get('epochs_trained')
        score = info.get('best_val_accuracy')
        if not (isinstance(epoch,int) and isinstance(trained,int)
                and 1<=epoch<=trained<=30 and isinstance(score,(int,float))
                and math.isfinite(score) and 0<=score<=1):
            raise ValueError(f'{key}: invalid classifier training history in marker')
    # A completed run writes its marker after the final checkpoint. This catches
    # accidental replacement of an already-completed best.pt before freezing.
    if path.stat().st_mtime_ns > marker.stat().st_mtime_ns:
        raise ValueError(f'{key}: checkpoint is newer than completion marker')
    return {'path':path.relative_to(root.resolve()).as_posix(),
            'sha256':sha256(path),'marker_sha256':sha256(marker),'training':info}


def snapshot(root, raw, weights, settings):
    """Only inspect global dataset config and train/val-generated run artifacts."""
    root = Path(root).resolve()
    raw = Path(raw).resolve()
    if raw != (root/RAW).resolve():
        raise ValueError(f'Formal test requires the frozen raw data root {RAW}')
    _check_config(settings, FIXED, 'Formal evaluation')
    if set(weights) != set(WEIGHTS):
        raise ValueError('Formal evaluation requires all four checkpoints')
    entries = {k:_read_marker(root,k,weights[k]) for k in WEIGHTS}
    return {'schema':1,'prepared_dataset':DATASET,'raw':RAW.as_posix(),
            'data_config_sha256':sha256(raw/'dataset_config.json'),
            'settings':dict(settings),'checkpoints':entries}


def verify(manifest, root, raw, weights, settings):
    """Refuse unfinished, smoke, changed or unfrozen checkpoints before test access."""
    manifest = Path(manifest)
    if not manifest.is_file():
        raise ValueError('Missing frozen test manifest; run python -m evaluation.provenance after all four training stages complete')
    saved = json.loads(manifest.read_text(encoding='utf-8-sig'))
    current = snapshot(root,raw,weights,settings)
    if current != saved:
        changed = [k for k in WEIGHTS if current['checkpoints'][k] != saved.get('checkpoints',{}).get(k)]
        raise ValueError(f'Test manifest no longer matches frozen checkpoints/settings/data; changed checkpoints: {changed}')
    return {'manifest_sha256':sha256(manifest),'manifest':saved}


def settings_from(a):
    return {k:getattr(a,k) for k in (*FIXED, 'device','benchmark_frames','warmup')}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=ROOT/MANIFEST)
    for key, flag in [('A','a'),('BC','coarse'),('B','b'),('C','c')]:
        p.add_argument(f'--{flag}-weights',type=Path,default=default_weights()[key])
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--benchmark-frames',type=int,default=60)
    p.add_argument('--warmup',type=int,default=3)
    a = p.parse_args()
    for k,v in FIXED.items():
        setattr(a,k,v)
    if min(a.benchmark_frames,a.warmup)<0:
        raise ValueError('Nonnegative benchmark counts required')
    weights = {'A':a.a_weights,'BC':a.coarse_weights,'B':a.b_weights,'C':a.c_weights}
    value = snapshot(ROOT,ROOT/RAW,weights,settings_from(a))
    a.manifest.parent.mkdir(parents=True,exist_ok=True)
    with a.manifest.open('x',encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False)
    print(f'Frozen completed checkpoints: {a.manifest}',flush=True)


if __name__ == '__main__':
    main()
