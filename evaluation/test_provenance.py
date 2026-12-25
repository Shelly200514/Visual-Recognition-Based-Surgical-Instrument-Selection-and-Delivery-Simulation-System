"""CPU-only regression tests of pre-test provenance; no real data/checkpoints opened."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from . import provenance as p
from . import run


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.raw = self.root/p.RAW
        self.raw.mkdir(parents=True)
        (self.raw/'dataset_config.json').write_text('{}',encoding='utf-8')
        self.weights = p.default_weights(self.root)
        self.settings = dict(p.FIXED,device='cpu',benchmark_frames=60,warmup=3)
        self.manifest = self.root/p.MANIFEST
        self.manifest.parent.mkdir(parents=True)
        self.markers = {}
        for k, path in self.weights.items():
            kind, variant, name, filename = p.WEIGHTS[k]
            path.parent.mkdir(parents=True)
            path.write_bytes(b'toy checkpoint '+k.encode())
            folder = self.root/'training'/'runs'/name
            info = {'status':'complete',kind:variant,'dataset':p.DATASET}
            if kind == 'task':
                info.update(epochs_requested=50,batch_requested=2,batch_actual=2,
                            imgsz=960,mask_ratio=1,mosaic=0.0,
                            best_checkpoint='best.pt',weight='yolo26n-seg.pt')
                (folder/'results.csv').write_text('toy history',encoding='utf-8')
            else:
                info.update(config=dict(model=variant,dataset=p.DATASET,epochs=30,
                            batch=32,patience=8,image_size=224,train_count=7302,
                            val_count=1578,classes=p.SCANS,optimizer='AdamW'),
                            best_epoch=6,epochs_trained=15,best_val_accuracy=.5)
                (folder/'history.json').write_text('[]',encoding='utf-8')
            marker = folder/'scrubrelay_run.json'
            marker.write_text(json.dumps(info),encoding='utf-8')
            self.markers[k] = marker

    def tearDown(self):
        self.temp.cleanup()

    def freeze(self):
        data=p.snapshot(self.root,self.raw,self.weights,self.settings)
        self.manifest.write_text(json.dumps(data),encoding='utf-8')

    def check(self, **changes):
        return p.verify(self.manifest,self.root,self.raw,self.weights,
                        {**self.settings,**changes})

    def test_valid_freeze_changed_hash(self):
        self.freeze()
        self.assertEqual(self.check()['manifest']['checkpoints']['B']['sha256'],
                         p.sha256(self.weights['B']))
        # Preserve mtime to ensure hash, not merely timestamp, is verified.
        stats=self.weights['B'].stat()
        self.weights['B'].write_bytes(b'changed')
        os.utime(self.weights['B'],ns=(stats.st_atime_ns,stats.st_mtime_ns))
        with self.assertRaisesRegex(ValueError,'changed checkpoints'):
            self.check()

    def test_missing_or_incomplete_marker(self):
        self.freeze()
        marker=self.markers['A']
        info=json.loads(marker.read_text(encoding='utf-8'));info['status']='running'
        marker.write_text(json.dumps(info),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'frozen protocol'):
            self.check()
        marker.unlink()
        with self.assertRaisesRegex(ValueError,'missing best.pt or completed training marker'):
            self.check()

    def test_smoke_or_wrong_dataset(self):
        self.freeze()
        fake=self.root/'training/runs/smoke_yolo9/weights/best.pt'
        with self.assertRaisesRegex(ValueError,'expected a formal'):
            p.snapshot(self.root,self.raw,{**self.weights,'A':fake},self.settings)
        marker=self.markers['BC']
        info=json.loads(marker.read_text(encoding='utf-8'));info['dataset']='export_smoke'
        marker.write_text(json.dumps(info),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'frozen protocol'):
            self.check()

    def test_settings_cannot_change(self):
        self.freeze()
        with self.assertRaisesRegex(ValueError,'frozen protocol'):
            self.check(conf=.3)
        with self.assertRaisesRegex(ValueError,'no longer matches'):
            self.check(device='cuda:0')

    def test_entry_point_rejects_before_reading_index(self):
        argv=['evaluation.run','--name','fake_test','--device','cpu']
        with patch.object(run,'ROOT',self.root), patch.object(sys,'argv',argv), \
             patch.object(run,'read_index',side_effect=AssertionError('must not read test')), \
             patch.object(run,'Pipelines',side_effect=AssertionError('must not load model')):
            with self.assertRaisesRegex(ValueError,'Missing frozen test manifest'):
                run.main()
            self.freeze()
            # A complete valid manifest passes; we still never access any test data.
            with self.assertRaisesRegex(AssertionError,'must not read test'):
                run.main()
            self.weights['A'].write_bytes(b'changed checkpoint')
            with self.assertRaises(ValueError):
                run.main()
        with patch.object(run,'ROOT',self.root), patch.object(sys,'argv',argv+['--limit','1']), \
             patch.object(run,'read_index',side_effect=AssertionError('must not read test')):
            with self.assertRaisesRegex(ValueError,'must be evaluated in full'):
                run.main()


if __name__ == '__main__':
    unittest.main()
