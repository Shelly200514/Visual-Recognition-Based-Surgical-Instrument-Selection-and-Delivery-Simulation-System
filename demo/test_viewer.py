"""CPU-only unit tests. Fictional predictions below exist ONLY in this test module."""
import base64
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from demo import viewer


class ViewerTests(unittest.TestCase):
    def test_default_selection_is_stratified_and_id_is_exact(self):
        rows=[{'frame':str(i).zfill(6),'mode':v} for i,v in enumerate(['multi','single','multi','dense','complex'])]
        self.assertEqual([r['mode'] for r in viewer.choose_rows(rows)],list(viewer.MODES))
        self.assertEqual(viewer.choose_rows(rows,preferred=['000004','000002']),[rows[2],rows[4]])
        with self.assertRaises(ValueError): viewer.choose_rows(rows,['000000','000000'])
        with self.assertRaises(ValueError): viewer.choose_rows(rows,['999999'])

    def test_no_oracle_or_partial_results_can_be_presented_as_measured(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'SMOKE_ONLY.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'results.json'): viewer.measured_config(p,p,p/'test')
            c={'kind':'ORACLE_SMOKE_NOT_REAL','split':'test','full_split':True,'images':450,'total_split_images':450}
            for kind,size in [('ORACLE_SMOKE_NOT_REAL',450),('SMOKE_MODEL_NOT_COMPARISON',450),('MEASURED_MODEL',5)]:
                c.update(kind=kind,images=size)
                (p/'results.json').write_text(json.dumps({'config':c}))
                (p/'status.json').write_text(json.dumps({'state':'completed','config':c}))
                with self.assertRaises(ValueError): viewer.measured_config(p,p,p/'test')

    def test_hashes_and_matching_status_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); split=p/'test'; split.mkdir()
            (p/'dataset_config.json').write_text('{}');(split/'frames.jsonl').write_text('[]')
            c={'kind':'MEASURED_MODEL','split':'test','full_split':True,'images':450,'total_split_images':450,
               'checkpoints':{k:{'sha256':'e'*64} for k in ('A','BC','B','C')},
               'data_config_sha256':viewer.sha(p/'dataset_config.json'),'frame_index_sha256':viewer.sha(split/'frames.jsonl')}
            for name,data in [('results.json',{'config':c}),('status.json',{'state':'completed','config':c})]:
                (p/name).write_text(json.dumps(data))
            self.assertEqual(viewer.measured_config(p,p,split)['config'],c)
            (split/'frames.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError,'指纹'): viewer.measured_config(p,p,split)

    def test_prediction_archive_readback_threshold_confidence_coordinates_and_latency(self):
        from evaluation.metrics import Instance
        img=np.zeros((4,4,3),np.uint8);dep=np.ones((4,4),np.float32)
        mask=np.ones((4,4),bool); gt=[Instance(4,mask)]
        row={'frame':'000001','mode':'single','camera':{}}
        archive={'config':{'device':'cpu','fixed_detector_conf':.25}}
        pred={'label':4,'pixels':16,'world_m':[0.01,0.02,0.03],'score':.55,'det_score':.80}
        rec={'mode':'single','truth':[{'label':4,'pixels':16}],'pred':[pred,dict(pred,det_score=.24)]}
        recs={('000001',k):rec for k in viewer.METHODS}
        times={('000001','B'):(12.3,'预热后实测')}
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            with patch.object(viewer,'read_index',return_value=(p,[row])), patch.object(viewer,'measured_config',return_value=archive), patch.object(viewer,'lookup_records',return_value=(recs,times)), patch.object(viewer,'aggregate',return_value={'A':{},'B':{},'C':{}}), patch.object(viewer,'read_frame',return_value=(img,dep,gt)), patch.object(viewer,'visible_centroid',return_value=[0,0,0]):
                f=viewer.build(p,frames=['000001'],run=p)['frames'][0]
            b=f['blocks']['B']
            self.assertEqual(len(b['items']),1);self.assertEqual(b['items'][0]['xyz'],[.01,.02,.03])
            self.assertEqual(b['items'][0]['label'],'手术剪 · 071')
            self.assertEqual((b['items'][0]['score'],b['items'][0]['det_score']),(.55,.8))
            self.assertEqual(b['pipeline_ms'],12.3)
            self.assertIsNone(f['blocks']['A']['pipeline_ms'])
            self.assertIsNone(b['image']) # records must never masquerade as a raster

    def test_missing_record_does_not_become_zero_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'prediction_records.jsonl').write_text(json.dumps({'frame':'000001','pipeline':'A'}))
            with self.assertRaisesRegex(ValueError,'不完整'): viewer.lookup_records(p,{'000001'})

    def test_saved_overlay_quadrants_are_not_swapped(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'m.jpg'; im=np.zeros((40,40,3),np.uint8)
            im[:20,20:]=[10,60,225];im[20:,:20]=[40,220,20];im[20:,20:]=[235,60,20]
            p.write_bytes(cv2.imencode('.jpg',im)[1].tobytes())
            tiles=viewer.tile_uris(p,(20,20))
            for n,channel in [('A',2),('B',1),('C',0)]:
                buf=base64.b64decode(tiles[n].split(',')[1]); tile=cv2.imdecode(np.frombuffer(buf,np.uint8),1)
                self.assertEqual(int(tile[10,10].argmax()),channel)
            with self.assertRaises(ValueError):viewer.tile_uris(p,(10,10))

    def test_summary_distinguishes_primary_and_union_metrics(self):
        operation={'correct':6,'gt':8,'unmatched_pred':4,
                   'e2e_success_rate':.75,'e2e_union_accuracy':.5,'e2e_accuracy':.5,
                   'localization_geometry':{'mae_mm':3.}}
        model={'operating':operation,'AP':{'mask_AP50_95':.25}}
        result={'models':{k:model for k in viewer.METHODS},
                'latency':{'summary':{k:{'warm':{'pipeline_ms':{'median':10.}}}
                                      for k in viewer.METHODS}}}
        summary=viewer.aggregate(result)
        for k in viewer.METHODS:
            self.assertEqual(summary[k]['e2e_success_rate'],.75)
            self.assertEqual(summary[k]['e2e_union_accuracy'],.5)
            self.assertEqual(summary[k]['ap'],.25)
        doc=viewer.render({'summary':summary})
        self.assertIn('主要端到端成功率 (TP/GT)',doc)
        self.assertIn('综合识别率（含多报惩罚）',doc)
        self.assertIn('GT + 未匹配预测数',doc)
        self.assertIn('pct(r.e2e_success_rate),pct(r.e2e_union_accuracy)',doc)

    def test_legacy_union_is_never_relabelled_primary(self):
        self.assertEqual(viewer.e2e_metrics({'correct':6,'gt':8,'e2e_accuracy':.5}),
                         {'e2e_success_rate':.75,'e2e_union_accuracy':.5})
        self.assertEqual(viewer.e2e_metrics({'e2e_accuracy':.5}),
                         {'e2e_success_rate':None,'e2e_union_accuracy':.5})
        self.assertEqual(viewer.e2e_metrics({'correct':0,'gt':0,'e2e_accuracy':0.}),
                         {'e2e_success_rate':None,'e2e_union_accuracy':0.})
        self.assertEqual(viewer.e2e_metrics({'correct':0,'gt':5,'e2e_accuracy':0.}),
                         {'e2e_success_rate':0.,'e2e_union_accuracy':0.})

    def test_explicit_null_primary_does_not_become_zero_or_union(self):
        self.assertEqual(viewer.e2e_metrics({'e2e_success_rate':None,'e2e_union_accuracy':None}),
                         {'e2e_success_rate':None,'e2e_union_accuracy':None})

    def test_no_script_injection_and_no_out_of_range_class(self):
        doc=viewer.render({'source':'</script><script>alert(1)</script>'})
        self.assertNotIn('</script><script>alert',doc)
        data=doc.split('<script id="payload" type="application/json">',1)[1].split('</script>',1)[0]
        self.assertEqual(json.loads(data)['source'],'</script><script>alert(1)</script>')
        with self.assertRaises(ValueError):viewer.item(-1,1)
        with self.assertRaises(ValueError):viewer.item(0,1,[float('nan'),0,0])


if __name__=='__main__':
    unittest.main()
