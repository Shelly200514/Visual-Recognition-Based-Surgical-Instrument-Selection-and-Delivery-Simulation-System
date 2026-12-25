"""Fast CPU-only tests for evaluation semantics and geometry."""
import unittest
import numpy as np
from .metrics import (Instance,mask_iou,match_geometry,visible_centroid,frame_record,
                      operating,summarize,mask_ap,paired_bootstrap)
from .predictors import hierarchical,classifier_choices

CAM={'intrinsics':{'fx':2.,'fy':2.,'cx':1.,'cy':1.},
     'position_m':[0.,0.,1.],'quat_wxyz':[1.,0.,0.,0.]}
DEPTH=np.ones((6,6),np.float32)*.5

def block(y,x):
    mask=np.zeros((6,6),bool);mask[y:y+2,x:x+2]=True;return mask

def record(truth,pred,frame='0'):
    return frame_record(frame,truth,pred,DEPTH,CAM,'single',False)

class MetricsTests(unittest.TestCase):
    def test_mask_holes_not_polygonized(self):
        a=block(1,1); a[1,1]=False; b=block(1,1)
        self.assertAlmostEqual(mask_iou([Instance(0,b)],[Instance(0,a)])[0,0],.75)
    def test_cardinality_first(self):
        a=np.array([[.95,.51],[.5,0.]])
        self.assertEqual(set(match_geometry(a)),{(0,1),(1,0)})
        self.assertEqual(match_geometry(np.zeros((0,1))),[])
    def test_projection_and_pose(self):
        m=block(0,0)
        np.testing.assert_allclose(visible_centroid(m,DEPTH,CAM),[-.125,.125,.5])
        cam={**CAM,'position_m':[1.,2.,3.],'quat_wxyz':[0.,0.,0.,1.]}
        np.testing.assert_allclose(visible_centroid(m,DEPTH,cam),[1.125,1.875,2.5])
        self.assertIsNone(visible_centroid(m,np.zeros((6,6)),CAM))
    def test_3d_error(self):
        a=block(1,1); b=block(1,2)
        r=record([Instance(0,a)],[Instance(0,b,.9,.9)])
        d=operating(r,threshold=.3)['detail'][0]
        self.assertAlmostEqual(d['error_mm'],250.)
    def test_true_wrong_miss_extra(self):
        gt=[Instance(0,block(0,0)),Instance(1,block(0,3)),Instance(2,block(3,0))]
        pp=[Instance(0,block(0,0),.8,.8),Instance(3,block(0,3),.6,.8),Instance(4,block(3,3),.9,.9)]
        s=summarize([record(gt,pp)])
        self.assertEqual((s['gt'],s['pred'],s['matched'],s['correct'],s['wrong'],s['miss'],s['unmatched_pred']),(3,3,2,1,1,1,1))
        self.assertAlmostEqual(s['e2e_accuracy'],.25)
        self.assertAlmostEqual(s['e2e_union_accuracy'],.25)
        self.assertAlmostEqual(s['e2e_success_rate'],1/3)
        self.assertEqual(s['macro_f1_class_count'],5)
        self.assertAlmostEqual(s['macro_f1'],1/5)
        self.assertAlmostEqual(s['precision'],1/3);self.assertAlmostEqual(s['recall'],1/3)
        self.assertEqual(s['confusion'][1][3],1)
        self.assertEqual(s['confusion'][2][9],1)
        self.assertEqual(s['confusion'][9][4],1)
        self.assertEqual(s['localization_geometry']['count'],2)
        self.assertEqual(s['localization_correct_class']['count'],1)
        self.assertEqual(s['per_class_operating']['054']['correct'],1); self.assertEqual(s['per_class_operating']['058']['matched'],1)
    def test_detector_threshold_not_fine_score(self):
        gt=[Instance(0,block(0,0))]
        p=Instance(0,block(0,0),.05,.90)
        self.assertEqual(operating(record(gt,[p]),conf=.25)['correct'],1)
    def test_AP_confidence_ranking_bias(self):
        gt=[Instance(0,block(0,0))]
        pp=[Instance(0,block(3,3),.9,.9),Instance(0,block(0,0),.8,.8)]
        a=mask_ap([record(gt,pp)])
        self.assertAlmostEqual(a['mask_AP50'],.5)
        self.assertAlmostEqual(a['mask_AP50_95'],.5)
        self.assertIsNone(a['by_class']['058']['AP50'])
        self.assertEqual(mask_ap([record(gt,[])])['mask_AP50'],0.)
        self.assertEqual(mask_ap([record(gt,[Instance(0,gt[0].mask)])])['mask_AP50'],1.)
    def test_BC_same_geometry_and_gating(self):
        gt=[Instance(3,block(0,0))]; coarse=[Instance(1,block(0,0),.8,.8)]
        scores_b=np.array([[99.,0,0,3,2,1,0,0,0]])
        scores_c=np.array([[99.,0,0,1,3,2,0,0,0]])
        b=hierarchical(coarse,scores_b); c=hierarchical(coarse,scores_c)
        self.assertEqual((b[0].label,c[0].label),(3,4))
        self.assertIs(b[0].mask,c[0].mask)
        sb=summarize([record(gt,b)]);sc=summarize([record(gt,c)])
        self.assertEqual(sb['localization_geometry'],sc['localization_geometry'])
        self.assertEqual(sb['correct'],1);self.assertEqual(sc['correct'],0)
        choices=classifier_choices(gt,scores_b)[0]
        self.assertEqual(choices['prediction'],0)
        self.assertEqual(choices['oracle_coarse_prediction'],3)
    def test_paired_bootstrap(self):
        gt=[Instance(0,block(0,0))]
        a=[record(gt,gt,frame='x'),record(gt,[],frame='y')]
        b=paired_bootstrap({'A':a,'B':a},n_boot=100)
        ci=b['paired_differences']['B_minus_A']['recall']
        self.assertEqual(ci,{'estimate':0.,'ci95':[0.,0.]})
    def test_paired_position_error_and_coverage(self):
        gt=[Instance(0,block(0,0))]
        # A valid position for one scene only. B has geometry for both,
        # but the second object's class is wrong.
        a=[record(gt,gt,frame='x'),record(gt,[],frame='y')]
        b=[record(gt,gt,frame='x'),record(gt,[Instance(1,gt[0].mask)],frame='y')]
        for r,x in [(a[0],.002),(b[0],.004),(b[1],.008)]:
            r['truth'][0]['world_m']=[0.,0.,0.]
            r['pred'][0]['world_m']=[x,0.,0.]
        ci=paired_bootstrap({'A':a,'B':b},n_boot=100)
        one=ci['individual']['A']; other=ci['individual']['B']
        self.assertAlmostEqual(one['localization_geometry_coverage']['estimate'],.5)
        self.assertAlmostEqual(one['localization_geometry_mae_mm']['estimate'],2.)
        self.assertAlmostEqual(other['localization_geometry_coverage']['estimate'],1.)
        self.assertAlmostEqual(other['localization_geometry_mae_mm']['estimate'],6.)
        self.assertAlmostEqual(other['localization_correct_class_coverage']['estimate'],.5)
        self.assertAlmostEqual(other['localization_correct_class_mae_mm']['estimate'],4.)
        d=ci['paired_differences']['B_minus_A']
        self.assertAlmostEqual(d['localization_geometry_mae_mm']['estimate'],4.)
        self.assertAlmostEqual(d['localization_correct_class_mae_mm']['estimate'],2.)
        self.assertAlmostEqual(d['localization_geometry_coverage']['estimate'],.5)
        self.assertAlmostEqual(d['e2e_success_rate']['estimate'],0.)
        self.assertAlmostEqual(one['macro_f1']['estimate'],2/3)
        self.assertAlmostEqual(other['macro_f1']['estimate'],1/3)
        no_position=paired_bootstrap({'A':[a[1]],'B':[a[1]]},n_boot=10)
        self.assertIsNone(no_position['individual']['A']['localization_geometry_mae_mm']['estimate'])
        self.assertIsNone(no_position['paired_differences']['B_minus_A']['localization_geometry_mae_mm']['ci95'])
    def test_empty(self):
        r=record([],[])
        self.assertEqual(operating(r)['matched'],0)
        self.assertIsNone(summarize([r])['precision'])
        self.assertIsNone(mask_ap([r])['mask_AP50'])

if __name__=='__main__': unittest.main()


