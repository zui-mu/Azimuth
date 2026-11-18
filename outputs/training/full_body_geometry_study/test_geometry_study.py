from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'code/tests'))
from test_mesh_training import SmallBody,CHAIR
from azimuth.training.mesh_training import MeshTraining
import geometry_study as study

class GeometryContinuationTests(unittest.TestCase):
    def setUp(self):
        self.mesh=MeshTraining(SmallBody(),CHAIR)
        self.ref=torch.tensor([[[.10,0.,.002],[-.10,0.,.002],
            [.10,.40,-.449],[.10,.42,-.448],[-.10,.40,-.35],[-.10,.42,-.34],[.40,.30,.05]]])

    def test_lifted_foot_receives_upward_not_grounding_gradient(self):
        self.assertTrue(callable(getattr(study,'geometry_terms',None)))
        pred=self.ref.clone();pred[:,[4,5],2]-=.08;pred.requires_grad_(True)
        loss=study.geometry_terms(self.mesh,pred,self.ref)['height']
        self.assertGreater(loss.item(),0.)
        loss.backward()
        self.assertLess(pred.grad[:,[4,5],2].sum().item(),0.)

    def test_penetration_has_outward_gradient_at_chair_and_floor(self):
        self.assertTrue(callable(getattr(study,'geometry_terms',None)))
        pred=self.ref.clone();pred[0,6]=torch.tensor([0.,0.,-.005]);pred[0,2,2]=-.46
        pred.requires_grad_(True)
        terms=study.geometry_terms(self.mesh,pred,self.ref)
        (terms['chair']+terms['ground']).backward()
        self.assertLess(pred.grad[0,6,2].item(),0.)
        self.assertLess(pred.grad[0,2,2].item(),0.)

    def test_foot_states_compare_both_sides_without_grounding_lift(self):
        self.assertTrue(callable(getattr(study,'sole_heights',None)))
        heights=study.sole_heights(self.mesh,self.ref)
        torch.testing.assert_close(heights,torch.tensor([[.001,.100]]),atol=1e-6,rtol=0.)

    def test_selection_rejects_geometry_gains_that_destroy_lift_or_pose(self):
        original=dict(body22_mm=24.,lower_mm=20.,height_mae_mm=8.,lift_binary_accuracy=.8)
        self.assertTrue(study.eligible(original,original))
        self.assertFalse(study.eligible(dict(original,lift_binary_accuracy=.7),original))
        self.assertFalse(study.eligible(dict(original,body22_mm=27.),original))
        self.assertFalse(study.eligible(dict(original,height_mae_mm=11.),original))

if __name__=='__main__':unittest.main()
