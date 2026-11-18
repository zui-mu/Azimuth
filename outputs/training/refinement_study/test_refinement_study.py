import copy
import importlib.util
from pathlib import Path
import unittest
import tempfile
import numpy as np
import torch

local = Path(__file__).with_name('refinement_study.py')
if local.exists():
    spec = importlib.util.spec_from_file_location('refinement_study', local)
    study = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(study)
else:
    from azimuth.training import refinement_study as study


class StudyTests(unittest.TestCase):
    def fixture(self):
        chair = {'collision_boxes': [{'name': 'seat', 'min': [-.2,-.2,-.03], 'max': [.2,.2,0]}],
                 'seat_contact': {'x':[-.2,.2], 'y':[-.2,.2], 'z':0}, 'floor_z':-.45}
        template = np.array([[.1,-.6,-.09],[-.1,-.6,-.09],
                             [.1,-1.26,-.075],[.1,-1.27,.035],
                             [-.1,-1.26,-.075],[-.1,-1.27,.035]])
        vertices = torch.tensor([[-.1,-.1,.001],[.1,-.1,.001],
                                 [-.1,.35,-.449],[-.1,.45,-.448],
                                 [.1,.35,-.35],[.1,.45,-.34]], dtype=torch.float32)
        joints = np.zeros((55,3)); joints[7,2] = -.36; joints[8,2] = -.26
        observed = {f'{side}_ankle': {'point_m':[0,0,float(joints[idx,2])],
                    'support':['a','b'], 'status':'observed'}
                    for side,idx in [('left',7),('right',8)]}
        return chair,template,vertices,joints,observed

    def test_pelvis_is_included_in_thirteen_joint_mean(self):
        target=np.zeros((55,3));pred=target.copy();pred[0,0]=.013
        value=study.joint_metrics(pred,target)
        self.assertAlmostEqual(value['mean_13_joint_mm'],1.)
        self.assertEqual(value['mean_12_limb_mm'],0.)
        self.assertAlmostEqual(value['pelvis_error_mm'],13.)

    def test_raised_foot_and_missing_ankle_do_not_gain_contact(self):
        chair,template,v,j,obs=self.fixture()
        gate=study.contact_gate(v.numpy(),j,chair,template,obs)
        self.assertTrue(gate['left']['heel']);self.assertFalse(gate['right']['heel'])
        del obs['left_ankle']
        self.assertFalse(study.contact_gate(v.numpy(),j,chair,template,obs)['left']['heel'])

    def test_conflicting_observed_ankle_disables_near_ground_foot(self):
        chair,template,v,j,obs=self.fixture();obs['left_ankle']['point_m'][2] += .12
        gate=study.contact_gate(v.numpy(),j,chair,template,obs)
        self.assertFalse(gate['left']['heel'])
        self.assertTrue(gate['left']['seat'])

    def test_gates_freeze_and_collision_retains_gradient(self):
        chair,template,v,j,obs=self.fixture();gate=study.contact_gate(v.numpy(),j,chair,template,obs)
        constraint=study.GatedContacts(chair,template,gate)
        v=v.clone();v[4:,2]=-.44;v[0,2]=-.01;v.requires_grad_(True)
        terms=constraint.losses(v);terms['collision'].backward()
        self.assertNotEqual(v.grad[0,2].item(),0.)
        expected=((-.449+.45-.0005)**2+(-.448+.45-.0005)**2)/4
        self.assertAlmostEqual(terms['floor'].item(),expected,places=8)
        self.assertFalse(constraint.gates['right']['heel'])

    def test_failed_case_kept_in_all_case_average(self):
        rows=[{'case_id':'x','status':'ok','metrics':{'mean_13_joint_mm':10}},
              {'case_id':'y','status':'fallback','metrics':{'mean_13_joint_mm':50}}]
        result=study.aggregate_rows(rows)
        self.assertEqual(result['planned_count'],2)
        self.assertEqual(result['success_count'],1)
        self.assertEqual(result['all_case_mean']['mean_13_joint_mm'],30)
        self.assertEqual(result['successful_mean']['mean_13_joint_mm'],10)

    def test_identity_change_refuses_cached_results(self):
        identity={'weights_sha256':'a','plan_sha256':'b','protocol':{'gate_mm':30}}
        study.require_identity(identity,copy.deepcopy(identity))
        changed=copy.deepcopy(identity);changed['protocol']['gate_mm']=50
        with self.assertRaises(ValueError):study.require_identity(identity,changed)

    def test_camera_role_overlap_rejected(self):
        plan={'pose_ids':['p'],'validation':{'camera_ids':['a','b','c'],'triplets':[['a','b','c']]},
              'assessment':{'camera_ids':['a','d','e'],'triplets':[['a','d','e']]},
              'regression':{'camera_ids':['f','g','h'],'triplets':[['f','g','h']]}}
        with self.assertRaises(ValueError):study.validate_plan(plan)

    def test_changed_label_or_cached_mesh_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);file=root/'pose.npz';file.write_bytes(b'original')
            hashes={'pose.npz':study.digest(file)}
            study.verify_files(root,hashes)
            file.write_bytes(b'changed')
            with self.assertRaises(ValueError):study.verify_files(root,hashes)

    def test_behind_camera_fit_rejected_not_scored_on_subset(self):
        from azimuth.geometry import Camera
        camera=Camera('c',np.eye(3),np.eye(3),np.zeros(3),256,192)
        study.ensure_positive_depth([camera],np.array([[0.,0.,1.]]))
        with self.assertRaises(ValueError):
            study.ensure_positive_depth([camera],np.array([[0.,0.,1.],[0,0,-1.]]))

    def test_missing_metric_reports_its_denominator(self):
        rows=[{'case_id':'a','status':'ok','seconds':1,'metrics':{'error':10,'pixel':None}},
              {'case_id':'b','status':'ok','seconds':3,'metrics':{'error':20,'pixel':4}}]
        value=study.aggregate_rows(rows)
        self.assertEqual(value['metric_available_counts'],{'error':2,'pixel':1})
        self.assertEqual(value['mean_seconds'],2)

if __name__=='__main__': unittest.main()
