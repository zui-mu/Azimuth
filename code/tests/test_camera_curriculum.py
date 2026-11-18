import copy
from pathlib import Path
from random import Random
import tempfile
import unittest

import torch
import azimuth.training
if (Path(__file__).parent / 'camera_curriculum.py').exists():
    azimuth.training.__path__.insert(0, str(Path(__file__).parent))
from azimuth.training.camera_curriculum import (
    stage_index, sample_camera_triplet, validate_camera_plan, validate_warm_start,
    save_journal, restore_journal, aggregate_responses, publish_state, validate_azimuth_record,
)


class CurriculumTests(unittest.TestCase):
    def fixture(self):
        ids = [f'c{i:03}' for i in range(192)]
        pools = [ids[:12], ids[:48], ids[:144]]
        plan = {'pose_ids':['p0','p1','p2','p3','p4','p5'], 'base_camera_ids':ids[:3],
                'stages':[{'name':str(i), 'camera_ids':p, 'camera_count':len(p)} for i,p in enumerate(pools)],
                'validation':{'camera_ids':ids[144:168], 'triplets':[[ids[144+(i+j)%24] for j in range(3)] for i in range(24)]},
                'assessment':{'camera_ids':ids[168:], 'triplets':[[ids[168+(i+j)%24] for j in range(3)] for i in range(24)]},
                'minimum_pair_azimuth_gap_deg':25,
                'camera_azimuth_deg':{v:float((i%3)*120) for i,v in enumerate(ids)}}
        return plan, {'train':plan['pose_ids'],'validation':['pv'],'test':['pt']}, {'train':ids, 'validation':['cv'], 'test':['ct']}

    def test_stage_boundaries_and_invalid_steps(self):
        self.assertEqual([stage_index(n) for n in (1,2000,2001,4000,4001,6000)], [0,0,1,1,2,2])
        for n in (0,6001):
            with self.assertRaises(ValueError): stage_index(n)

    def test_sampler_is_deterministic_handles_wrap_and_rejects_degenerate_pool(self):
        az = {'a':359.,'b':1.,'c':120.,'d':240.}
        a, b = Random(7), Random(7)
        draws = [sample_camera_triplet(list(az), az, a) for _ in range(30)]
        self.assertEqual(draws,[sample_camera_triplet(list(az), az, b) for _ in range(30)])
        self.assertTrue(all(not {'a','b'}.issubset(row) and len(set(row))==3 for row in draws))
        with self.assertRaises(ValueError): sample_camera_triplet(['a','b','e'],dict(az,e=2.),Random(7))

    def test_calibration_comparison_accepts_equivalent_wrapped_angles(self):
        validate_azimuth_record(354.42148501680447,-5.578514983195523)
        validate_azimuth_record(0.,360.)
        for a,b in [(355.,-4.),(12.,13.),(0.,float('nan'))]:
            with self.assertRaises(ValueError):validate_azimuth_record(a,b)

    def test_plan_rejects_leakage_non_nested_sets_bad_tuple_and_non_training_pose(self):
        plan, ps, cs = self.fixture()
        validate_camera_plan(plan, ps, cs)
        mutations = [lambda p:p['validation']['camera_ids'].__setitem__(0,'c000'),
                     lambda p:p['stages'][1]['camera_ids'].__setitem__(0,'c080'),
                     lambda p:p['assessment']['triplets'][0].__setitem__(0,'c144'),
                     lambda p:p['pose_ids'].__setitem__(0,'pt'),
                     lambda p:p['validation']['triplets'].pop()]
        for change in mutations:
            broken=copy.deepcopy(plan);change(broken)
            with self.assertRaises(ValueError):validate_camera_plan(broken,ps,cs)

    def test_warm_start_rejects_different_poses_cameras_or_statistics(self):
        plan,_,_=self.fixture()
        stats={k:torch.zeros(n) for k,n in [('target_mean',69),('target_scale',69),('fixed_pose',165)]}
        config={'training_pose_ids':plan['pose_ids'],'training_camera_ids':plan['base_camera_ids'],
                'dataset_manifest_sha256':'hash','camera_only':False,'image_size':[192,144],**stats}
        validate_warm_start(config,plan,'hash',stats)
        for key,value in [('training_pose_ids',['x']),('training_camera_ids',['x']),('image_size',[256,192]),
                          ('target_mean',torch.ones(69)),('camera_only',True)]:
            with self.assertRaises(ValueError):validate_warm_start(dict(config,**{key:value}),plan,'hash',stats)

    def test_journal_restores_model_optimizer_rng_and_checks_identity(self):
        torch.manual_seed(9)
        net=torch.nn.Linear(2,1);opt=torch.optim.AdamW(net.parameters(),lr=.001);rng=Random(22)
        def update(m,o):
            o.zero_grad();loss=m(torch.ones(2,2)).square().sum();loss.backward();o.step()
        update(net,opt);rng.random()
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.pt'
            save_journal(path, {'identity':{'x':1},'step':1},net,opt,rng)
            update(net,opt);expected=copy.deepcopy(net.state_dict());next_value=rng.random()
            other=torch.nn.Linear(2,1);other_opt=torch.optim.AdamW(other.parameters(),lr=.001);other_rng=Random(88)
            state=restore_journal(path,{'x':1},other,other_opt,other_rng)
            self.assertEqual(state['step'],1);self.assertEqual(other_rng.random(),next_value)
            update(other,other_opt)
            for key in expected:torch.testing.assert_close(other.state_dict()[key],expected[key],rtol=0,atol=0)
            with self.assertRaises(ValueError):restore_journal(path,{'x':2},other,other_opt,other_rng)

    def test_aggregate_does_not_hide_one_pose_or_confuse_donor_labels(self):
        score=lambda values:{'mean_13_joint_mm':sum(values)/len(values),'mean_12_limb_mm':sum(values)/len(values),'per_pose_13_joint_mm':values}
        rows=[]
        for values in ([1.,9.],[3.,11.]):
            rows.append({'correct':score(values),'swapped_vs_original':score([90.,90.]),
                         'swapped_vs_donor':score(values),'zero_image':score([60.,60.]),
                         'training_mean_pose':score([50.,50.]),'swapped_nearest_pose_indices':[1,0],
                         'donor_indices':[1,0]})
        result=aggregate_responses(rows,['p','q'])
        self.assertEqual(result['correct']['mean_13_joint_mm'],6.)
        self.assertEqual(result['correct']['by_pose_13_joint_mm'],{'p':2.,'q':10.})
        self.assertEqual(result['donor_identity_accuracy'],1.)

    def test_publication_recovers_stage_end_from_authoritative_journal_state(self):
        plan,_,_=self.fixture()
        snapshot={'step':2000,'model_state':{'weight':torch.tensor([3.])},'validation_joint_mm':7.}
        state={'identity':{},'step':2000,'best':None,'stage_best':{},'stage_ends':{'0':snapshot},
               'seconds':1.,'history':[]}
        with tempfile.TemporaryDirectory() as tmp:
            publish_state(Path(tmp),state,{'epoch':300},plan,'curriculum')
            recovered=torch.load(Path(tmp)/'stage_1_end.pt',weights_only=True)
            self.assertEqual(recovered['epoch'],2000)
            self.assertEqual(recovered['training_camera_ids'],plan['stages'][0]['camera_ids'])
            self.assertEqual(recovered['model_state']['weight'].item(),3.)


if __name__=='__main__':unittest.main()
