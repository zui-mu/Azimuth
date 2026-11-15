"""Integration checks on generated labels, independent FK, and group membership.

AZIMUTH_MODEL_DIR and AZIMUTH_EXPANDED_GEOMETRY can select installed artifacts.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch
from azimuth.body import BodyModel, load_pose, save_pose
from azimuth.expanded_poses import fk, specifications


class ExpandedPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        project=Path(__file__).resolve().parents[2]
        cls.model_dir=Path(os.environ.get('AZIMUTH_MODEL_DIR',str(project/'model')))
        cls.geometry=Path(os.environ.get('AZIMUTH_EXPANDED_GEOMETRY',str(project/'data/training/expanded_pose_geometry')))
        cls.model=BodyModel(cls.model_dir/'smplx'/'SMPLX_NEUTRAL.npz')
        cls.reference,_=load_pose(cls.model_dir/'seated_pose.npz')
        cls.manifest=json.loads((cls.geometry/'manifest.json').read_text())

    def test_fixed_groups_partition_and_family_coverage(self):
        rows=self.manifest['poses']
        ids=[r['pose_id'] for r in rows]
        self.assertEqual(len(set(ids)),24)
        by_id={r['pose_id']:r for r in rows}
        seen=set()
        for split, expected in [('train',16),('validation',4),('test',4)]:
            members=self.manifest['pose_splits'][split]
            self.assertEqual(len(members),expected)
            groups={by_id[p]['group_id'] for p in members}
            self.assertFalse(seen & groups)
            seen.update(groups)
            family_counts={family:sum(by_id[p]['family']==family for p in members) for family in {r['family'] for r in rows}}
            self.assertEqual(set(family_counts.values()),{expected//4})
        self.assertEqual(seen,set(ids))
        self.assertEqual({r['pose_id']:r['split'] for r in specifications()},
                         {r['pose_id']:r['split'] for r in rows})

    def test_every_label_reconstructs_archived_geometry_and_hands(self):
        for row in self.manifest['poses']:
            with self.subTest(pose=row['pose_id']):
                pose,translation=load_pose(self.geometry/row['pose'])
                archive=np.load(self.geometry/row['geometry'])
                with torch.no_grad():
                    vertices,joints=self.model(torch.from_numpy(pose),torch.from_numpy(translation))
                np.testing.assert_array_equal(pose,archive['pose_native'])
                np.testing.assert_allclose(vertices.numpy(),archive['vertices'],atol=1e-7,rtol=0)
                np.testing.assert_allclose(joints.numpy(),archive['joints_m'],atol=1e-7,rtol=0)
                np.testing.assert_allclose(fk(self.model,pose,translation),joints.numpy(),atol=3e-7,rtol=0)
                np.testing.assert_array_equal(pose[22:],self.reference[22:])
                self.assertTrue(row['checks']['passed'])

    def test_labels_roundtrip_and_reject_incompatible_shape(self):
        row=self.manifest['poses'][0]
        pose,translation=load_pose(self.geometry/row['pose'])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'pose.npz'
            save_pose(path,pose,translation)
            actual,t=load_pose(path)
            np.testing.assert_array_equal(actual,pose)
            np.testing.assert_array_equal(t,translation)
            with np.load(path) as z:
                fields={k:z[k] for k in z.files}
            fields['betas']=np.ones((1,10),dtype=np.float32)
            np.savez(path,**fields)
            with self.assertRaisesRegex(ValueError,'neutral'):
                load_pose(path)

    def test_minimum_measured_diversity(self):
        indices=self.manifest['diversity']['joint_indices']
        joints=np.stack([np.load(self.geometry/r['geometry'])['joints_m'][indices] for r in self.manifest['poses']])
        distances=np.linalg.norm(joints[:,None]-joints[None,:],axis=-1).mean(-1)*1000
        distances+=np.eye(len(joints))*1e9
        self.assertGreaterEqual(float(distances.min()),20.)
        self.assertGreaterEqual(min(self.manifest['diversity']['nearest_old_mean_joint_distance_mm']),20.)


if __name__=='__main__':
    unittest.main()
