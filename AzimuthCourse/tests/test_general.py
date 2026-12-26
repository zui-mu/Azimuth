"""Geometry and input contracts with synthetic, label-free sensor data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import numpy as np
from scipy.spatial.transform import Rotation
from azimuth.general import consistency, cp2, fitting, g1, optics, pipeline


class General(unittest.TestCase):
    def setUp(self):
        self.pts = np.array([[sign*w, 0., z] for w,z in [
            (.22,.6),(.27,.32),(.32,.07),(.11,0),(.12,-.42),(.13,-.84)
        ] for sign in [1,-1]])
        self.cams = [g1.Camera(str(i),np.array([[800,0,320],[0,800,240],[0,0,1]]),
                     np.eye(3),np.array([i,0.,4]),640,480) for i in [-1,0,1]]
        self.uv = np.array([[c.project(x)[0] for x in self.pts] for c in self.cams])
        self.w = np.ones((3,12))

    def raw(self):
        return g1.ObservationContract.identity(self.cams,self.uv,self.w,self.w>0)

    def test_camera(self):
        row = vars(self.cams[0]).copy()
        v = optics.WorkView.create(row)
        np.testing.assert_allclose(v.pixels(self.uv[0]),self.uv[0]*optics.FOCAL/800)
        with self.assertRaises(ValueError):
            optics.WorkView.create(dict(row,distortion=[1,0,0,0]))

    def test_binding(self):
        self.assertEqual(list(g1.JOINT_IDS),[16,17,18,19,20,21,1,2,4,5,7,8])
        for n,p in enumerate(self.pts):
            np.testing.assert_allclose(consistency.joint(self.raw(),n)['point_m'],p,atol=1e-7)
        self.w[:2,3] = 0
        self.assertIsNone(consistency.joint(self.raw(),3)['point_m'])

    def test_exchange(self):
        perm = np.tile(np.arange(12),(3,1))
        perm[0,10:12]=[11,10]
        a = self.raw()
        b = consistency.remap(a,perm)
        np.testing.assert_equal(a.uv_px,consistency.remap(b,perm).uv_px)
        self.assertFalse(np.array_equal(a.uv_px,b.uv_px))

    def test_full_frame(self):
        for axes,theta in [(s,d) for s in 'xyz' for d in (0,90,180)]+[('xyz',[42,106,-78])]:
            r=Rotation.from_euler(axes,theta,degrees=True).as_matrix()
            choices=fitting.frames(self.pts,self.pts@r.T+1,self.w[0])
            self.assertIn('H2',choices)
            for m in choices.values():
                np.testing.assert_allclose(m,r,atol=1e-7)
                self.assertAlmostEqual(np.linalg.det(m),1)
        self.assertFalse(fitting.frames(self.pts,self.pts,np.zeros(12)))

    def test_nonfinite(self):
        self.uv[0,0,0]=float('nan')
        with self.assertRaises(ValueError):
            self.raw()

    def test_metric_gradient_and_outlier(self):
        j=torch.zeros((55,3),dtype=torch.float64,requires_grad=True)
        p=torch.zeros((12,3),dtype=torch.float64)
        p[0,1]=.01
        p[1,1]=1.
        p[2,1]=float('nan')
        f=lambda x:fitting.loss3(x,p,torch.ones(12))
        f(j).backward()
        self.assertGreater(abs(j.grad[16,1]),abs(j.grad[17,1]))
        self.assertTrue(torch.isfinite(j.grad).all())
        e=torch.zeros_like(j)
        e[16,1]=1e-6
        self.assertAlmostEqual(j.grad[16,1].item(),((f(j+e)-f(j-e))/2e-6).item(),places=6)

    def test_calibration(self):
        net=cp2.SharedCalibrator().eval()
        self.assertEqual(sum(x.numel() for x in net.parameters()),963)
        x=net(torch.zeros((36,26))).detach().numpy().reshape(3,12,3)
        a=self.raw()
        frames=[cp2.torso_frame(u,v) for u,v in zip(self.uv,a.valid)]
        np.testing.assert_equal(cp2.apply_predictions(a,frames,x).uv_px,a.uv_px)
        x[...,0]=1
        b=cp2.apply_predictions(a,frames,x)
        np.testing.assert_allclose(np.linalg.norm(b.uv_px-self.uv,axis=-1),np.repeat([[.2*frames[0]['length_px']],[0],[.2*frames[2]['length_px']]],12,axis=1))

    def test_missing_assets(self):
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            pipeline.assets(Path(d),True)

    def test_boundary(self):
        with self.assertRaises(SystemExit):
            pipeline.main(['--pipeline','general','--case','none','--asset-root','.',
                           '--output',str(Path(__file__).parent/'rejected')])

    def test_inadequate_views_cannot_borrow_opposite_side(self):
        from types import SimpleNamespace
        points=torch.zeros(55,3,dtype=torch.float64)
        points[g1.JOINT_IDS]=torch.tensor(self.pts)
        body=SimpleNamespace(rest_joints=points)
        self.w[:2,10]=0
        data=consistency.reconstruct(self.raw(),body)[2]
        self.assertFalse(data['valid_3d'][10])
        self.assertTrue(np.isnan(data['points_m'][10]).all())
        self.assertTrue(data['valid_3d'][11])
        self.assertFalse(data['support_views'][10].any())
