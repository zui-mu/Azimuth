"""P6E reference controls replay calibrated RGB, with their synthetic person masks."""
import unittest

import cv2
import numpy as np

from interaction_generation.cad_reregistration import register_view
from interaction_generation.camera_registration import project
from interaction_generation.p4_stage2_pilot import AUDIT, _read
from interaction_generation.p5b_route_a import read_camera, triangulated
from interaction_generation.p6b_kit import SIZE, _image, table_inputs
from interaction_generation.p6b_runtime import grouped_gate


class CalibratedTableControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kit = AUDIT/'p6b-real-ai-dev-kit-20261201T150227Z-p6c'
        cls.dev = AUDIT/'p6b-table-brace-slice-20261201T092047Z'/'development-locked'
        cls.cameras = _read(cls.kit/'kit.lock.json')['cameras']
        _, cls.cad, _ = table_inputs()

    def evaluate(self, index=0, name='normal_valid', transform=None):
        camera = self.cameras[index]
        view = camera['id']
        folder = self.kit/'calibration'
        empty = _image(folder/f'{view}-empty.png')
        normal = _image(self.dev/'rgb'/f'{view}.png')
        person = np.any(normal != empty, axis=2)
        with np.load(folder/f'{view}-cad.npz') as packed:
            mask, rim = packed['silhouette'], packed['rim']
        rgb = normal if index else _image(self.dev/'controls'/f'{name}.png')
        if name == 'interaction_edge_occluded':
            person |= cv2.dilate(rim.astype('uint8'), np.ones((37,37), 'uint8')).astype(bool)
        if transform is not None:
            matrix = transform[:2].copy()
            matrix[:, 2] += (matrix[0,0]-1)*.5  # corner K to OpenCV centres
            rgb = cv2.warpAffine(rgb, matrix, SIZE, flags=cv2.INTER_NEAREST, borderValue=tuple(map(int,empty[0,0])))
            person = cv2.warpAffine(person.astype('uint8'), matrix, SIZE, flags=cv2.INTER_NEAREST).astype(bool)
        original = rgb.copy()
        eff, _, _, gate, receipt = register_view(rgb, person, self.cad, camera, mask, rim)
        np.testing.assert_array_equal(original,rgb)
        return eff, gate, receipt

    def test_original_controls(self):
        for name,status in [('normal_valid','pass'), ('interaction_edge_warped','reject'),
                            ('interaction_edge_occluded','insufficient_evidence')]:
            with self.subTest(name=name):
                _,gate,_ = self.evaluate(name=name)
                self.assertEqual(gate['status'],status)

    def test_similarity_recovers_camera_and_metric_point(self):
        point = np.array([.12,-.22,.86])
        cams, observations, gates = [], {}, []
        for i, camera in enumerate(self.cameras):
            matrix = np.array([[.88,0.,35.+3*i],[0.,.88,25.-4*i],[0.,0.,1.]])
            eff, gate, rec = self.evaluate(index=i,transform=matrix)
            gates.append(gate)
            if i==0:
                self.assertEqual(gate['status'],'pass',gate)
            self.assertAlmostEqual(rec['scale'],.88,delta=.012)
            np.testing.assert_allclose(rec['translation_px'],matrix[:2,2],atol=3.5)
            truth = {**camera,'K':(matrix@camera['K']).tolist()}
            uv=project([point],truth)[0]
            cams.append(read_camera(eff))
            observations[camera['id']] = uv, np.ones(1), None
        result=triangulated(cams, observations, [0])[0]['point_m']
        self.assertIsNotNone(result)
        self.assertLess(np.linalg.norm(point-result),.01)
        self.assertEqual(grouped_gate(gates), 'pass',
                         [(g['status'], g['reasons']) for g in gates])

    def test_similarity_preserves_local_warp_rejection(self):
        m=np.array([[.88,0.,35.],[0.,.88,25.],[0.,0.,1.]])
        _, gate, _=self.evaluate(name='interaction_edge_warped',transform=m)
        self.assertEqual(gate['status'],'reject',gate)
