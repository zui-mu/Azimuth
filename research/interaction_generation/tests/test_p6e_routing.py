"""Route synthetic observations through the pilot without model inference or search."""
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from PIL import Image

from interaction_generation import p6b_runtime as runtime, p6b_slice as slice_, p6d_pilot as pilot
from unified_v1 import runtime as frontend
from unified_v1._core import dwpose


class RegistrationRoutingTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.audit = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.workspace = self.audit/'p6d-real-ai-workspace-test'
        self.workspace.mkdir()
        pilot._write(self.workspace/'registration.json', {'simulated': False})
        self.formal = self.audit/'p6e-real-ai-reregister-test-run'
        self.method = self.formal/'set_01'/'slice'/'neutral'/'A_single'
        self.edits = self.audit/'edits.json'
        self.diagnostic = self.audit/'p6e-keypoint-diagnostic-test'
        self.original = [
            dict(id=v, width=64, height=48, K=[[40,0,32],[0,40,24],[0,0,1]],
                 R=np.eye(3).tolist(), t=[x,0,4]) for v,x in zip(pilot.VIEWS, (-1,0,1))
        ]
        self.effective = [dict(c, K=[[40,0,37],[0,40,24],[0,0,1]]) for c in self.original]
        self.receipts = {v: {'source_view': v} for v in pilot.VIEWS}
        self.foreground = np.zeros((48,64), bool)
        self.mask = np.zeros_like(self.foreground)
        self.mask[3:8, 5:14] = True
        self.rim = np.zeros_like(self.mask)
        self.rim[7, 5:14] = True

        def register(rgb, person, cad, camera, mask, rim, *, detection):
            self.assertIs(cad, self.cad)
            self.assertIs(person, self.foreground)
            np.testing.assert_array_equal(mask, self.mask)
            np.testing.assert_array_equal(rim, self.rim)
            self.assertEqual((mask.dtype, rim.dtype), (bool, bool))
            index = pilot.VIEWS.index(camera['id'])
            self.assertEqual(detection[0].shape, (133, 2))
            self.assertEqual(camera, self.original[index])
            return (self.effective[index], np.roll(mask, 10, axis=0), np.roll(rim, 10, axis=0),
                    dict(status='pass', global_metrics={'iou': 1}), self.receipts[camera['id']])

        self.register = Mock(side_effect=register)
        stack.enter_context(patch.dict(sys.modules, {
            'interaction_generation.cad_reregistration': SimpleNamespace(register_view=self.register)}))
        for module, name, value in (
            (pilot, 'AUDIT', self.audit), (pilot, 'snapshot', self.snapshot),
            (pilot, 'configure_threads', lambda: None),  # CLI calls share one test process.
            (frontend, 'ASSETS', self.audit), (runtime, 'foreground', lambda *args: self.foreground),
            (slice_, 'SHAPES', ('neutral',)), (slice_, 'RUN_ARMS', {'A_single': 1}),
        ):
            stack.enter_context(patch.object(module, name, value))
        for filename in (dwpose.DETECTOR_NAME, dwpose.POSE_NAME):
            (self.audit/filename).write_bytes(b'test weights')
        self.cad = SimpleNamespace(nearest=lambda xyz, region: SimpleNamespace(distance_m=np.abs(xyz[:,0])))
        source = {'model': {'model_sha256': 'fixture'}}
        for module in (pilot, slice_):
            stack.enter_context(patch.object(module, 'table_inputs', return_value=(None,self.cad,source)))
            stack.enter_context(patch.object(module, 'load_kit', return_value={'cameras': self.original}))
        for module in (pilot, slice_, runtime):
            stack.enter_context(patch.object(module, '_load_scorer', return_value=(None,None)))

        def detect(bgr):
            index = int(bgr[0,0,0])
            # A point at the world origin seen by the three shifted principal points.
            xy = np.tile([27+10*index,24.], (133,1))
            return xy, np.ones(133), np.array([1,1,63,47])

        stack.enter_context(patch.object(dwpose, 'DWPose', return_value=SimpleNamespace(infer=detect)))
        atlas = {f'{side}_{part}':np.arange(3) for side in ('left','right') for part in ('palm','sole')}
        body = SimpleNamespace(betas=SimpleNamespace(numpy=lambda: np.zeros(10)))
        stack.enter_context(patch.object(runtime, '_body_runtime', return_value=(body,atlas,None)))
        self.seed = stack.enter_context(patch.object(runtime, 'body_seed', return_value=(0,0,{})))
        stack.enter_context(patch.object(runtime, 'retarget', return_value=(0,0,{})))
        self.trial = stack.enter_context(patch.object(runtime, '_runtime_trial', return_value=(
            {'name':'raw', 'failure':'boundary_funnel'}, None)))

    def snapshot(self, workspace, output):
        slot = output/'set_01'/'p6b-real-ai-dev-kit-input'
        (slot/'calibration').mkdir(parents=True)
        (slot/'rgb').mkdir()
        for i, view in enumerate(pilot.VIEWS):
            pixels = Image.new('RGB', (64,48), (i,i,i))
            pixels.save(slot/'rgb'/f'{view}.png')
            pixels.save(slot/'calibration'/f'{view}-empty.png')
            np.savez(slot/'calibration'/f'{view}-cad.npz', silhouette=self.mask, rim=self.rim)
        pilot._write(slot/'kit.lock.json', {'cameras': self.original})
        slots = {s:{'status':'pending'} for s in pilot.SETS}
        slots['set_01'] = {'status':'ready', 'sealed_intent_sha256':None}
        pilot._write(output/'input-registration.json', dict(workspace=str(workspace), slots=slots))
        return slots

    def run_formal(self):
        pilot.main(['run', '--workspace', str(self.workspace), '--output', str(self.formal),
                    '--camera-reregister'])

    def test_formal_routes_geometry_and_seals_each_view(self):
        self.run_formal()
        self.assertEqual(self.register.call_count, 3)
        self.assertEqual(pilot._read(self.method/'effective-cameras.json'), self.effective)
        self.assertEqual(pilot._read(self.method/'camera-registration.json'), self.receipts)
        row = pilot._read(self.method/'runtime.json')
        self.assertEqual(row['image_gate'], 'pass')
        np.testing.assert_allclose(row['core_wrist_3d'], np.zeros((2,3)), atol=1e-6)
        self.assertEqual(len(row['runtime_contacts']), 4)
        self.assertEqual(self.seed.call_args.args[1], self.effective)
        self.assertEqual(self.trial.call_args.args[6], self.effective)
        with Image.open(self.method/'01_main-gate.png') as overlay:
            self.assertEqual(overlay.getpixel((8,17)), (236,81,212))
            self.assertEqual(overlay.getpixel((8,13)), (0,232,222))
            self.assertEqual(overlay.getpixel((8,7)), (0,0,0))
        image = pilot._read(self.formal/'set_01'/'image-consistency.json')
        np.testing.assert_allclose(image['left_wrist']['consensus']['point_m'], [0,0,0], atol=1e-6)
        seal = pilot._read(self.formal/'completion.json')['paired_input_sha256']
        for filename in ('effective-cameras.json','camera-registration.json'):
            path = self.method/filename
            self.assertEqual(seal[str(path.relative_to(self.formal))], pilot._sha(path))
        lock = pilot._read(self.method.parents[1]/'input-lock.json')
        self.assertTrue({'cad_reregistration.py','p6e_rim.py'} <= lock['code'].keys())
        self.assertTrue(pilot._read(self.formal/'delivery.json')['camera_reregister'])

    def test_replay_uses_original_registration_gates_and_contacts(self):
        self.formal = self.audit/'p6f-real-ai-backend-test-run'
        self.method = self.formal/'set_01'/'slice'/'neutral'/'A_single'
        self.run_formal()
        config = pilot._read(self.formal/'set_01'/'diagnostic-keypoints.template.json')
        config['edits'] = {'01_main': {'right_elbow': [26,24]}}
        pilot._write(self.edits, config)
        command = ['run', '--workspace', str(self.workspace), '--output', str(self.diagnostic),
                   '--baseline', str(self.formal), '--diagnostic-keypoints', str(self.edits),
                   '--camera-reregister']
        self.register.side_effect = AssertionError('A keypoint edit cannot refit the camera')
        with patch.object(runtime, 'role_graph', return_value=(None, [])):
            pilot.main(command)
        trial = self.diagnostic/'trial'
        row = pilot._read(trial/'runtime.json')
        original = pilot._read(self.method/'runtime.json')
        self.assertEqual(row['gate_views'], original['gate_views'])
        self.assertEqual(row['runtime_contacts'], original['runtime_contacts'])
        for filename in ('effective-cameras.json','camera-registration.json'):
            self.assertEqual((trial/filename).read_bytes(), (self.method/filename).read_bytes())
        self.assertEqual(self.seed.call_args.args[1], self.effective)
        self.assertEqual(self.seed.call_args.args[2]['01_main'][0][8].tolist(), [26,24])
        self.assertFalse(pilot._read(self.diagnostic/'diagnostic.json')['included_in_delivery'])
        command[command.index(str(self.diagnostic))] += '-tampered'
        sha = pilot._sha
        with patch.object(pilot, '_sha', side_effect=lambda p: 'changed' if p.name == 'p6e_rim.py' else sha(p)):
            with self.assertRaisesRegex(ValueError, 'source changed'):
                pilot.main(command)
        pilot._write(self.method/'effective-cameras.json', self.original)
        with self.assertRaises(ValueError):
            pilot.main(command)

    def test_same_images_share_one_fit_across_methods_and_shapes(self):
        with patch.object(slice_, 'RUN_ARMS', pilot.RUN_ARMS), patch.object(slice_, 'SHAPES', pilot.SHAPES), \
                patch.object(runtime, 'load_body', return_value=(None,None)), \
                patch.object(runtime, '_prepare', return_value=(0,0)):
            self.run_formal()
        self.assertEqual(self.register.call_count, 3)
        first_cost = pilot._read(self.method/'runtime.json')['cost']['image_gate_s']
        for shape in pilot.SHAPES:
            for arm in pilot.RUN_ARMS:
                folder = self.method.parents[1]/shape/arm
                row = pilot._read(folder/'runtime.json')
                self.assertGreaterEqual(runtime.RegisteredViews.from_arm(folder, row).gate_seconds,
                                        first_cost - 1e-8)
                for filename in ('effective-cameras.json','camera-registration.json','01_main-gate.png'):
                    self.assertEqual((folder/filename).read_bytes(), (self.method/filename).read_bytes())

    def test_disabled_route_keeps_kit_camera_and_original_artifact_set(self):
        output = self.audit/'p6d-real-ai-run-test'
        with patch.object(runtime, 'measure', return_value=dict(status='pass', global_metrics={'iou':1})), \
                patch.object(cv2, 'setRNGSeed', wraps=cv2.setRNGSeed) as seed:
            pilot.run(self.workspace, output)
        self.register.assert_not_called()
        seed.assert_not_called()
        folder = output/'set_01'/'slice'/'neutral'/'A_single'
        self.assertNotIn('camera_reregister', pilot._read(folder/'runtime.json'))
        lock = pilot._read(folder.parents[1]/'input-lock.json')
        self.assertNotIn('camera_reregister', lock)
        self.assertNotIn('p6e_rim.py', lock['code'])
        self.assertFalse((folder/'effective-cameras.json').exists())
        self.assertFalse((folder/'camera-registration.json').exists())
        self.assertEqual(self.seed.call_args.args[1], self.original)

    def test_opt_in_foreground_is_independent_of_previous_opencv_work(self):
        samples = []
        def foreground(*args):
            samples.append(cv2.randu(np.empty((8,8), dtype=np.float32), 0, 1).copy())
            return self.foreground
        with patch.object(runtime, 'foreground', foreground):
            self.run_formal()
            cv2.randu(np.empty((16,16), dtype=np.float32), 0, 1)
            pilot.run(self.workspace, self.audit/'second', camera_reregister=True)
        self.assertEqual(len(samples), 6)
        for a,b in zip(samples[:3], samples[3:], strict=True):
            np.testing.assert_array_equal(a,b)

    def test_board_renders_each_method_with_its_own_effective_camera(self):
        rows = []
        cameras = [self.original, self.effective]
        for arm, expected in zip(('A_single','A_clean_multi'), cameras):
            folder = self.audit/'neutral'/arm
            folder.mkdir(parents=True)
            rows.append(dict(arm=arm, selected='raw', camera_reregister=True))
            pilot._write(folder/'effective-cameras.json', expected)
            pilot._write(folder/'selected-certificate.json', {})
        with patch.object(slice_, '_exact_visual', return_value=()), patch.object(
            slice_, '_render_pose', return_value=Image.new('RGB', (64,48))) as render:
            slice_._board(self.audit, None, None, self.original, [self.edits]*3, 'neutral', rows)
        self.assertEqual([c.args[2] for c in render.call_args_list],
                         [cam[i] for i in range(3) for cam in cameras for _ in range(2)])
