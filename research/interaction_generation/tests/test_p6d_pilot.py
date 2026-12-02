import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from interaction_generation import p6d_pilot as pilot
from interaction_generation.p6d_observations import PixelReplay, image_evidence, replace_pixels


class PilotTests(unittest.TestCase):
    def test_denominator_and_no_shadow_feedback(self):
        rows = [dict(shape=s, arm=a, image_gate='pass', score=dict(a_joint=True, b_joint=True))
                for s in pilot.SHAPES for a in pilot.RUN_ARMS]
        slots = {'set_01': rows, 'set_02': [], 'set_03': []}
        ledger = pilot.count_groups(slots)
        self.assertEqual((ledger['registered'], ledger['gate_pass'], ledger['a_joint_both_shapes']), (3, 1, 1))
        for row in rows:
            row['shadow'] = dict(override=False, right_palm_area=0)
        self.assertEqual(pilot.count_groups(slots), ledger)
        rows[-1]['score']['a_joint'] = False
        self.assertEqual(pilot.count_groups(slots)['a_joint_both_shapes'], 0)
        self.assertEqual(pilot.count_groups(slots)['b_joint_both_shapes'], 1)

    def test_missing_and_draft_intent(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.assertIsNone(pilot.read_annotation(root))
            pilot._write(root/'intent.json', pilot.intent_template())
            self.assertIsNone(pilot.read_annotation(root))

    def test_pixel_edit_changes_only_permitted_coordinate(self):
        cams = [dict(id='01_main', width=768, height=576)]
        raw = {'01_main': (np.zeros((133, 2)), np.ones(133), np.ones(4))}
        edited = replace_pixels(cams, raw, {'01_main': {'right_elbow': [55, 86]}})
        self.assertEqual(edited['01_main'][0][8].tolist(), [55, 86])
        self.assertFalse(raw['01_main'][0].any())
        np.testing.assert_equal(raw['01_main'][1], edited['01_main'][1])
        for value in ({'head': [1, 2]}, {'left_wrist': [800, 5]}):
            with self.assertRaises(ValueError):
                replace_pixels(cams, raw, {'01_main': value})

    def test_empty_and_incomplete_slots(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for state in ('pending','discarded'):
                self.assertEqual(pilot.slot_status(root,dict(status=state)),state)
            self.assertEqual(pilot.slot_status(root,dict(status='ready')),'incomplete_rgb')
            self.assertEqual(pilot.count_groups({s:[] for s in pilot.SETS})['gate_pass'],0)

    def test_sealed_intent_is_validated(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            form = pilot.intent_template()
            form.update(status='sealed',readings=[])
            pilot._write(root/'intent.json',form)
            with self.assertRaises(ValueError):
                pilot.read_annotation(root)
            form['readings'] = [dict(id='observed',clauses=[form['example']])]
            pilot._write(root/'intent.json',form)
            self.assertEqual(pilot.read_annotation(root),form['readings'])

    def test_loo_synthetic_geometry_and_missing_view(self):
        cams = []
        raw = {}
        gates = []
        for name, tx in zip(pilot.VIEWS,(-1,0,1)):
            k = np.array([[300,0,384],[0,300,288],[0,0,1]])
            cams.append(dict(id=name,K=k,R=np.eye(3),t=[tx,0,4],width=768,height=576))
            raw[name] = (np.tile([384+75*tx,288],(133,1)),np.ones(133),np.array([80,20,680,550]))
            gates.append(dict(view=name,global_metrics=True))
        class Cad:
            def nearest(self,points,region):
                from types import SimpleNamespace
                return SimpleNamespace(distance_m=np.zeros(len(points)))
        measured = image_evidence(cams,raw,gates,Cad())['left_wrist']
        self.assertEqual(measured['visible_count'],3)
        self.assertLess(max(measured['leave_one_out_drift_mm'].values()),1e-8)
        raw[pilot.VIEWS[0]] = None
        missing = image_evidence(cams,raw,gates,Cad())['left_wrist']
        self.assertEqual(missing['visible_count'],2)
        self.assertTrue(all(v is None for v in missing['leave_one_out_drift_mm'].values()))

    def test_diagnostic_preserves_roles_and_refuses_detector_drift(self):
        camera = dict(id='01_main',width=768,height=576)
        gates = [dict(view='01_main',global_metrics=True)]
        graph = [dict(body_part='right_palm',surface='table_top',role='support')]
        raw = {'01_main':(np.zeros((133,2)),np.ones(133),np.ones(4))}
        replay = PixelReplay(dict(gate_views=gates,runtime_contacts=graph),raw,
                             {'01_main':{'right_elbow':[50,80]}})
        result = replay.observations([camera],raw,raw,gates)
        self.assertEqual(replay.contacts,graph)
        self.assertEqual(result['01_main'][0][8].tolist(),[50,80])
        with self.assertRaises(ValueError):
            replay.observations([camera],{'01_main':None},raw,gates)

    def test_shadow_runs_after_formal_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pilot._write(root/'registration.json',dict(simulated=True))
            empty = {s:dict(status='pending') for s in pilot.SETS}
            def snapshot(folder,output):
                pilot._write(output/'input-registration.json',empty)
                return empty
            def observe(output,rows):
                self.assertEqual(pilot._read(output/'delivery.json')['registered'],3)
                return {'a_joint_both_shapes':3}
            with patch.object(pilot,'snapshot',snapshot), patch.object(pilot,'postprocess',observe):
                pilot.run(root,root/'results')
            self.assertEqual(pilot._read(root/'results'/'delivery.json')['a_joint_both_shapes'],0)
