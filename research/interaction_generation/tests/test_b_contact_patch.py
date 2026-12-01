import unittest

import numpy as np

from interaction_generation.b_contact_patch import contact_patch, planar_patch, support_ranges
from interaction_generation.geometry import OriginalMesh, check_meshes


PLATE = np.array([[-.03,-.03,0.],[.03,-.03,0.],[.03,.03,0.],[-.03,.03,0.]])
FACES = np.array([[0,1,2],[0,2,3]])
SKIN = np.array([[-.015,-.01,.001],[.015,-.01,.001],[.015,.01,.001],[-.015,.01,.001]])
DOWN = FACES[:, ::-1]


class PlanarPatchTests(unittest.TestCase):
    def test_six_square_centimetres_across_seat_seam(self):
        result = planar_patch(SKIN, DOWN, PLATE[FACES], .002)
        self.assertAlmostEqual(result['cm2'], 6.)
        self.assertEqual(result['patch_count'], 1)
        self.assertAlmostEqual(result['largest_patch_cm2'], 6.)

    def test_large_triangle_crosses_height_window_and_refinement_is_equivalent(self):
        skin = np.array([[0.,0.,.001],[0.,.02,.019],[.02,0.,.019]])
        initial = planar_patch(skin, [[0,1,2]], PLATE[FACES], .010)
        split = np.vstack((skin, (skin + np.roll(skin,-1,axis=0))/2))
        refined = [[0,3,5],[3,1,4],[5,4,2],[3,4,5]]
        result = planar_patch(split, refined, PLATE[FACES], .010)
        self.assertAlmostEqual(initial['cm2'], .5)
        self.assertAlmostEqual(result['cm2'], initial['cm2'])
        self.assertEqual(result['patch_count'], 1)

    def test_disconnected_skin_islands_and_point_touches_stay_separate(self):
        skin = np.vstack((SKIN/2, SKIN/2+[.015,.010,0.]))
        result = planar_patch(skin, np.vstack((DOWN, DOWN+4)), PLATE[FACES], .002)
        self.assertEqual(result['patch_count'], 2)
        self.assertAlmostEqual(result['largest_patch_cm2'], 1.5)

    def test_finite_boundary_facing_and_height_negative_controls(self):
        for skin,f in ((SKIN+[.09,0.,0.],DOWN), (SKIN,FACES), (SKIN+[0.,0.,.002],DOWN)):
            with self.subTest(skin=skin.tolist(), faces=f.tolist()):
                self.assertEqual(planar_patch(skin, f, PLATE[FACES], .002)['cm2'], 0.)

    def test_non_declared_faces_do_not_contribute(self):
        skin = np.vstack((SKIN, SKIN+[.01,0.,0.]))
        edge = dict(body_part='left_palm', role='support', surface='top', samples=list(range(4)))
        result = contact_patch(skin, np.vstack((DOWN, DOWN+4)), [20]*4+[21]*4,
                               OriginalMesh(PLATE,FACES,{'top':[0,1]}), edge, {})
        self.assertAlmostEqual(result['curve']['2']['cm2'], 6.)

    def test_transverse_opposite_face_suppresses_thin_plate_through_fragment(self):
        cad_points = np.vstack((PLATE, PLATE+[0.,0.,-.002]))
        cad_faces = np.vstack((FACES, DOWN+4, [[0,4,5],[0,5,1],[1,5,6],[1,6,2],
                                             [2,6,7],[2,7,3],[3,7,4],[3,4,0]]))
        cad = OriginalMesh(cad_points, cad_faces, {'top':[0,1]})
        skin = np.array([[-.025,-.01,.001],[-.025,.01,.001],[-.005,-.01,-.003]])
        faces = np.array([[0,1,2]])
        proof = check_meshes(skin, faces, cad)
        self.assertGreater(planar_patch(skin,faces,PLATE[FACES],.002)['cm2'], 0.)
        edge = dict(body_part='left_palm', role='support', surface='top', samples=[0,1,2])
        result = contact_patch(skin, faces, [20]*3, cad, edge, proof)
        self.assertEqual(result['through_face_ids'], [0])
        self.assertEqual(result['curve']['2']['cm2'], 0.)

    def test_lp_same_group_floor_and_no_rays(self):
        rows = [dict(body_part=side, surface='ground', role='support', status='pass',
                     points_m=[[0.,0.,0.]], normals=[[0.,0.,1.]]) for side in ('left','right')]
        rows.append(dict(body_part='palm',surface='table',role='touch',status='pass'))
        result = support_ranges([0.,0.,.50], rows)
        self.assertEqual(result[0]['without_group_status'], 'pass')
        self.assertAlmostEqual(result[0]['min_normal_load_ratio'], .01)
        self.assertAlmostEqual(result[0]['max_normal_load_ratio'], .99)
        self.assertEqual(result[2]['status'], 'not_bearing_role')
        only = support_ranges([0.,0.,.50], rows[:1])[0]
        self.assertAlmostEqual(only['min_normal_load_ratio'], 1.)
        self.assertEqual(only['without_group_status'], 'uncertain')
