import unittest

import numpy as np

from interaction_generation.image_directions import PinholeView, dwpose_directions, project_cad_triangles, register_pinhole_views
from interaction_generation.pose_priors import seated_recline_residual
from interaction_generation.solver import IMAGE_DIRECTION_WEIGHTS, SolverConfig, direction_attempts


class SingleImageDirectionsTest(unittest.TestCase):
    def test_low_confidence_and_occluded_ankle_drop_linked_directions(self):
        points = np.zeros((133, 2))
        for index, point in {5: (60, 20), 6: (90, 20), 7: (55, 40), 8: (95, 40), 9: (50, 60),
                             11: (60, 70), 12: (90, 70), 13: (60, 90), 14: (90, 90),
                             15: (60, 110), 16: (90, 110), 17: (55, 120), 20: (95, 120)}.items():
            points[index] = point
        scores = np.full(133, .9)
        scores[9] = .4
        overlay = np.array([[[57, 105], [63, 105], [60, 115]]], dtype=float)
        observations, dropped = dwpose_directions(points,scores,[160,160],[40,10,110,130],cad_triangles_xy=overlay)
        self.assertEqual(dropped["left_forearm"], "low_confidence")
        self.assertEqual(dropped["left_shin"], "possible_cad_occlusion")
        self.assertEqual(dropped["left_thigh"], "possible_cad_occlusion")
        self.assertEqual(dropped["hips"], "possible_cad_occlusion")
        kept = {item["segment"]: item for item in observations}
        self.assertIn("right_shin", kept)
        self.assertAlmostEqual(kept["right_shin"]["confidence"], .9)

    def test_recline_prior_is_heading_invariant_and_allows_small_motion(self):
        joints = np.zeros((3,55,3))
        joints[:,1] = [-.12,0,0]
        joints[:,2] = [.12,0,0]
        joints[:,12] = [[0,-.04,.5], [0,-.3,.5], [0,.3,.5]]
        results = seated_recline_residual(joints)
        self.assertEqual(results[0,0], 0)
        self.assertGreater(results[1,0], .1)
        self.assertEqual(results[2,0], 0)
        np.testing.assert_allclose(seated_recline_residual(joints @ [[0,1,0],[-1,0,0],[0,0,1]]), results)

    def test_retreat_is_opt_in_and_includes_full_retreat(self):
        self.assertFalse(SolverConfig().retreat_image_directions)
        self.assertEqual(IMAGE_DIRECTION_WEIGHTS, (1., .35, 0.))
        weights=direction_attempts(8)
        self.assertEqual(len(weights),8)
        self.assertEqual(weights[0],1.)
        self.assertIn(.35,weights[:-1])
        self.assertTrue(all(weight>0 for weight in weights[:-1]))
        self.assertEqual(weights[-1],0.)

    def test_pinhole_direction_includes_translation_depth_and_intrinsics(self):
        camera=PinholeView({"K":[[160,0,100],[0,100,80],[0,0,1]],
                            "R":np.eye(3),"t":[1,.4,2]})
        # Camera points (1,.4,2) and (2,.4,5) project to (180,100) and (164,88).
        pixels,valid=camera.project(np.array([[[0,0,0],[1,0,3]]],dtype=float))
        np.testing.assert_allclose(pixels, [[[180,100],[164,88]]])
        np.testing.assert_array_equal(valid, [[True,True]])
        np.testing.assert_allclose(camera.directions(pixels,valid,0,1), [[-.8,-.6]])

    def test_geometry_behind_camera_is_not_used_as_an_inverted_direction(self):
        camera=PinholeView({"K":np.eye(3),"R":np.eye(3),"t":[0,0,0]})
        pixels,valid=camera.project(np.array([[[0,0,.1],[1,1,-.1]]]))
        np.testing.assert_allclose(camera.directions(pixels,valid,0,1), [[0,0]])

    def test_registrations_are_keyed_by_view(self):
        main=dict(K=np.eye(3),R=np.eye(3),t=[0,0,2])
        side=dict(main,R=[[0,-1,0],[1,0,0],[0,0,1]])
        axes=np.eye(3)[:2]
        views=register_pinhole_views(["main","side"],axes,view_cameras={"side":side,"main":main})
        pose=np.array([[0,0,0],[1,0,0]])
        np.testing.assert_allclose(views["main"].directions(*views["main"].project(pose),0,1),[1,0])
        np.testing.assert_allclose(views["side"].directions(*views["side"].project(pose),0,1),[0,1])
        with self.assertRaisesRegex(ValueError,"each view_id"):
            register_pinhole_views(["main","side"],axes,view_camera=main)
        with self.assertRaisesRegex(ValueError,"IDs"):
            register_pinhole_views(["main","side"],axes,view_cameras={"main":main})

    def test_cad_face_crossing_camera_boundary_still_marks_occlusion(self):
        camera=dict(K=[[100,0,100],[0,100,100],[0,0,1]],R=np.eye(3),t=[0,0,0])
        vertices=[[-.4,-.05,1.],[.4,-.05,1.],[0.,-.5,-1.]]
        projected=project_cad_triangles(vertices,[[0,1,2]],camera)
        self.assertEqual(projected.shape,(2,3,2))
        points=np.zeros((133,2))
        points[[11,13,15,17]]=[[100,50],[100,75],[100,115],[116,128]]
        kept,dropped=dwpose_directions(points,np.ones(133),[200,200],[44,25,149,150],cad_triangles_xy=projected)
        self.assertEqual(dropped["left_shin"],"possible_cad_occlusion")
        self.assertNotIn("left_shin",{item["segment"] for item in kept})
