import unittest

import numpy as np

from interaction_generation.b_fold_audit import pair_geometry, topology_index, winding_number, audit_pairs


BOX = np.array([[-1.,-1.,-1.],[1.,-1.,-1.],[1.,1.,-1.],[-1.,1.,-1.],
                [-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]])*.02
FACES = np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],[0,1,5],[0,5,4],
                  [1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])


class FoldAuditTests(unittest.TestCase):
    def test_oriented_closed_box_winding_inside_and_outside(self):
        np.testing.assert_allclose(winding_number([[0.,0.,-.01],[0.,0.,.01]], BOX[FACES]), [1.,0.],
                                   atol=1.e-12)

    def test_finite_directional_depth_and_intersection_for_six_advances(self):
        for depth in (.25,.5,1.,2.,5.,10.):
            first = np.array([[.006,-.004,-depth/1000],[.008,-.004,.012],[.006,.002,.012]])
            result = pair_geometry(first, BOX[FACES[2]])
            with self.subTest(depth=depth):
                self.assertEqual(result['intersection'], 'segment')
                self.assertAlmostEqual(result['first_into_second']['max_depth_mm'], depth, places=7)
                self.assertGreater(result['intersection_length_mm'], 0.)

    def test_surface_only_crossing_retained_even_when_receivers_are_open(self):
        v = np.array([[0.,0.,0.],[.02,0.,0.],[0.,.02,0.],
                      [.006,-.01,-.005],[.006,.02,-.005],[.006,.005,.020]])
        faces = [[0,1,2],[3,4,5]]
        result = audit_pairs(v, faces, [1]*3+[2]*3, [(0,1)], [(1,2)])['pairs'][0]
        self.assertEqual(result['geometry']['intersection'], 'segment')
        self.assertEqual(result['winding_evidence'], 'no_inner_vertex_observed')
        self.assertEqual(result['inside'][0]['status'], 'unknown')
        self.assertTrue(result['frozen_blocker'])

    def test_winding_distinguishes_inside_vertex_and_bad_orientation(self):
        triplet = np.array([[.006,-.004,-.005],[.008,-.004,.012],[.006,.002,.012]])
        v = np.vstack((BOX, triplet))
        f = np.vstack((FACES, [8,9,10]))
        labels = [1]*8+[2]*3
        result = audit_pairs(v,f,labels,[(2,12)],[(1,2)])['pairs'][0]
        self.assertEqual(result['inside'][1]['states'], ['inside','outside','outside'])
        flipped = f.copy()
        flipped[0] = flipped[0, ::-1]
        result = audit_pairs(v,flipped,labels,[(2,12)],[(1,2)])['pairs'][0]
        self.assertEqual(result['inside'][1]['status'], 'unknown')

    def test_cache_uses_topology_and_vertex_labels_never_pose_coordinates(self):
        labels = np.zeros(8,dtype=int)
        a = topology_index(FACES, labels)
        b = topology_index(FACES.copy(), labels.copy())
        self.assertIs(a,b)
        self.assertNotEqual(a.key, topology_index(FACES[:, ::-1], labels).key)
        self.assertNotEqual(a.key, topology_index(FACES, labels+1).key)
        self.assertFalse(a.faces.flags.writeable)
        self.assertFalse(a.segments[0].flags.writeable)

    def test_coplanar_overlap_has_area_and_no_depth(self):
        triangle = BOX[FACES[2]]
        result = pair_geometry(triangle,triangle+.001*(triangle.mean(axis=0)-triangle))
        self.assertEqual(result['intersection'], 'coplanar_area')
        self.assertEqual(result['max_local_depth_mm'], 0.)
        self.assertGreater(result['intersection_area_mm2'], 0.)

    def test_projection_alone_does_not_report_penetration_depth(self):
        triangle = BOX[FACES[2]]
        result = pair_geometry(triangle-[0.,0.,.001],triangle)
        self.assertEqual(result['intersection'], 'disjoint')
        self.assertIsNone(result['max_local_depth_mm'])
