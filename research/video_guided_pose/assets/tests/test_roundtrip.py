import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from video_guided_pose.asset_contract import (
    AssetError, asset_identity, check_identity, placement_matrix, transform_points,
    validate_manifest, validate_rigid_transform,
)
from video_guided_pose.assets.roundtrip import position_error, read_table_obj


class AssetContractTests(unittest.TestCase):
    def test_noncentral_rigid_roundtrip_and_double_placement(self):
        points = np.array([[.1, .25, .4], [1.2, .25, .4], [.1, .52, .4]])
        matrix = placement_matrix()
        placed = transform_points(matrix, points)
        np.testing.assert_allclose(transform_points(np.linalg.inv(matrix), placed), points, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(placed[1] - placed[0]), 1.1)
        self.assertGreater(position_error(placed, transform_points(matrix, placed))["max_mm"], 1.)

    def test_units_axis_reflection_and_nonfinite_are_distinct_input_errors(self):
        for diagonal in ([1000, 1000, 1000, 1], [-1, 1, 1, 1], [1, np.nan, 1, 1]):
            with self.assertRaisesRegex(AssetError, "rigid"):
                validate_rigid_transform(np.diag(diagonal), "placement")
        with self.assertRaisesRegex(AssetError, "schema_version"):
            validate_manifest({"schema_version": "2.0"})
        with self.assertRaisesRegex(AssetError, "units"):
            validate_manifest({"schema_version": "1.0", "units": {"length": "mm"}})

    def test_identity_hashes_content_and_rejects_missing_or_drifted_asset(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "table.obj"
            path.write_bytes(b"asset")
            entry = asset_identity(path, "table")
            check_identity(path, entry)
            path.write_bytes(b"other")
            with self.assertRaisesRegex(AssetError, "SHA-256"):
                check_identity(path, entry)
            with self.assertRaisesRegex(AssetError, "missing"):
                check_identity(path.with_name("missing.obj"), entry)

    def test_obj_preserves_vertex_order_and_face_indices(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "cad.obj"
            path.write_text("v 0 0 0\nv 0.8 0 0\nv 0 0.4 0\nf 3 1 2\n", encoding="utf-8")
            vertices, faces = read_table_obj(path)
            np.testing.assert_array_equal(vertices[1], [.8, 0., 0.])
            np.testing.assert_array_equal(faces, [[2, 0, 1]])

    def test_absolute_geometry_measurement_exposes_global_offsets(self):
        got = position_error(np.array([[.01, 0., 0.], [.002, 0., 0.]]), np.zeros((2, 3)))
        self.assertEqual(got["max_mm"], 10.)
        self.assertEqual(got["worst_index"], 0)
        json.dumps(got, allow_nan=False)
