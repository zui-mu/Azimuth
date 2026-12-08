import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image

from ..asset_contract import sha256
from ..camera.track import INTRINSICS
from ..dataset.l5_contract import digest
from ..training.wholebody_eval import InferencePolicyError, infer
from .static_optics import OpticsError, WorkView, camera_from_static_record, legacy_optics, mask_quality


def record(width, height, fx, fy, cx, cy, name="a"):
    return dict(id=name, width=width, height=height, K=[[fx,0,cx],[0,fy,cy],[0,0,1]],
                R=np.eye(3).tolist(), t=[0.,0.,1.], pixel_from_source=np.eye(3).tolist(),
                distortion=[0.]*5)


class StaticOpticsTests(unittest.TestCase):
    def test_projection_and_roundtrip_at_fixed_extrinsics(self):
        points = [[0.,0.,2.], [.2,-.3,3.], [-.42,.17,1.6]]
        cases = [(512,384,423.822211,423.822211,256.,192.), (1920,1080,1400.,1550.,700.,508.),
                 (1080,1920,940.,1650.,530.,1078.), (420,620,300.,880.,165.,530.)]
        for args in cases:
            with self.subTest(camera=args):
                view=WorkView.create(record(*args))
                native=camera_from_static_record(view.native)
                work=camera_from_static_record(view.work)
                for point in points:
                    uv,z=native.project(point)
                    projected,depth=work.project(point)
                    self.assertEqual(z,depth)
                    np.testing.assert_allclose(view.pixels(uv),projected,atol=1e-9,rtol=0)
                    np.testing.assert_allclose(projected/view.H.diagonal()[:2],uv,atol=1e-9,rtol=0)
                    np.testing.assert_allclose(work.ray(projected),native.ray(uv),atol=1e-12,rtol=0)

    def test_old_predicate_preserves_exact_tolerance_and_distortion_gate(self):
        row=record(1280,720,INTRINSICS[0,0],INTRINSICS[1,1],640,360)
        old=[row,dict(row,id="b"),dict(row,id="c")]
        self.assertTrue(legacy_optics(old))
        old[0]=record(1280,720,1137.78,1137.78,640,360)
        self.assertFalse(legacy_optics(old))
        row["distortion"][1]=.1
        self.assertFalse(legacy_optics(old))
        with self.assertRaisesRegex(OpticsError,"unsupported_distortion"):
            camera_from_static_record(row)

    def test_mask_excludes_rounded_canvas_padding_and_clipped_landmarks(self):
        row=record(11,9,1100,1000,5.,4.)
        view=WorkView.create(row)
        mask=np.ones((9,11),bool)
        work=view.mask_to_work(mask)
        np.testing.assert_array_equal(work,view.valid_at(view.work["width"],view.work["height"]))
        self.assertFalse(work[-1,-1])
        mask[:]=0
        mask[0,0]=True
        quality=mask_quality(view,mask,view.pixels([[-1,0],[0,0]]))
        self.assertEqual(quality["valid_keypoints_near_mask"],1)
        self.assertFalse(quality["included"])

    def test_bad_static_jobs_write_rejected_receipt_before_render_or_compile(self):
        import json

        with TemporaryDirectory() as temporary:
            folder=Path(temporary)
            source=folder/"source.png"
            Image.new("RGB",(64,48)).save(source)
            cad=folder/"cad.obj"
            cad.write_text("mesh",encoding="ascii")
            rows=[record(64,48,500.,460.,30.,25.,str(i)) for i in range(3)]
            seal=dict(cameras=rows, rgb_sha256=[sha256(source)]*3, cad_sha256=sha256(cad))
            job=dict(seal,camera_sha256=digest(seal),rgb=[str(source)]*3,
                     empty_rgb=[str(source)]*3,empty_sha256=[sha256(source)]*3,
                     cad=str(cad),surfaces=str(cad),surface_sha256=sha256(cad))
            wrong_size=[dict(rows[0],width=65),*rows[1:]]
            skew=record(64,48,500.,460.,30.,25.,"0")
            skew["K"][0][1]=1.
            distortion=dict(rows[0],distortion=[.1]+[0.]*4)
            for reason,changes in (
                ("missing_matched_empty_rgb",{"empty_rgb":None}),
                ("rgb_dimensions_mismatch",{"cameras":wrong_size}),
                ("invalid_pinhole_intrinsics_or_skew",{"cameras":[skew,*rows[1:]]}),
                ("unsupported_distortion",{"cameras":[distortion,*rows[1:]]}),
                ("Invalid camera and CAD binding hash",{"cameras":[dict(rows[0],K=[[501,0,30],[0,460,25],[0,0,1]]),*rows[1:]]}),
            ):
                out=folder/f"output-{len(list(folder.glob('output-*')))}"
                with self.subTest(reason=reason), \
                     patch("video_guided_pose.training.wholebody_eval.render_backgrounds") as render, \
                     patch("video_guided_pose.training.wholebody_eval.compile_runtime") as compile_runtime:
                    with self.assertRaisesRegex(InferencePolicyError,reason):
                        infer(dict(job,**changes),None,out,False,output_stage="baseline")
                    render.assert_not_called()
                    compile_runtime.assert_not_called()
                    receipt=json.loads((out/"inference.json").read_text(encoding="utf8"))
                    self.assertEqual(receipt["status"],"rejected_input")
                    self.assertEqual(receipt["reason"],reason)
