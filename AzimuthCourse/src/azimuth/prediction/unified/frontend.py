"""Read registered RGB images through the frozen whole-body observation chain."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from ._core.contact_data import read, tensor_evidence
from ._core.dwpose import DWPose
from ._core.frontend_quality import POINT_INDICES, POINT_NAMES, quality_of
from ._core.keypoint_observation import observation
from ._core.local_calibration import predict_rows, validate_local_checkpoint
from ._core.triangulation import group, local_cameras
from .evidence_contract import verify_frontend_assets


def _asset_file(assets, name):
    if hasattr(assets, "path") and callable(assets.path):
        return Path(assets.path(name))
    attr = {
        "config.json": "config", "dw-ll_ucoco_384.onnx": "dwpose",
        "local.pt": "local", "local_constants.json": "local_constants",
        "yolox_l.onnx": "yolox",
    }[name]
    if hasattr(assets, attr):
        return Path(getattr(assets, attr))
    return Path(assets) / name


class Frontend:
    def __init__(self, assets, threshold, *, local_checkpoint=None):
        verify_frontend_assets(assets)
        if threshold != read(_asset_file(assets, "config.json"))["keypoint_confidence_min"]:
            raise ValueError("Expected the frozen Unified v1 frontend confidence cutoff")
        self.threshold = threshold
        cv2.setNumThreads(2)
        self.detector = DWPose(
            detector_path=_asset_file(assets, "yolox_l.onnx"),
            pose_path=_asset_file(assets, "dw-ll_ucoco_384.onnx"),
        )
        self.constants = read(_asset_file(assets, "local_constants.json"))
        checkpoint_path = (Path(local_checkpoint).resolve() if local_checkpoint is not None
                           else _asset_file(assets, "local.pt"))
        self.local_checkpoint, self.local_checkpoint_identity = validate_local_checkpoint(
            checkpoint_path, expected_constants=self.constants, expected_mode="local")
        self.local_invocation_count = 0

    def _observe(self, views, camera, *, image_bytes=None):
        source = views / camera["image"] if image_bytes is None else BytesIO(image_bytes)
        with Image.open(source) as image:
            if image.size != (camera["width"], camera["height"]):
                raise ValueError(f"Native RGB and camera dimensions disagree at {camera['id']}")
            rgb = np.asarray(image.convert("RGB"))
        result = self.detector.infer(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        coordinates, scores = result[:2] if result is not None else (None, None)
        if result is not None:
            values = np.column_stack((coordinates, scores))
            if values.shape != (133, 3) or not np.isfinite(values).all():
                raise ValueError(f"Invalid DWPose output at {camera['id']}")
        points = {
            name: observation(coordinates, scores, index, camera, self.threshold)
            for name, index in zip(POINT_NAMES, POINT_INDICES, strict=True)
        }
        return dict(camera_id=camera["id"], points=points)

    def calibrate(self, triplet, observations):
        views, raw, world = triplet.views, triplet.records, triplet.world
        cameras = local_cameras(raw, {"world_from_furniture": world.tolist()})
        fused = group(cameras, observations, POINT_NAMES)
        camera_centers = {}
        for camera in raw:
            rotation, translation = np.asarray(camera["R"], dtype=float), np.asarray(camera["t"], dtype=float)
            center_world = -rotation.T @ translation
            camera_centers[camera["id"]] = world[:3, :3].T @ (center_world - world[:3, 3])
        asset = triplet.asset
        row = dict(
            id=views.name, anchor=str(views), camera_ids=list(triplet.camera_ids), bank=triplet.bank,
            camera_centers_furniture_m=camera_centers, point_names=list(POINT_NAMES),
            points_m=[xyz if valid else [0., 0., 0.] for xyz, valid in zip(fused["xyz_m"], fused["valid"], strict=True)],
            quality=[quality_of(fused["points"][name], observations, name) for name in POINT_NAMES],
            fused_diagnostics={
                name: {key: value for key, value in details.items() if key != "candidates"}
                for name, details in fused["points"].items()
            },
            floor_z_m=asset["floor_z"], seat_z_m=asset["seat_contact"]["z"],
        )
        prediction, = predict_rows([row], getattr(self, "calibration_mode", "local"), self.constants, self.local_checkpoint)
        self.local_invocation_count += 1
        return tensor_evidence(prediction, row), dict(observations=observations, fused=fused, calibrated=prediction)

    def read(self, triplet):
        raw = triplet.records
        cameras = local_cameras(raw, {"world_from_furniture": triplet.world.tolist()})
        observations = [self._observe(triplet.views, camera, image_bytes=data)
                        for camera, data in zip(cameras, triplet.rgb_bytes, strict=True)]
        return self.calibrate(triplet, observations)
