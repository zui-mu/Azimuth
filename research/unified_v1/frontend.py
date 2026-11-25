"""Read registered RGB images through the frozen whole-body observation chain."""

import cv2
import numpy as np
from PIL import Image
import torch

from ._core.contact_data import bank_for, decode_records, read, registration, tensor_evidence
from ._core.dwpose import DWPose
from ._core.frontend_quality import POINT_INDICES, POINT_NAMES, quality_of
from ._core.keypoint_observation import observation
from ._core.local_calibration import predict_rows
from ._core.triangulation import group, local_cameras


class Frontend:
    def __init__(self, assets, threshold):
        self.threshold = threshold
        cv2.setNumThreads(2)
        self.detector = DWPose(assets)
        self.constants = read(assets / "local_constants.json")
        self.local_checkpoint = torch.load(
            assets / "local.pt", map_location="cpu", weights_only=True,
        )

    def _observe(self, views, camera):
        with Image.open(views / camera["image"]) as image:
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

    def read(self, views, furniture, asset, camera_ids):
        ids, raw = decode_records(views, camera_ids)
        world = registration(views, asset)
        cameras = local_cameras(raw, {"world_from_furniture": world.tolist()})
        observations = [self._observe(views, camera) for camera in cameras]
        fused = group(cameras, observations, POINT_NAMES)
        camera_centers = {}
        for camera in raw:
            rotation, translation = np.asarray(camera["R"], dtype=float), np.asarray(camera["t"], dtype=float)
            center_world = -rotation.T @ translation
            camera_centers[camera["id"]] = world[:3, :3].T @ (center_world - world[:3, 3])
        row = dict(
            id=views.name, anchor=str(views), camera_ids=list(ids), bank=bank_for(furniture),
            camera_centers_furniture_m=camera_centers, point_names=list(POINT_NAMES),
            points_m=[xyz if valid else [0., 0., 0.] for xyz, valid in zip(fused["xyz_m"], fused["valid"], strict=True)],
            quality=[quality_of(fused["points"][name], observations, name) for name in POINT_NAMES],
            fused_diagnostics={
                name: {key: value for key, value in details.items() if key != "candidates"}
                for name, details in fused["points"].items()
            },
            floor_z_m=asset["floor_z"], seat_z_m=asset["seat_contact"]["z"],
        )
        prediction, = predict_rows([row], "local", self.constants, self.local_checkpoint)
        return tensor_evidence(prediction, row), dict(observations=observations, fused=fused, calibrated=prediction)
