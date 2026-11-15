"""Load aligned RGB photographs, chair-frame camera calibration, and SMPL-X targets."""

from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..body import load_pose
from ..case import load_cameras, read_json

IMAGE_WIDTH = 192
IMAGE_HEIGHT = 144
DEFAULT_IMAGE_SIZE = (IMAGE_WIDTH, IMAGE_HEIGHT)
CAMERA_FEATURE_COUNT = 16
PILOT_SPLITS = ("train", "validation", "test")


def _validate_image_size(size):
    if (not isinstance(size, (tuple, list)) or len(size) != 2
            or any(type(dimension) is not int or dimension < 1 for dimension in size)):
        raise ValueError("image_size must contain positive integer width and height")
    return tuple(size)


def checkpoint_image_size(checkpoint):
    """Return a checkpoint's (width, height), using the legacy size when absent."""
    return _validate_image_size(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE))


def load_example(case_dir, pose_path=None, image_size=DEFAULT_IMAGE_SIZE):
    """Load calibrated RGB images at (width, height) and optionally load pose labels."""
    image_size = _validate_image_size(image_size)
    case_dir = Path(case_dir)
    images = []
    camera_features = []
    for camera in load_cameras(case_dir):
        # Decode paths already checked by load_cameras. Preserve the complete
        # image because whole-frame normalized intrinsics describe this view.
        with Image.open(case_dir / "images" / f"{camera.id}.png") as image:
            resized = image.convert("RGB").resize(image_size, Image.Resampling.LANCZOS)
            rgb = np.asarray(resized, dtype=np.float32)
        images.append((rgb.transpose(2, 0, 1) / 127.5) - 1.0)

        intrinsics = camera.K
        camera_features.append(np.r_[
            camera.R.reshape(-1), camera.t,
            intrinsics[0, 0] / camera.width,
            intrinsics[1, 1] / camera.height,
            intrinsics[0, 2] / camera.width,
            intrinsics[1, 2] / camera.height,
        ])
    example = {
        "images": torch.from_numpy(np.stack(images)),
        "cameras": torch.from_numpy(np.asarray(camera_features, dtype=np.float32)),
    }
    if pose_path is not None:
        pose, translation = load_pose(pose_path)
        example["pose"] = torch.from_numpy(pose)
        example["transl"] = torch.from_numpy(translation)
    return example


def pilot_partition(project):
    """Use the recorded base-pose split without treating related views as examples."""
    project = Path(project)
    training = project / "data" / "training"
    split = read_json(training / "pilot" / "manifest.json")["split"]
    if set(split) != set(PILOT_SPLITS):
        raise ValueError("Expected train, validation, and test in the pilot split")
    all_ids = [case_id for name in PILOT_SPLITS for case_id in split[name]]
    expected_ids = {f"pilot_{i:03d}" for i in range(1, 13)}
    if set(all_ids) != expected_ids or len(all_ids) != len(expected_ids):
        raise ValueError("Each of the 12 pilot poses must occur once in the split")
    if "pilot_006" not in split["test"]:
        raise ValueError("Keep pilot_006 with its head-turn derivative in evaluation")

    cases = project / "data" / "cases"
    geometry = training / "pilot_geometry"
    result = {}
    for name in PILOT_SPLITS:
        pairs = []
        for case_id in split[name]:
            case_dir = cases / case_id
            pose_path = geometry / f"{case_id}_pose.npz"
            for path in (case_dir / "cameras.json", pose_path):
                if not path.is_file():
                    raise FileNotFoundError(path)
            pairs.append((case_dir, pose_path))
        if not pairs:
            raise ValueError(f"Pilot split is empty: {name}")
        result[name] = pairs
    return result

