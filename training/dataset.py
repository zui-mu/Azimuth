"""Bounded historical train-only supervision and frozen camera/image features."""
import json
from hashlib import sha256
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.nn.functional import adaptive_avg_pool2d

from azimuth.adapters.assets import AssetResolver, resolve_project_target, verify_loaded_source_root
from azimuth.camera.calibration import load_calibrated_view_set
from azimuth.camera.io import camera_vector
from azimuth.furniture.chair import load_chair
from azimuth.human.body import BodyModel, load_pose
from azimuth.perception.images import frames, normalize, observations
from azimuth.perception.locators import load_locator
from azimuth.perception.lower_body import encode_lower
from azimuth.perception.upper_body_net import decode_pixels
from azimuth.pipeline.candidate_replay import ROOT, REGISTRY, load_candidate, registry
from azimuth.pipeline.run_lock import sha256_file
from azimuth.refinement.mesh import MeshTraining

from .losses import Targets, forward

REGISTRY_DIGESTS = {
    "baf7b33bb49f110bbad52e7407b2fc572418fc5c8b77ebffb1748ec934376f1b",  # LF
    "4652cdf6e584f9ad023db65eeccbe7a3316698d6c296594f5e05731969cf22cd",  # CRLF
}
BASE = Path("outputs/training")
STUDIES = (("full_body_pose_study", "examples_train", "train", 96),
           ("combined_motion_study", "expanded", "expanded", 108))
LOCK = "3ef45cbbd2f82c1c824b1ffe7b2263d340e94b513423f0d9f13d0521c9eec4b5"


@dataclass(frozen=True)
class Dataset:
    ids: tuple
    tokens: torch.Tensor
    cameras: torch.Tensor
    targets: Targets

    def batch(self, draw):
        rows, styles, views = draw
        return (self.tokens[rows[:, None], styles[:, None], views],
                self.cameras[rows[:, None], views],
                Targets(**{k: v[rows] for k, v in vars(self.targets).items()}))


def training_assets(project):
    assets = AssetResolver.from_registry_file(REGISTRY, project_root=project, source_root=ROOT,
                                              access_policy="training")
    if assets.manifest.identity()["manifest_sha256"] not in REGISTRY_DIGESTS:
        raise ValueError("Unexpected training registry")
    verify_loaded_source_root(assets.context)
    return assets


def source(project):
    assets = registry(project)
    if assets.manifest.identity()["manifest_sha256"] not in REGISTRY_DIGESTS:
        raise ValueError("Unexpected candidate registry")
    pins, refs, model, normal = load_candidate(assets, "source")
    template = refs["smplx_neutral_template"]
    body = BodyModel(template.path, expected_sha256=template.ref.sha256).requires_grad_(False)
    mesh = MeshTraining(body, load_chair(refs["chair_cad"].path))
    return pins, refs, model.train().requires_grad_(True), normal, body, mesh


def checked_json(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("Historical training identity mismatch")
    return json.loads(raw)


class Corpus:
    """No caller-selected files, evaluation splits or arbitrary manifest hashes."""
    def __init__(self, assets):
        if assets.access_policy != "training":
            raise ValueError("Training supervision requires training policy")
        self.context = assets.context
        path = resolve_project_target(self.context, BASE / "combined_motion_study/results/development_sha256.json",
                                      label="training lock")
        self._lock = checked_json(path, LOCK)
        rows_by_study = []
        for study, index, split, count in STUDIES:
            root = BASE / study
            items = self._read(root / "references" / (index + ".json"))["examples"]
            rows = sorted((r for r in items if r["split"] == split), key=lambda r: r["id"])
            if len(rows) != count or len({r["family"] for r in rows}) != count // 6:
                raise ValueError("Wrong training population")
            rows_by_study.extend((root, row["id"]) for row in rows)
        self.rows = tuple(rows_by_study)
        if len({case for _, case in self.rows}) != 204:
            raise ValueError("Duplicate training ID")

    def _file(self, key):
        digest = self._lock[key.as_posix()]
        path = resolve_project_target(self.context, key, label="training input")
        if sha256_file(path) != digest:
            raise ValueError("Training asset identity changed")
        return path

    def _read(self, key):
        return checked_json(self._file(key), self._lock[key.as_posix()])

    def _views(self, root, case, style):
        key = root / "captures" / style / "cases" / case / "views"
        records = sorted(self._read(key / "cameras.json"), key=lambda r: r["id"])
        for record in records:
            self._file(key / record["image"])
        folder = self.context.project_root / key
        images = load_calibrated_view_set(folder, records, require_count=6, require_sorted_ids=True,
                                           require_rectified=True)
        rgb = frames(folder, records, images=images)
        _, lower, _, crop = observations(folder, records, images=images)
        return rgb, lower, crop, torch.stack([camera_vector(r) for r in records])

    @torch.no_grad()
    def compile(self, refs, body, mesh, *, families=None):
        """Optional prefix per study for parity checks, never a different split."""
        if families is not None and (type(families) is not int or not 1 <= families <= 16):
            raise ValueError("Expected 1–16 complete paired families")
        locator = load_locator(refs["upper_encoder"].path, "cpu")
        lower_path = refs["lower_encoder"].path
        ids, cameras, poses, translations, tokens = [], [], [], [], []
        pending = []
        for i, (root, case) in enumerate(self.rows):
            if families is not None and (i if i < 96 else i - 96) >= 6 * families:
                continue
            pair = [self._views(root, case, style) for style in ("plain", "varied")]
            if not torch.equal(pair[0][-1], pair[1][-1]):
                raise ValueError("Unpaired cameras")
            cameras.append(pair[0][-1])
            for view in pair:
                pending.append(view)
                # Original study batches 24 images, added poses use six at a time.
                if i >= 96 or len(pending) == 4:
                    tokens.append(_encode(locator, lower_path, pending))
                    pending.clear()
            ref = root / "references/cases" / case / "reference"
            q, t = load_pose(self._file(ref / "pose.npz"))
            self._file(ref / "mesh.npz")
            ids.append(case)
            poses.append(torch.as_tensor(q))
            translations.append(torch.as_tensor(t))
        q, t = torch.stack(poses), torch.stack(translations)
        target = Targets(q, t, forward(body, q, t), forward(mesh.surface, q, t, surface=True))
        return Dataset(tuple(ids), torch.cat(tokens).reshape(len(ids), 2, 6, 2384), torch.stack(cameras), target)


def _encode(locator, lower_path, views):
    rgb, lower, crop, camera = (torch.cat(items) for items in zip(*views))
    spatial = []
    hook = locator.location.register_forward_pre_hook(lambda _, x: spatial.append(x[0][:, :24]))
    try:
        maps, confidence = locator(normalize(rgb))
    finally:
        hook.remove()
    visual = adaptive_avg_pool2d(spatial.pop(), (6, 8)).flatten(1)
    return torch.cat((visual, decode_pixels(maps).flatten(1) * 2 - 1, confidence.sigmoid(),
                      camera, encode_lower(lower, crop, lower_path)), 1)
