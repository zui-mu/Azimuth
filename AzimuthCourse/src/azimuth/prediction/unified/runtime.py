"""Frozen three-view SMPL-X inference down to a single furniture-frame mesh."""

from collections import OrderedDict
import json
from pathlib import Path

import torch

from ._core.body import BodyModel, axis_angle_to_matrix
from ._core.contact_data import load_inputs, read, read_triplet
from ._core.contact_model import contact_geometry_inputs
from ._core.forward_rail import ForwardRailTargets, configure_rail_mesh
from ._core.geometry_pilot import parameters
from ._core.mesh_training import MeshTraining
from ._core.mirror_frame import SagittalFrame, sagittal_basis
from ._core.mirror_gate import MirrorGateInference
from ._core.pose_net import pack_pose
from ._core.rail_box import RailBoxSDF
from ._core.upper_model import UpperPose
from ._core.upper_surface import UpperSurfaceContact
from .cad_contract import validate_cad
from .evidence_contract import CACHE_VERSION, BoundEvidence, evidence_digest, input_identity, validate_evidence
from azimuth.core.assets import asset_path, unified_asset_files

PACKAGE = Path(__file__).resolve().parent
SIDES = ("left", "right")
ARM_JOINTS = ((16, 18, 20), (17, 19, 21))
LOCKED = sorted(set(range(55)).difference(*ARM_JOINTS))
STATES = {"rail": 0, "thigh": 1, "free": 2}


def _checkpoint(path, step, variant=None):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["step"] != step or variant is not None and saved["variant"] != variant:
        raise ValueError(f"Unexpected Unified v1 checkpoint at {path}")
    return saved


class UnifiedV1(torch.nn.Module):
    """Load the four packaged project weights and use the local neutral SMPL-X template."""

    def __init__(self, *, smplx_path=None):
        super().__init__()
        self.config = read(asset_path("unified.config"))
        self.body = BodyModel(Path(smplx_path) if smplx_path else asset_path("smplx_neutral"))
        self.regions = read(asset_path("unified.palm_regions"))
        regress = _checkpoint(asset_path("unified.regress900"), 900, "regress")
        self.regress = UpperPose(self.body, regress["model_state"]).eval()
        self.gate = MirrorGateInference(self.body, self.regions, asset_path("unified.gate_240"))
        if self.gate.saved["steps"] != 240:
            raise ValueError("Expected the frozen 240-step mirror gate")
        contact = UpperSurfaceContact(self.body, self.regions)
        box = RailBoxSDF(self.body, contact)
        thigh_faces = {
            side: torch.as_tensor(self.gate.geometry.surfaces.thigh[side]) for side in SIDES
        }
        self.mesh_indices = torch.cat(
            [contact.extra_indices, box.extra_indices,
             *[faces.flatten() for faces in thigh_faces.values()]]
        ).unique(sorted=True).tolist()
        self.decoder = ForwardRailTargets(self.body, contact, self.regions, **self.config["decoder"])
        for side, faces in thigh_faces.items():
            setattr(self.decoder, f"{side}_thigh", faces)
        self.decoder.load_state_dict(_checkpoint(asset_path("unified.decoder_30"), 30)["decoder"], strict=True)
        self.meshes = OrderedDict()
        self.frontend = None
        self.regress_invocation_count = 0
        self.gate_invocation_count = 0
        self.decoder_invocation_count = 0
        self.decoder_invocation_records = []
        self.requires_grad_(False)
        self.eval()

    def _mesh(self, asset):
        key = json.dumps(asset, separators=(",", ":"))
        if key in self.meshes:
            self.meshes.move_to_end(key)
            return self.meshes[key]
        mesh = MeshTraining(self.body, asset, representative_count=144,
                            extra_indices=self.mesh_indices)
        configure_rail_mesh(mesh, asset)
        self.meshes[key] = mesh
        if len(self.meshes) > 16:
            self.meshes.popitem(last=False)
        return mesh

    def _arm_forward(self, q, t, supports, evidence, asset, route, origin="v1_forward"):
        rails = supports[0, 6:].reshape(2, 6)
        measured = torch.nan_to_num(evidence["hand_xyz_m"])
        quality = evidence["hand_confidence"] * evidence["hand_valid"]
        normal_quality = evidence["palm_normal_confidence"] * evidence["palm_normal_valid"]
        mesh = self._mesh(asset)
        basis_joints, _ = self.decoder.frames(q, t)
        anchors = basis_joints[0, [20, 21]].lerp(measured[:, 0], .65 * quality[:, 0, None])
        thigh = self.decoder.thigh_cue(q, t, mesh, anchors[None, :, :2])[0]
        result = self.decoder(
            q, t, rails[None], torch.tensor([route], dtype=torch.long), measured[None],
            quality[None], torch.nan_to_num(evidence["palm_normal"])[None],
            normal_quality[None], thigh[None], mesh,
        )
        self.decoder_invocation_count += 1
        self.decoder_invocation_records.append({
            "origin": origin, "route": list(route),
            "active": result[1].get("active", torch.zeros(1, 2, dtype=torch.bool))[0].tolist(),
        })
        return result

    @torch.inference_mode()
    def refine_arm_seed(self, pose, translation, supports, evidence, asset, route):
        """Replay the frozen wrist solve on a placement seed with a fixed contact route."""
        return self._arm_forward(pose, translation, supports, evidence, asset, route,
                                 origin="refiner_arm_seed")

    @torch.inference_mode()
    def forward(self, images, cameras, asset, evidence):
        """Use CHW uint8 RGB, three registered camera feature rows, CAD, and frozen cues."""
        if images.shape != (3, 3, 120, 160) or images.dtype != torch.uint8:
            raise ValueError("Expected RGB torch.uint8 (3, 3, 120, 160)")
        if cameras.shape != (3, 16) or cameras.dtype != torch.float32 or not torch.isfinite(cameras).all():
            raise ValueError("Expected three valid float32 normalized camera rows of length 16")
        if images.device.type != "cpu" or cameras.device.type != "cpu":
            raise ValueError("Unified v1 accepts CPU tensors")
        validate_cad(asset)
        validate_evidence(evidence)
        boxes, mask, supports = contact_geometry_inputs(asset, 1, images.device)
        raw, diagnostic = self.regress(
            images[None].float() / 127.5 - 1., cameras[None], boxes, mask, supports,
            evidence={name: value[None] for name, value in evidence.items()},
        )
        self.regress_invocation_count += 1
        shot = diagnostic["upper"]
        seed_q, seed_t = shot["seed_pose"][0], shot["translation"][0]
        vertices, joints = self.body(seed_q, seed_t)
        rotation = self.body.model_to_chair @ axis_angle_to_matrix(seed_q[0])
        frame = SagittalFrame(sagittal_basis(rotation[None], hip_right_minus_left=(joints[2] - joints[1])[None]))
        answer = self.gate.predict(evidence, vertices, asset, frame, joints[0])
        self.gate_invocation_count += 1
        route = [STATES[answer["sides"][side]["state"]] for side in SIDES]
        has_rails = all(side in asset.get("armrests", {}) for side in SIDES)
        stats = self.regress.checkpoint_stats()
        q, t = parameters(raw, stats)
        output, active, wrist = raw, [False, False], {}
        if has_rails and route != [2, 2]:
            fixed, wrist = self._arm_forward(q, t, supports, evidence, asset, route,
                                             origin="v1_forward")
            active = wrist["active"][0].tolist()
            if not torch.equal(t, wrist["translation"]) or not torch.equal(q[:, LOCKED], fixed[:, LOCKED]):
                raise ValueError("Rail decoder changed frozen body parameters")
            packed = (pack_pose(fixed, t) - stats["target_mean"]) / stats["target_scale"]
            output = raw.clone()
            for side, enabled in enumerate(active):
                if enabled:
                    indices = [joint * 3 + dim for joint in ARM_JOINTS[side] for dim in range(3)]
                    output[:, indices] = packed[:, indices]
        pose, translation = parameters(output, stats)
        if not torch.equal(pose[:, LOCKED], q[:, LOCKED]) or not torch.equal(translation, t):
            raise ValueError("Parameter round-trip changed frozen body parameters")
        vertices, joints = self.body(pose[0], translation[0])
        return dict(
            pose=pose[0], translation=translation[0], packed=pack_pose(pose, translation)[0],
            raw=output, vertices=vertices, joints=joints,
            trace=dict(route=route, active=active, gate=answer, has_rails=has_rails,
                       exact_regress_output=torch.equal(output, raw), diagnostic=diagnostic,
                       wrist=wrist),
        )

    def predict_tensors(self, images, cameras, asset, evidence):
        """Accept an unbatched triplet and the unbatched tensor evidence mapping."""
        return self(images, cameras, asset, evidence)

    def predict(self, views, furniture, *, camera_ids=None, evidence=None):
        """Read registered RGB and CAD, using fresh cues or a matching bound cache."""
        if evidence is not None and not isinstance(evidence, BoundEvidence):
            raise ValueError("File prediction requires evidence from load_evidence_cache. "
                             "Omit evidence to recalculate from RGB.")
        triplet = read_triplet(views, furniture, camera_ids)
        identity = input_identity(triplet)
        if evidence is not None:
            evidence.check(identity["fingerprint"])
        images, cameras = load_inputs(triplet)
        frontend_trace = None
        cached = evidence is not None
        if not cached:
            from .frontend import Frontend

            if self.frontend is None:
                self.frontend = Frontend(unified_asset_files(), self.config["keypoint_confidence_min"])
            evidence, frontend_trace = self.frontend.read(triplet)
        result = self.predict_tensors(images, cameras, triplet.asset, evidence)
        result["evidence"] = evidence
        result["input_identity"] = identity
        result["evidence_identity"] = dict(
            kind="cache" if cached else "fresh",
            source_fingerprint=identity["fingerprint"],
            cache_key=evidence.cache_key if cached else None,
            schema_version=CACHE_VERSION,
            payload_sha256=evidence.payload_sha256 if cached else evidence_digest(evidence),
        )
        result["trace"]["frontend"] = frontend_trace
        return result
