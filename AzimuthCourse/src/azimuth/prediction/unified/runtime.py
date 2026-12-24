"""Frozen three-view SMPL-X inference down to a single furniture-frame mesh."""

from collections import OrderedDict
import json
from pathlib import Path
import hashlib
import os
import io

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
from ._core.upper_model import UpperPose, validate_regression_checkpoint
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


CANDIDATE_SCHEMA = "course6_decoder_candidate_v1"
CANDIDATE_KEYS = ("mapping.0.weight", "mapping.0.bias", "mapping.1.weight",
                  "mapping.1.bias", "mapping.4.weight", "mapping.4.bias",
                  "mapping.6.weight", "mapping.6.bias")
EXPECTED_MAPPING_PARAMETERS = 12391


def _file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


FORWARD_SCHEMA = "course83_decoder_candidate_v1"
SDF_SHA = "f18a07b42c8e12d4a1301526069769b931a1e310640dade0fd8c5183ea27d681"


def selectable_step(step, allow_last=False):
    """Legacy reviews keep the last checkpoint diagnostic unless explicitly enabled."""
    return type(step) is int and step in range(30, 241, 30) and (step < 240 or allow_last is True)


def _forward_identity(path, payload, file_sha, diagnostic):
    # An independently pinned review receipt, outside the payload.
    receipt = path.parent / "acceptance.json"
    raw = receipt.read_bytes()
    pinned = os.environ.get("AZIMUTH_DECODER_RECEIPT_SHA256")
    if hashlib.sha256(raw).hexdigest() != pinned:
        raise ValueError("Decoder acceptance receipt is not pinned")
    proof = json.loads(raw)
    step = payload["step"]
    row = proof["artifacts"].get(str(step), {})
    if (proof["schema"] != "course83_review_v1" or type(step) is not int
            or step not in (0,12,*range(30,241,30)) or row.get("sha256") != file_sha
            or row["mapping"] != payload["mapping_parameter_sha256"]
            or payload["model"] != "ForwardRailTargets" or payload["recipe"] != "forward_rail"
            or payload["initializer"] != SDF_SHA or payload["real_updates"] != step
            or payload["protocol_sha256"] != proof["protocol_sha256"]
            or payload["dataset_manifest_sha256"] != proof["dataset_manifest_sha256"]):
        raise ValueError("Unverified forward-rail candidate")
    accepted = (selectable_step(step, proof.get("allow_last", False)) and proof["selected"]==step
                and row["eligible"] is True and proof["reload_exact_48"] is True)
    if not accepted and not diagnostic:
        raise ValueError("Diagnostic decoder requires explicit opt-in")
    return dict(kind="course83_decoder_candidate", is_diagnostic=not accepted,
                protocol_sha256=proof["protocol_sha256"], acceptance_sha256=pinned)


def load_candidate_decoder(path, base_state, *, base_sha256, diagnostic=False):
    """Validate and load a Course-6 research candidate decoder state dictionary."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    identity = {}
    if payload.get("schema") == FORWARD_SCHEMA:
        identity = _forward_identity(path, payload, digest, diagnostic)
    elif payload.get("schema") != CANDIDATE_SCHEMA:
        raise ValueError(f"Unsupported decoder candidate schema: {payload.get('schema')!r}")
    required = ("schema", "decoder", "arm", "step", "seed", "base_checkpoint_sha256",
                "dataset_manifest_sha256", "source_identity", "mapping_parameter_count",
                "mapping_parameter_sha256", "config_sha256", "trainable_keys")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Decoder candidate missing metadata: {missing}")
    if payload["base_checkpoint_sha256"] != base_sha256:
        raise ValueError("Decoder candidate base checkpoint SHA-256 differs from original decoder_30")
    state = payload["decoder"]
    if not isinstance(state, dict) or set(state) != set(base_state):
        raise ValueError("Decoder candidate state dictionary keys differ from frozen decoder")
    mapping_keys = sorted(key for key in state if key.startswith("mapping."))
    if tuple(mapping_keys) != tuple(sorted(CANDIDATE_KEYS)):
        raise ValueError("Decoder candidate mapping keys differ from expected ForwardRailTargets.mapping")
    parameter_count = sum(int(state[key].numel()) for key in mapping_keys)
    if parameter_count != EXPECTED_MAPPING_PARAMETERS:
        raise ValueError(f"Decoder candidate mapping parameter count {parameter_count} != {EXPECTED_MAPPING_PARAMETERS}")
    if int(payload["mapping_parameter_count"]) != parameter_count:
        raise ValueError("Decoder candidate mapping parameter count metadata mismatch")
    if payload["trainable_keys"] != mapping_keys:
        raise ValueError("Decoder candidate trainable keys metadata mismatch")
    for key, base in base_state.items():
        value = state[key]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"Decoder candidate value is not a tensor: {key}")
        if tuple(value.shape) != tuple(base.shape) or value.dtype != base.dtype:
            raise ValueError(f"Decoder candidate tensor shape/dtype mismatch: {key}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"Decoder candidate contains nonfinite values: {key}")
        if key not in mapping_keys and not torch.equal(value, base):
            raise ValueError(f"Decoder candidate changed frozen tensor: {key}")
    mapping_digest = hashlib.sha256()
    for key in mapping_keys:
        mapping_digest.update(key.encode("utf-8"))
        mapping_digest.update(state[key].detach().cpu().contiguous().numpy().tobytes())
    metadata = dict(
        schema=payload["schema"], kind="course6_research_candidate", path=str(path),
        sha256=digest, arm=payload["arm"], step=int(payload["step"]),
        seed=int(payload["seed"]), base_checkpoint_sha256=payload["base_checkpoint_sha256"],
        dataset_manifest_sha256=payload["dataset_manifest_sha256"],
        mapping_parameter_count=parameter_count,
        mapping_parameter_sha256=payload["mapping_parameter_sha256"],
        computed_mapping_parameter_sha256=mapping_digest.hexdigest(),
        config_sha256=payload["config_sha256"],
        source_identity=payload["source_identity"],
    )
    if metadata["computed_mapping_parameter_sha256"] != metadata["mapping_parameter_sha256"]:
        raise ValueError("Decoder candidate mapping parameter digest mismatch")
    metadata.update(identity)
    return {key: value.clone() for key, value in state.items()}, metadata


class UnifiedV1(torch.nn.Module):
    """Load the four packaged project weights and use the local neutral SMPL-X template."""

    def __init__(self, *, smplx_path=None, decoder_checkpoint=None, regression_checkpoint=None,
                 gate_checkpoint=None, allow_diagnostic_checkpoint=False):
        super().__init__()
        self.config = read(asset_path("unified.config"))
        self.body = BodyModel(Path(smplx_path) if smplx_path else asset_path("smplx_neutral"))
        self.regions = read(asset_path("unified.palm_regions"))
        regress_path = asset_path("unified.regress900")
        regress = _checkpoint(regress_path, 900, "regress")
        base_state = regress["model_state"]
        base_sha = _file_sha256(regress_path)
        if regression_checkpoint is None:
            regress_state = base_state
            self.regression_checkpoint_identity = {
                "kind": "original", "asset": "unified.regress900",
                "path": str(regress_path), "sha256": base_sha,
                "variant": "regress", "model_version": "upper_regress_v1", "step": 900,
                "trainable_parameter_count": 24485, "frozen_parameter_count": 1154287,
                "total_parameter_count": 1178772,
            }
        else:
            regress_state, metadata = validate_regression_checkpoint(
                regression_checkpoint, base_state=base_state, require_candidate=True)
            self.regression_checkpoint_identity = metadata
        self.regress = UpperPose(self.body, regress_state).eval()
        gate_path = (Path(gate_checkpoint).resolve() if gate_checkpoint is not None
                     else asset_path("unified.gate_240"))
        self.gate = MirrorGateInference(self.body, self.regions, gate_path, require_accepted=not allow_diagnostic_checkpoint)
        self.gate_checkpoint_identity = self.gate.checkpoint_identity
        if gate_checkpoint is not None and self.gate_checkpoint_identity.get("is_diagnostic"):
            # Diagnostic candidates are intentionally allowed through the explicit
            # research entry; identity records that they are not formally accepted.
            if self.gate_checkpoint_identity.get("kind") not in (
                    "course82_short_diagnostic_candidate", "course82_initial_diagnostic_candidate"):
                raise ValueError("Unsupported diagnostic Gate candidate")
        if gate_checkpoint is None and self.gate_checkpoint_identity.get("kind") != "legacy_formal":
            raise ValueError("Expected the frozen 240-step legacy mirror gate")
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
        decoder_asset = asset_path("unified.decoder_30")
        decoder_saved = _checkpoint(decoder_asset, 30)
        base_sha = _file_sha256(decoder_asset)
        if decoder_checkpoint is None:
            decoder_state = decoder_saved["decoder"]
            self.decoder_checkpoint_identity = {
                "kind": "original", "asset": "unified.decoder_30",
                "path": str(decoder_asset), "sha256": base_sha,
                "mapping_parameter_count": EXPECTED_MAPPING_PARAMETERS,
            }
        else:
            decoder_state, metadata = load_candidate_decoder(
                decoder_checkpoint, decoder_saved["decoder"], base_sha256=base_sha,
                diagnostic=allow_diagnostic_checkpoint)
            self.decoder_checkpoint_identity = metadata
        self.decoder.load_state_dict(decoder_state, strict=True)
        self.meshes = OrderedDict()
        self.frontend = None
        self.regress_invocation_count = 0
        self.gate_invocation_count = 0
        self.decoder_invocation_count = 0
        self.decoder_invocation_records = []
        self.decoder_stage_records = []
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
        trace = result[1]
        stage2_vertices, stage2_joints = self.body(q[0], t[0])
        if tuple(stage2_vertices.shape) != (10475, 3) or tuple(stage2_joints.shape) != (55, 3):
            raise ValueError("Expected BodyModel vertices (10475,3) and joints (55,3)")
        goal = trace["goal"][0]
        supported = trace["supported_goal"][0]
        avoidance = trace["rail_avoidance"][0]
        thigh_raise = trace["thigh_z_raise"][0]
        ik_target = supported + avoidance + torch.stack(
            (thigh_raise.new_zeros(2), thigh_raise.new_zeros(2), thigh_raise), dim=-1)
        reached = trace["reached"][0]
        elbows = trace["elbow"][0]
        swivel = trace["swivel"][0]
        active_mask = trace.get("active", torch.zeros(1, 2, dtype=torch.bool))[0]
        mapping_output = trace.get("raw_targets")
        stage2_wrist = stage2_joints[[20, 21]]
        stage2_elbow = stage2_joints[[18, 19]]
        stage_record = {
            "origin": origin,
            "call_index": int(self.decoder_invocation_count),
            "route": [int(value) for value in route],
            "active": [bool(value) for value in active_mask.tolist()],
            "stage2_wrist_m": stage2_wrist.detach().cpu().tolist(),
            "stage2_elbow_m": stage2_elbow.detach().cpu().tolist(),
            "decoder_delta_m": (goal - stage2_wrist).detach().cpu().tolist(),
            "goal_m": goal.detach().cpu().tolist(),
            "supported_goal_m": supported.detach().cpu().tolist(),
            "rail_avoidance_m": avoidance.detach().cpu().tolist(),
            "thigh_raise_m": thigh_raise.detach().cpu().tolist(),
            "ik_target_m": ik_target.detach().cpu().tolist(),
            "reached_m": reached.detach().cpu().tolist(),
            "ik_elbow_m": elbows.detach().cpu().tolist(),
            "ik_residual_mm": ((reached - ik_target).norm(dim=-1) * 1000.0).detach().cpu().tolist(),
            "refined_wrist_m": None,
            "refined_elbow_m": None,
            "swivel_rad": swivel.detach().cpu().tolist(),
            "mapping_output_7d": (mapping_output[0].detach().cpu().tolist()
                                  if mapping_output is not None else None),
            "mapping_anchor_m": (trace.get("anchor")[0].detach().cpu().tolist()
                                 if trace.get("anchor") is not None else None),
            "wrist_frame": (trace.get("wrist_frame")[0].detach().cpu().tolist()
                            if trace.get("wrist_frame") is not None else None),
            "support_normal": (trace.get("support_normal")[0].detach().cpu().tolist()
                               if trace.get("support_normal") is not None else None),
            "final_support_normal": (trace.get("final_support_normal")[0].detach().cpu().tolist()
                                      if trace.get("final_support_normal") is not None else None),
            "support_patches": (trace.get("support_patches")[0].detach().cpu().tolist()
                                 if trace.get("support_patches") is not None else None),
            "orientation_height_tradeoff": (trace.get("orientation_height_tradeoff")[0].detach().cpu().tolist()
                                            if trace.get("orientation_height_tradeoff") is not None else None),
            "decoder_checkpoint_sha256": self.decoder_checkpoint_identity.get("sha256"),
            "decoder_mapping_sha256": self.decoder_checkpoint_identity.get("mapping_parameter_sha256"),
        }
        self.decoder_stage_records.append(stage_record)
        self.decoder_invocation_records.append({
            "origin": origin, "route": list(route),
            "active": active_mask.tolist(),
            "decoder_checkpoint_kind": self.decoder_checkpoint_identity.get("kind"),
            "decoder_checkpoint_sha256": self.decoder_checkpoint_identity.get("sha256"),
            "decoder_mapping_sha256": self.decoder_checkpoint_identity.get("mapping_parameter_sha256"),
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
        if has_rails and route != [2, 2] and not getattr(self, "skip_decoder", False):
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
                       wrist=wrist, decoder_candidate=self.decoder_checkpoint_identity),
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
