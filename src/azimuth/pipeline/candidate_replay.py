"""Explicit research-only checkpoint replay. Never consult release recommendations."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from azimuth.adapters.assets import AssetResolver, resolve_project_target, verify_loaded_source_root
from azimuth.camera.io import load_case_camera_bundle
from azimuth.furniture.geometry import load_furniture
from azimuth.human.body import BodyModel
from azimuth.perception.locators import load_locator
from azimuth.pipeline.expanded_inference import encode_tokens, _verification_contract
from azimuth.pipeline.prediction import identity, snapshot
from azimuth.pipeline.run_lock import collect_input_identity, sha256_file
from azimuth.reconstruction.decoding import decode
from azimuth.reconstruction.model_loading import EXPECTED_GEOMETRY_WEIGHTS_SHA256, validate_expanded_checkpoint
from azimuth.refinement.mesh import MeshTraining
from azimuth.refinement.refiner import Refiner

ROOT = Path(__file__).resolve().parents[3]
REGISTRY = "configs/assets/project_assets_v1.json"
CHAIR = "furniture.legacy_hard_chair"
MEMBERS = {"collision_contract": "chair_cad", "cad_mesh": "chair_cad_mesh",
           "collision_regions": CHAIR + ".collision_regions"}
CANDIDATES = {
    "source": ("legacy_geometry_weights", 300, EXPECTED_GEOMETRY_WEIGHTS_SHA256),
    "control": ("research_control_weights", 600, "28f693e2032a150fa4115ac9b80c259249ff0b18b4b1eccc210a57f1afab67e1"),
    "expanded": ("expanded_weights", 600, "5e0cf5686109dabb471f5e70a7d69217e2a484779686976137530186b1f43898"),
}
CONFIG = dict(algorithm="FullBodyNet/2384-69+geometry/1", threads=4, interop=1, device="cpu",
              normal_from="source", furniture=CHAIR, furniture_version="v1", input_version="calibrated-rgb/3")


def registry(project):
    assets = AssetResolver.from_registry_file(REGISTRY, project_root=project, source_root=ROOT,
                                              access_policy="candidate_replay")
    verify_loaded_source_root(assets.context)
    return assets


def source_identity():
    return dict(runtime_sha256=identity({p.relative_to(ROOT).as_posix(): sha256_file(p)
                                         for p in (ROOT / "src/azimuth").rglob("*.py")}),
                registry_sha256=sha256_file(ROOT / REGISTRY))


def bind_input(assets, relative):
    directory = resolve_project_target(assets.context, relative, label="views")
    bundle = load_case_camera_bundle(directory)
    inputs = collect_input_identity(directory, bundle)
    inputs["case_directory"] = directory.relative_to(assets.context.project_root).as_posix()
    return inputs, directory, bundle


def load_candidate(assets, candidate):
    if candidate not in CANDIDATES or assets.access_policy != "candidate_replay":
        raise ValueError("Unsupported research candidate or asset policy")
    verified = {name: assets.resolve(name, version="v1").require_content_verified()
                for name in ("smplx_neutral_template", "upper_encoder", "lower_encoder", *MEMBERS.values())}
    normal = None
    for name in dict.fromkeys(("source", candidate)):
        role, step, expected = CANDIDATES[name]
        item = assets.resolve_role(role).require_content_verified()
        content = item.path.read_bytes()
        if item.ref.version != "v1" or sha256(content).hexdigest() != expected:
            raise ValueError("Wrong checkpoint version or content")
        verified[role] = item
        checkpoint = torch.load(BytesIO(content), map_location="cpu", weights_only=True)
        model, current = validate_expanded_checkpoint(checkpoint, expected_step=step)
        if normal is None:
            normal = current
        for key, value in normal.items():
            if current[key].numpy().tobytes() != value.numpy().tobytes():
                raise ValueError("Source normalization mismatch")
    pins = {name: dict(id=v.ref.logical_id, version=v.ref.version, sha256=v.ref.sha256,
                       path=v.ref.relative_path) for name, v in verified.items()}
    pins["normal"] = {k: sha256(x.numpy().tobytes()).hexdigest() for k, x in normal.items()}
    return pins, verified, model, normal


def predict(project, task):
    if (task["configuration"] != CONFIG or task["source"] != source_identity()
            or torch.get_num_threads() != CONFIG["threads"]
            or torch.get_num_interop_threads() != CONFIG["interop"]):
        raise ValueError("Prediction code/configuration mismatch")
    assets = registry(project)
    relative = Path(task["input_identity"]["case_directory"])
    if (relative.parts[-5:] != ("captures", task["style"], "cases", task["case_id"], "views")
            or task["style"] not in ("plain", "varied")):
        raise ValueError("Wrong view identity")
    inputs, folder, bundle = bind_input(assets, relative)
    if inputs != task["input_identity"] or folder.parent.name != task["case_id"]:
        raise ValueError("Case or calibrated views changed")
    pins, refs, model, normal = load_candidate(assets, task["candidate_id"])
    if task["assets"] != pins:
        raise ValueError("Unregistered asset combination")
    furniture = load_furniture(CHAIR, "v1", {k: (refs[v].path, refs[v].ref.sha256) for k, v in MEMBERS.items()})
    template = refs["smplx_neutral_template"]
    body = BodyModel(template.path, expected_sha256=template.ref.sha256)
    locator = load_locator(refs["upper_encoder"].path, "cpu").requires_grad_(False)
    mesh = MeshTraining(body, furniture.chair)
    refiner = Refiner(body, furniture.chair, locator, mesh, model, normal, "geometry", _verification_contract())
    tokens = encode_tokens(locator, folder, bundle.to_records(), refs["lower_encoder"].path, images=bundle)
    with torch.no_grad():
        q, t, _ = decode(model, tokens[None], normal)
    initial = snapshot(q[0], t[0])
    pose, translation, checks = refiner.refine(q[0], t[0], tokens)
    evidence = {k: checks[k] for k in ("method", "joint_drift_mm", "image_error_px_before",
                                       "image_error_px_after", "image_observations")}
    return initial, snapshot(pose, translation), evidence
