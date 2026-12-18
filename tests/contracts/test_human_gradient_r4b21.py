"""Independent double-precision, finite-difference, and fixture-contract checks for SMPL-X skin gradients."""

import json
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "tests" / "fixtures" / "human_gradient_r4b21.json"
FIXTURE = ROOT / "tests" / "fixtures" / "human_gradient_r4b21_poses.npz"
REAL_MANIFEST_ENV = "AZIMUTH_HUMAN_GRADIENT_REAL_MANIFEST"
REAL_MANIFEST = Path(os.environ[REAL_MANIFEST_ENV]) if os.environ.get(REAL_MANIFEST_ENV) else None
TEMPLATE_SHA256 = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
PRIMARY_STEP = 1e-4
FD_STEPS = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 1e-6, 1e-7)
ATOL = 1e-7
RTOL = 1e-4
NEAR_ZERO = 1e-8
SEED = 20261217
TERMINAL_JOINTS = (25, 27, 42)
NON_HAND_JOINT = 4
PUBLIC_CASE_IDS = ("synthetic_reference", "synthetic_target")
REAL_CASE_IDS = ("E1_reference", "R4B_target")
POSE_SECTIONS = (
    ("global_orient", (1, 3), 3), ("body_pose", (1, 63), 63), ("jaw_pose", (1, 3), 3),
    ("leye_pose", (1, 3), 3), ("reye_pose", (1, 3), 3),
    ("left_hand_pose", (1, 45), 45), ("right_hand_pose", (1, 45), 45), ("transl", (1, 3), 3),
)
POSE_SECTION_NAMES = tuple(name for name, _, _ in POSE_SECTIONS)
POSE_FIELDS = tuple(name for name, _, _ in POSE_SECTIONS if name != "transl")
TARGET_OFFSET = (0.05, -0.03, 0.04)
JOINT_NAMES = (
    "pelvis", "hip.L", "hip.R", "spine1", "knee.L", "knee.R", "spine2", "ankle.L", "ankle.R",
    "spine3", "foot.L", "foot.R", "neck", "collar.L", "collar.R", "head", "shoulder.L", "shoulder.R",
    "elbow.L", "elbow.R", "wrist.L", "wrist.R", "jaw", "eye.L", "eye.R", "index1.L", "index2.L",
    "index3.L", "middle1.L", "middle2.L", "middle3.L", "pinky1.L", "pinky2.L", "pinky3.L",
    "ring1.L", "ring2.L", "ring3.L", "thumb1.L", "thumb2.L", "thumb3.L", "index1.R", "index2.R",
    "index3.R", "middle1.R", "middle2.R", "middle3.R", "pinky1.R", "pinky2.R", "pinky3.R",
    "ring1.R", "ring2.R", "ring3.R", "thumb1.R", "thumb2.R", "thumb3.R",
)


class FixtureValidationError(ValueError):
    pass


def _wave(count, phase):
    index = np.arange(count, dtype=np.float64)
    values = 0.09 * np.sin(0.31 * index + phase) + 0.04 * np.cos(0.17 * index + 0.7 * phase)
    return values.astype(np.float32)


def synthetic_arrays():
    arrays = {}
    for case_index, case_id in enumerate(PUBLIC_CASE_IDS):
        phase = 0.35 + 1.1 * case_index
        arrays[f"{case_id}_global_orient"] = np.array([[0.04 + 0.03 * case_index, -0.03 - 0.02 * case_index, 0.02 + 0.01 * case_index]], dtype=np.float32)
        arrays[f"{case_id}_body_pose"] = _wave(63, phase).reshape(1, 63)
        arrays[f"{case_id}_jaw_pose"] = np.array([[0.03 * (case_index + 1), -0.02, 0.01]], dtype=np.float32)
        arrays[f"{case_id}_leye_pose"] = np.array([[0.02, -0.01, 0.015]], dtype=np.float32)
        arrays[f"{case_id}_reye_pose"] = np.array([[-0.02, 0.015, -0.01]], dtype=np.float32)
        arrays[f"{case_id}_left_hand_pose"] = _wave(45, phase + 0.5).reshape(1, 45)
        arrays[f"{case_id}_right_hand_pose"] = _wave(45, phase + 2.1).reshape(1, 45)
        arrays[f"{case_id}_transl"] = np.array([[0.12 - 0.05 * case_index, -0.08 + 0.07 * case_index, 0.03 + 0.02 * case_index]], dtype=np.float32)
    return arrays


def resolve_template_path():
    explicit = os.environ.get("AZIMUTH_SMPLX_TEMPLATE")
    if explicit:
        path = Path(explicit)
        if path.is_file():
            return path
    model_dir = os.environ.get("AZIMUTH_MODEL_DIR")
    if model_dir:
        base = Path(model_dir)
        for candidate in (base / "smplx/SMPLX_NEUTRAL.npz", base / "model/smplx/SMPLX_NEUTRAL.npz", base / "SMPLX_NEUTRAL.npz"):
            if candidate.is_file():
                return candidate
    return None


def _validate_manifest_payload(payload, manifest_path, expected_cases):
    if not isinstance(payload, dict):
        raise FixtureValidationError("manifest must be a JSON object")
    required = {"schema_version", "logical_asset_id", "fixture", "fixture_sha256", "stage", "version", "case_ids", "array_contract", "usage_scope", "license_basis"}
    missing = sorted(required - set(payload))
    if missing:
        raise FixtureValidationError(f"manifest missing keys: {missing}")
    if payload["schema_version"] != 1:
        raise FixtureValidationError("unsupported manifest schema_version")
    for key in ("logical_asset_id", "stage", "version", "usage_scope", "license_basis"):
        if not isinstance(payload[key], str) or not payload[key].strip():
            raise FixtureValidationError(f"manifest field must be non-empty string: {key}")
    fixture_rel = payload["fixture"]
    if not isinstance(fixture_rel, str) or not fixture_rel or Path(fixture_rel).is_absolute() or ":" in fixture_rel or fixture_rel.startswith(("\\", "/")):
        raise FixtureValidationError("fixture path must be repository-relative")
    if any(part == ".." for part in Path(fixture_rel).parts):
        raise FixtureValidationError("fixture path must not traverse")
    base = Path(manifest_path).resolve().parent
    fixture_path = (base / fixture_rel).resolve()
    try:
        fixture_path.relative_to(base)
    except ValueError as exc:
        raise FixtureValidationError("fixture path escapes manifest directory") from exc
    if not re.fullmatch(r"[0-9a-f]{64}", payload["fixture_sha256"]):
        raise FixtureValidationError("invalid fixture_sha256 format")
    case_ids = payload["case_ids"]
    if not isinstance(case_ids, list) or not case_ids or len(set(case_ids)) != len(case_ids) or any(not isinstance(x, str) or not x for x in case_ids):
        raise FixtureValidationError("invalid case_ids")
    if tuple(case_ids) != tuple(expected_cases):
        raise FixtureValidationError(f"case identity mismatch: {case_ids} != {list(expected_cases)}")
    contract = payload["array_contract"]
    if not isinstance(contract, dict):
        raise FixtureValidationError("array_contract must be an object")
    expected_keys = {f"{case}_{section}" for case in case_ids for section in POSE_SECTION_NAMES}
    if set(contract) != expected_keys:
        raise FixtureValidationError(f"array_contract key set mismatch: missing={sorted(expected_keys-set(contract))} extra={sorted(set(contract)-expected_keys)}")
    for key, entry in contract.items():
        if not isinstance(entry, dict) or set(entry) != {"shape", "dtype"}:
            raise FixtureValidationError(f"invalid array contract entry: {key}")
        shape = entry["shape"]
        if not isinstance(shape, list) or not shape or any(not isinstance(v, int) or v <= 0 for v in shape):
            raise FixtureValidationError(f"invalid shape in contract: {key}")
        if entry["dtype"] not in ("float32", "float64"):
            raise FixtureValidationError(f"unsupported dtype in contract: {key}")
        case_id = next(case for case in case_ids if key.startswith(case + "_"))
        section = key[len(case_id) + 1:]
        expected_shape = dict((name, shape_) for name, shape_, _ in POSE_SECTIONS)[section]
        if tuple(shape) != expected_shape:
            raise FixtureValidationError(f"unexpected contract shape: {key}")
    return fixture_path


def load_fixture_arrays(manifest_path=None, expected_cases=PUBLIC_CASE_IDS):
    manifest_path = Path(manifest_path) if manifest_path is not None else MANIFEST
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise FixtureValidationError(f"cannot read manifest: {exc}") from exc
    fixture_path = _validate_manifest_payload(payload, manifest_path, expected_cases)
    if not fixture_path.is_file():
        raise FixtureValidationError("fixture file missing")
    try:
        import hashlib
        actual_sha = hashlib.sha256(fixture_path.read_bytes()).hexdigest()
    except Exception as exc:
        raise FixtureValidationError(f"cannot hash fixture: {exc}") from exc
    if actual_sha != payload["fixture_sha256"]:
        raise FixtureValidationError(f"fixture SHA-256 mismatch: {actual_sha} != {payload['fixture_sha256']}")
    try:
        archive = np.load(fixture_path, allow_pickle=False)
    except Exception as exc:
        raise FixtureValidationError(f"fixture cannot be loaded without pickle: {exc}") from exc
    with archive:
        keys = set(archive.files)
        expected_keys = set(payload["array_contract"])
        if keys != expected_keys:
            raise FixtureValidationError(f"fixture array key set mismatch: missing={sorted(expected_keys-keys)} extra={sorted(keys-expected_keys)}")
        arrays = {}
        for key in sorted(expected_keys):
            raw = archive[key]
            contract = payload["array_contract"][key]
            if tuple(raw.shape) != tuple(contract["shape"]):
                raise FixtureValidationError(f"wrong raw shape for {key}: {raw.shape} != {tuple(contract['shape'])}")
            if str(raw.dtype) != contract["dtype"]:
                raise FixtureValidationError(f"wrong raw dtype for {key}: {raw.dtype} != {contract['dtype']}")
            if raw.dtype.hasobject:
                raise FixtureValidationError(f"object dtype forbidden: {key}")
            if not np.isfinite(raw).all():
                raise FixtureValidationError(f"non-finite values in {key}")
            arrays[key] = raw.copy()
    for case_id in payload["case_ids"]:
        for required_section in ("left_hand_pose", "right_hand_pose", "transl"):
            if f"{case_id}_{required_section}" not in arrays:
                raise FixtureValidationError(f"missing required section: {case_id}_{required_section}")
    return arrays, payload, fixture_path


def load_fixture_cases(manifest_path=None, expected_cases=PUBLIC_CASE_IDS):
    arrays, payload, _ = load_fixture_arrays(manifest_path, expected_cases)
    cases = {}
    for case_id in payload["case_ids"]:
        pieces = [arrays[f"{case_id}_{section}"].reshape(-1) for section in POSE_FIELDS]
        pose = np.concatenate(pieces).reshape(55, 3)
        translation = arrays[f"{case_id}_transl"].reshape(3)
        cases[case_id] = (pose, translation)
    return cases


def terminal_vertex_mask(weights, joint, threshold=0.1):
    indices = np.flatnonzero(np.asarray(weights[:, joint]) > threshold)
    if len(indices) < 20:
        raise ValueError(f"Expected at least 20 terminal skin vertices for joint {joint}, got {len(indices)}")
    return indices


def fixed_directions(count, dtype, device, seed=SEED):
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return torch.as_tensor(directions, dtype=dtype, device=device)


def make_loss(model, pose, translation, joint, loss_kind):
    dtype = pose.dtype
    device = pose.device
    weights = model.weights.detach().to(dtype=dtype, device=device).cpu().numpy()
    indices = terminal_vertex_mask(weights, joint)
    mask = torch.as_tensor(indices, dtype=torch.long, device=device)
    loss_weights = torch.as_tensor(weights[indices, joint], dtype=dtype, device=device)
    directions = fixed_directions(len(indices), dtype, device)
    if loss_kind == "projection":
        def loss(p, t):
            vertices, _ = model(p, t)
            return (loss_weights * (vertices[mask] * directions).sum(dim=1)).sum()
    elif loss_kind == "squared":
        target_pose = pose.clone()
        offset = torch.tensor(TARGET_OFFSET, dtype=dtype, device=device)
        target_pose[joint] = target_pose[joint] + offset
        with torch.no_grad():
            target_vertices, _ = model(target_pose, translation)
        target = target_vertices[mask].detach()
        def loss(p, t):
            vertices, _ = model(p, t)
            return (loss_weights * ((vertices[mask] - target) ** 2).sum(dim=1)).sum()
    elif loss_kind == "joint_center":
        def loss(p, t):
            _, joints = model(p, t)
            return joints[joint].sum()
    else:
        raise ValueError(loss_kind)
    return loss, {"vertex_indices": indices, "vertex_count": int(len(indices)), "vertex_weights": weights[indices, joint], "loss_kind": loss_kind, "joint": joint}


def gradient_autograd(loss, pose, translation, joint=None, axis=0, variable="pose"):
    if variable == "pose":
        parameter = pose.clone().requires_grad_(True)
        scalar = loss(parameter, translation)
        if not scalar.requires_grad:
            return None, None, scalar.item()
        scalar.backward()
        if parameter.grad is None:
            return None, None, scalar.item()
        return parameter.grad[joint, axis].item(), parameter.grad[joint].detach().clone(), scalar.item()
    parameter = translation.clone().requires_grad_(True)
    scalar = loss(pose, parameter)
    if not scalar.requires_grad:
        return None, None, scalar.item()
    scalar.backward()
    if parameter.grad is None:
        return None, None, scalar.item()
    return parameter.grad[axis].item(), parameter.grad.detach().clone(), scalar.item()


def central_difference(loss, pose, translation, joint, axis, step, variable="pose"):
    if variable == "pose":
        before_tensor = pose[joint, axis].detach().clone()
        plus = pose.clone(); minus = pose.clone()
        plus[joint, axis] = before_tensor + step
        minus[joint, axis] = before_tensor - step
        plus_tensor = plus[joint, axis].detach().clone()
        minus_tensor = minus[joint, axis].detach().clone()
    else:
        before_tensor = translation[axis].detach().clone()
        plus = translation.clone(); minus = translation.clone()
        plus[axis] = before_tensor + step
        minus[axis] = before_tensor - step
        plus_tensor = plus[axis].detach().clone()
        minus_tensor = minus[axis].detach().clone()
    with torch.no_grad():
        if variable == "pose":
            loss_plus = loss(plus, translation).item(); loss_minus = loss(minus, translation).item()
        else:
            loss_plus = loss(pose, plus).item(); loss_minus = loss(pose, minus).item()
    before_value = float(before_tensor.item())
    plus_value = float(plus_tensor.item()); minus_value = float(minus_tensor.item())
    effective_plus = plus_value - before_value
    effective_minus = before_value - minus_value
    effective_span = plus_value - minus_value
    finite_difference = (loss_plus - loss_minus) / effective_span if effective_span != 0 else None
    rounding_plus = plus_value - (before_value + step)
    rounding_minus = minus_value - (before_value - step)
    return {
        "nominal_step": step,
        "parameter_before": before_value,
        "parameter_minus": minus_value,
        "parameter_plus": plus_value,
        "effective_step_plus": effective_plus,
        "effective_step_minus": effective_minus,
        "effective_span": effective_span,
        "rounding_plus": rounding_plus,
        "rounding_minus": rounding_minus,
        "rounding": bool(rounding_plus != 0.0 or rounding_minus != 0.0),
        "collapsed": bool(plus_value == before_value or minus_value == before_value),
        "asymmetric": bool(effective_plus != effective_minus),
        "loss_minus": loss_minus,
        "loss_plus": loss_plus,
        "finite_difference": finite_difference,
    }


def component_metrics(autograd, finite_difference):
    absolute = abs(float(autograd) - float(finite_difference))
    scale = max(abs(float(autograd)), abs(float(finite_difference)))
    relative = absolute / scale if scale > 0 else 0.0
    near_zero = abs(float(autograd)) < NEAR_ZERO
    tolerance = ATOL if near_zero else ATOL + RTOL * abs(float(autograd))
    return {"abs_error": absolute, "rel_error": relative, "near_zero": near_zero, "tolerance": tolerance, "pass": absolute <= tolerance}


def vector_metrics(autograd, finite_difference):
    a = np.asarray(autograd, dtype=float).reshape(-1)
    f = np.asarray(finite_difference, dtype=float).reshape(-1)
    if a.shape != f.shape:
        raise ValueError("Gradient vectors must have equal shape")
    norm_a = float(np.linalg.norm(a)); norm_f = float(np.linalg.norm(f))
    cosine = float(np.dot(a, f) / (norm_a * norm_f)) if norm_a > 0 and norm_f > 0 else None
    return {"autograd": a.tolist(), "finite_difference": f.tolist(), "abs_error": np.abs(a - f).tolist(),
            "max_abs_error": float(np.max(np.abs(a - f))) if a.size else 0.0,
            "norm_autograd": norm_a, "norm_finite_difference": norm_f, "direction_cosine": cosine}


def validate_gradient_sample(autograd, finite_difference, require_nonzero=True):
    if autograd is None or finite_difference is None:
        return {"pass": False, "reason": "missing_gradient", "require_nonzero": require_nonzero, "nonzero_pass": False}
    a = np.asarray(autograd, dtype=float).reshape(-1)
    f = np.asarray(finite_difference, dtype=float).reshape(-1)
    if a.shape != f.shape:
        return {"pass": False, "reason": "shape_mismatch", "require_nonzero": require_nonzero, "nonzero_pass": False}
    finite = bool(np.isfinite(a).all() and np.isfinite(f).all())
    if not finite:
        return {"pass": False, "reason": "non_finite", "require_nonzero": require_nonzero, "nonzero_pass": False}
    component_results = [component_metrics(x, y) for x, y in zip(a, f)]
    vm = vector_metrics(a, f)
    component_pass = all(c["pass"] for c in component_results)
    nonzero_pass = bool(vm["norm_autograd"] > NEAR_ZERO and vm["norm_finite_difference"] > NEAR_ZERO) if require_nonzero else True
    return {"pass": bool(component_pass and nonzero_pass), "reason": "ok" if component_pass and nonzero_pass else ("zero_gradient" if not nonzero_pass else "component_mismatch"),
            "require_nonzero": require_nonzero, "nonzero_pass": nonzero_pass, "component_pass": component_pass,
            "components": component_results, **vm}


def gradient_components_pass(autograd, finite_difference):
    return validate_gradient_sample(autograd, finite_difference, require_nonzero=True)["pass"]


def build_models():
    from azimuth.human.body import BodyModel
    template = resolve_template_path()
    if template is None:
        raise RuntimeError("AZIMUTH_MODEL_DIR/AZIMUTH_SMPLX_TEMPLATE not configured")
    model32 = BodyModel(template, expected_sha256=TEMPLATE_SHA256)
    model64 = BodyModel(template, expected_sha256=TEMPLATE_SHA256).double()
    return template, model32, model64


TEMPLATE_PATH = resolve_template_path()
_SAVED_SYS_PATH = None
_SAVED_AZIMUTH_MODULES = None
_SAVED_TORCH_THREADS = None


def setUpModule():
    global _SAVED_SYS_PATH, _SAVED_AZIMUTH_MODULES, _SAVED_TORCH_THREADS
    _SAVED_SYS_PATH = sys.path[:]
    _SAVED_AZIMUTH_MODULES = {k: v for k, v in sys.modules.items() if k == "azimuth" or k.startswith("azimuth.")}
    _SAVED_TORCH_THREADS = torch.get_num_threads()
    for key in list(_SAVED_AZIMUTH_MODULES):
        sys.modules.pop(key, None)
    sys.path.insert(0, str(ROOT / "src"))
    torch.set_num_threads(4)


def tearDownModule():
    global _SAVED_SYS_PATH, _SAVED_AZIMUTH_MODULES, _SAVED_TORCH_THREADS
    if _SAVED_SYS_PATH is not None:
        sys.path[:] = _SAVED_SYS_PATH
    if _SAVED_TORCH_THREADS is not None:
        torch.set_num_threads(_SAVED_TORCH_THREADS)
    for key in [k for k in list(sys.modules) if k == "azimuth" or k.startswith("azimuth.")]:
        sys.modules.pop(key, None)
    if _SAVED_AZIMUTH_MODULES:
        sys.modules.update(_SAVED_AZIMUTH_MODULES)


def _assert_terminal_gradients(test_case, model, cases):
    for case_id, (pose, translation) in cases.items():
        for joint in TERMINAL_JOINTS:
            for loss_kind in ("projection", "squared"):
                loss, meta = make_loss(model, pose, translation, joint, loss_kind)
                _, autograd_vector, _ = gradient_autograd(loss, pose, translation, joint=joint, variable="pose")
                fd_vector = []
                for axis in range(3):
                    difference = central_difference(loss, pose, translation, joint, axis, PRIMARY_STEP)
                    fd_vector.append(difference["finite_difference"])
                result = validate_gradient_sample(autograd_vector, fd_vector, require_nonzero=True)
                msg = f"{case_id} joint={joint} loss={loss_kind} vertices={meta['vertex_count']} result={result}"
                test_case.assertTrue(result["pass"], msg)
                test_case.assertGreaterEqual(meta["vertex_count"], 20)


def _negative_control_vectors(model, pose, translation):
    loss27, _ = make_loss(model, pose, translation, 27, "projection")
    _, ag27, _ = gradient_autograd(loss27, pose, translation, joint=27)
    fd27 = [central_difference(loss27, pose, translation, 27, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
    loss42, _ = make_loss(model, pose, translation, 42, "projection")
    _, ag42, _ = gradient_autograd(loss42, pose, translation, joint=42)
    _ = fd27
    loss_sq, _ = make_loss(model, pose, translation, 27, "squared")
    _, ag_sq, _ = gradient_autograd(loss_sq, pose, translation, joint=27)
    fd_sq = [central_difference(loss_sq, pose, translation, 27, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
    translation_loss, _ = make_loss(model, pose, translation, 27, "projection")
    _, ag_t, _ = gradient_autograd(translation_loss, pose, translation, variable="translation")
    fd_t = [central_difference(translation_loss, pose, translation, 0, axis, PRIMARY_STEP, variable="translation")["finite_difference"] for axis in range(3)]
    return {"ag27": np.asarray(ag27), "fd27": np.asarray(fd27), "ag42": np.asarray(ag42), "ag_sq": np.asarray(ag_sq), "fd_sq": np.asarray(fd_sq), "ag_t": np.asarray(ag_t), "fd_t": np.asarray(fd_t), "loss27": loss27, "loss_sq": loss_sq, "translation_loss": translation_loss}


class HumanGradientFixtureContractTests(unittest.TestCase):
    def test_public_manifest_is_portable_and_complete(self):
        text = MANIFEST.read_text(encoding="utf-8")
        self.assertNotIn(":\\", text)
        self.assertNotIn(":/", text)
        self.assertNotIn("worktrees", text)
        self.assertNotIn("outputs/local_audit", text)
        self.assertNotIn("local_audit", text)
        payload = json.loads(text)
        self.assertEqual(payload["logical_asset_id"], "azimuth.human.gradient_pose_fixture.v1")
        self.assertEqual(tuple(payload["case_ids"]), PUBLIC_CASE_IDS)
        self.assertEqual(payload["fixture"], "human_gradient_r4b21_poses.npz")
        self.assertTrue(Path(payload["fixture"]).is_absolute() is False)
        self.assertIn("deterministic synthetic", payload["license_basis"].lower())
        arrays, _, fixture_path = load_fixture_arrays(MANIFEST, PUBLIC_CASE_IDS)
        self.assertEqual(fixture_path, FIXTURE.resolve())
        expected = synthetic_arrays()
        self.assertEqual(set(arrays), set(expected))
        for key, value in expected.items():
            self.assertTrue(np.array_equal(arrays[key], value), key)
        for case_id in PUBLIC_CASE_IDS:
            self.assertTrue(np.any(arrays[f"{case_id}_left_hand_pose"] != 0))
            self.assertTrue(np.any(arrays[f"{case_id}_right_hand_pose"] != 0))
            self.assertTrue(np.any(arrays[f"{case_id}_transl"] != 0))
        cases = load_fixture_cases(MANIFEST, PUBLIC_CASE_IDS)
        self.assertEqual(tuple(cases), PUBLIC_CASE_IDS)

    def test_fixture_negative_controls_detect_tampering(self):
        original = synthetic_arrays()
        base_payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
        def variant(name, arrays=None, payload_mutator=None, recompute_sha=True, corrupt_append=False):
            folder = Path(tempfile.mkdtemp(prefix=f"az_fixture_neg_{name}_", dir=self.temp_root))
            npz_path = folder / "human_gradient_r4b21_poses.npz"
            manifest_path = folder / "human_gradient_r4b21.json"
            local_arrays = {k: v.copy() for k, v in (arrays if arrays is not None else original).items()}
            if corrupt_append:
                npz_path.write_bytes(FIXTURE.read_bytes() + b"tamper")
            else:
                np.savez_compressed(npz_path, **local_arrays)
            payload = json.loads(json.dumps(base_payload))
            if recompute_sha and not corrupt_append:
                import hashlib
                payload["fixture_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
            if payload_mutator is not None:
                payload = payload_mutator(payload)
            manifest_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return manifest_path
        with tempfile.TemporaryDirectory(prefix="az_fixture_neg_") as temp_dir:
            self.temp_root = Path(temp_dir)
            missing_arrays = {k: v for k, v in original.items() if k != "synthetic_reference_left_hand_pose"}
            extra_arrays = {**original, "synthetic_reference_extra": np.zeros((1, 3), dtype=np.float32)}
            shape_arrays = {**original, "synthetic_reference_body_pose": np.zeros((1, 62), dtype=np.float32)}
            dtype_arrays = {**original, "synthetic_reference_global_orient": original["synthetic_reference_global_orient"].astype(np.float64)}
            nan_arrays = {**original, "synthetic_reference_transl": original["synthetic_reference_transl"].copy()}
            nan_arrays["synthetic_reference_transl"][0, 0] = np.nan
            inf_arrays = {**original, "synthetic_reference_transl": original["synthetic_reference_transl"].copy()}
            inf_arrays["synthetic_reference_transl"][0, 1] = np.inf
            cases = {
                "wrong_sha": variant("wrong_sha", corrupt_append=False, recompute_sha=False, payload_mutator=lambda p: {**p, "fixture_sha256": "0" * 64}),
                "missing_field": variant("missing", missing_arrays),
                "extra_field": variant("extra", extra_arrays),
                "wrong_shape": variant("shape", shape_arrays),
                "wrong_dtype": variant("dtype", dtype_arrays),
                "nan": variant("nan", nan_arrays),
                "inf": variant("inf", inf_arrays),
                "path_traversal": variant("traversal", payload_mutator=lambda p: {**p, "fixture": "../human_gradient_r4b21_poses.npz"}),
            }
            for name, manifest_path in cases.items():
                with self.subTest(control=name):
                    with self.assertRaises(FixtureValidationError):
                        load_fixture_arrays(manifest_path, PUBLIC_CASE_IDS)
            with self.subTest(control="wrong_case_identity_expected"):
                with self.assertRaises(FixtureValidationError):
                    load_fixture_cases(MANIFEST, ("synthetic_reference", "wrong_case"))
            with self.subTest(control="wrong_case_identity_manifest"):
                bad_manifest = variant("case_id", payload_mutator=lambda p: {**p, "case_ids": ["synthetic_reference", "other_case"]})
                with self.assertRaises(FixtureValidationError):
                    load_fixture_arrays(bad_manifest, PUBLIC_CASE_IDS)
            with self.subTest(control="pickle_forbidden"):
                pickle_dir = self.temp_root / "pickle"
                pickle_dir.mkdir()
                npz_path = pickle_dir / "human_gradient_r4b21_poses.npz"
                np.savez(pickle_dir / "obj.npz", value=np.array([{"private": 1}], dtype=object))
                shutil.copyfile(pickle_dir / "obj.npz", npz_path)
                import hashlib
                payload = json.loads(json.dumps(base_payload))
                payload["fixture_sha256"] = hashlib.sha256(npz_path.read_bytes()).hexdigest()
                (pickle_dir / "human_gradient_r4b21.json").write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(FixtureValidationError):
                    load_fixture_arrays(pickle_dir / "human_gradient_r4b21.json", PUBLIC_CASE_IDS)


@unittest.skipUnless(TEMPLATE_PATH is not None, "local licensed SMPL-X template not supplied via AZIMUTH_MODEL_DIR/AZIMUTH_SMPLX_TEMPLATE")
class HumanGradientR4B21Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template, cls.model32, cls.model64 = build_models()
        cls.cases32 = load_fixture_cases(MANIFEST, PUBLIC_CASE_IDS)
        cls.cases64 = {name: (torch.as_tensor(pose, dtype=torch.float64), torch.as_tensor(trans, dtype=torch.float64)) for name, (pose, trans) in cls.cases32.items()}
        cls.weights = cls.model64.weights.detach().cpu().numpy()

    def test_double_precision_path_is_full_float64(self):
        from azimuth.human import kinematics, skinning
        self.assertTrue(all(value.dtype == torch.float64 for value in self.model64.state_dict().values()))
        pose, translation = self.cases64[PUBLIC_CASE_IDS[0]]
        local = kinematics.local_rotations(pose)
        self.assertEqual(local.dtype, torch.float64)
        with torch.no_grad():
            vertices, joints = self.model64(pose, translation)
            rotations, posed_joints = kinematics.forward_skeleton(local, self.model64.parents, self.model64.rest_joints, self.model64.joint_offsets)
            skinned = skinning.skin_vertices(self.model64.template, self.model64.pose_basis, self.model64.weights, local, rotations, posed_joints, self.model64.rest_joints)
        self.assertEqual(vertices.dtype, torch.float64)
        self.assertEqual(joints.dtype, torch.float64)
        self.assertEqual(skinned.dtype, torch.float64)
        self.assertTrue(torch.isfinite(vertices).all() and torch.isfinite(joints).all())
        pose32, translation32 = self.cases32[PUBLIC_CASE_IDS[0]]
        with torch.no_grad():
            vertices32, joints32 = self.model32(torch.as_tensor(pose32), torch.as_tensor(translation32))
        self.assertEqual(vertices32.dtype, torch.float32)
        self.assertEqual(joints32.dtype, torch.float32)

    def test_terminal_skin_gradients_match_double_central_difference(self):
        _assert_terminal_gradients(self, self.model64, self.cases64)

    def test_terminal_joint_center_stationary_while_skin_moves(self):
        for case_id, (pose, translation) in self.cases64.items():
            for joint in (27, 42):
                loss, meta = make_loss(self.model64, pose, translation, joint, "projection")
                _, vector, _ = gradient_autograd(loss, pose, translation, joint=joint)
                fd_vector = [central_difference(loss, pose, translation, joint, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
                self.assertTrue(validate_gradient_sample(vector, fd_vector, require_nonzero=True)["pass"], f"{case_id} joint={joint}")
                center_loss, _ = make_loss(self.model64, pose, translation, joint, "joint_center")
                center_grad, center_vector, _ = gradient_autograd(center_loss, pose, translation, joint=joint)
                self.assertEqual(center_grad, 0.0)
                self.assertTrue(torch.equal(center_vector, torch.zeros_like(center_vector)))
                target_pose = pose.clone(); target_pose[joint, 0] += 0.05
                with torch.no_grad():
                    before_v, before_j = self.model64(pose, translation)
                    after_v, after_j = self.model64(target_pose, translation)
                ids = torch.as_tensor(meta["vertex_indices"])
                moved_skin = (after_v[ids] - before_v[ids]).norm(dim=1).max().item()
                moved_center = (after_j[joint] - before_j[joint]).norm().max().item()
                self.assertGreater(moved_skin, 0.0)
                self.assertEqual(moved_center, 0.0)

    def test_non_hand_joint_and_root_translation_controls(self):
        for case_id, (pose, translation) in self.cases64.items():
            for joint in (NON_HAND_JOINT,):
                loss, _ = make_loss(self.model64, pose, translation, joint, "projection")
                _, vector, _ = gradient_autograd(loss, pose, translation, joint=joint)
                fd_vector = [central_difference(loss, pose, translation, joint, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
                self.assertTrue(validate_gradient_sample(vector, fd_vector, require_nonzero=True)["pass"], case_id)
            loss, _ = make_loss(self.model64, pose, translation, 27, "projection")
            _, ag_t, _ = gradient_autograd(loss, pose, translation, variable="translation")
            fd_t = [central_difference(loss, pose, translation, 0, axis, PRIMARY_STEP, variable="translation")["finite_difference"] for axis in range(3)]
            self.assertTrue(validate_gradient_sample(ag_t, fd_t, require_nonzero=True)["pass"], case_id)

    def test_comparator_negative_controls_detect_injected_failures(self):
        pose, translation = self.cases64[PUBLIC_CASE_IDS[0]]
        controls = _negative_control_vectors(self.model64, pose, translation)
        self.assertTrue(validate_gradient_sample(controls["ag27"], controls["fd27"], require_nonzero=True)["pass"])
        self.assertTrue(validate_gradient_sample(controls["ag_sq"], controls["fd_sq"], require_nonzero=True)["pass"])
        self.assertTrue(validate_gradient_sample(controls["ag_t"], controls["fd_t"], require_nonzero=True)["pass"])
        invalid = {
            "flipped_sign": (-controls["ag27"], controls["fd27"]),
            "swapped_left_right_joint": (controls["ag42"], controls["fd27"]),
            "projection_scaled_1_5": (controls["ag27"] * 1.5, controls["fd27"]),
            "squared_scaled_1_5": (controls["ag_sq"] * 1.5, controls["fd_sq"]),
            "zero_vs_nonzero": (np.zeros(3), controls["fd27"]),
            "missing_detached_gradient": (None, controls["fd27"]),
            "translation_zero": (np.zeros(3), controls["fd_t"]),
        }
        for name, (autograd, reference) in invalid.items():
            with self.subTest(control=name):
                self.assertFalse(validate_gradient_sample(autograd, reference, require_nonzero=True)["pass"], name)

    def test_real_computation_chain_negative_controls(self):
        pose, translation = self.cases64[PUBLIC_CASE_IDS[0]]
        loss, meta = make_loss(self.model64, pose, translation, 27, "projection")
        weights = self.model64.weights.detach().cpu().numpy()[meta["vertex_indices"], 27]
        mask = torch.as_tensor(meta["vertex_indices"], dtype=torch.long)
        loss_weights = torch.as_tensor(weights, dtype=pose.dtype)
        def self_target_loss(p, t):
            vertices, _ = self.model64(p, t)
            current = vertices[mask]
            target = current.detach()
            return (loss_weights * ((current - target) ** 2).sum(dim=1)).sum()
        _, ag_self, _ = gradient_autograd(self_target_loss, pose, translation, joint=27)
        fd_self = [central_difference(self_target_loss, pose, translation, 27, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
        self.assertTrue(np.array_equal(np.asarray(ag_self, dtype=float), np.zeros(3)))
        self.assertTrue(np.array_equal(np.asarray(fd_self, dtype=float), np.zeros(3)))
        result_self = validate_gradient_sample(ag_self, fd_self, require_nonzero=True)
        self.assertFalse(result_self["pass"])
        self.assertEqual(result_self["reason"], "zero_gradient")
        sq_loss, _ = make_loss(self.model64, pose, translation, 27, "squared")
        target_pose = pose.clone(); target_pose[27] += torch.tensor(TARGET_OFFSET, dtype=pose.dtype)
        with torch.no_grad():
            target = self.model64(target_pose, translation)[0][mask].detach()
        def detached_prediction_loss(p, t):
            vertices, _ = self.model64(p, t)
            return (loss_weights * ((vertices[mask].detach() - target) ** 2).sum(dim=1)).sum()
        ag_detach, _, _ = gradient_autograd(detached_prediction_loss, pose, translation, joint=27)
        fd_detach = [central_difference(detached_prediction_loss, pose, translation, 27, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
        fd_detach_array = np.asarray(fd_detach, dtype=float)
        self.assertIsNone(ag_detach)
        self.assertTrue(np.isfinite(fd_detach_array).all())
        self.assertGreater(float(np.linalg.norm(fd_detach_array)), NEAR_ZERO)
        result_detach = validate_gradient_sample(ag_detach, fd_detach, require_nonzero=True)
        self.assertFalse(result_detach["pass"])
        self.assertEqual(result_detach["reason"], "missing_gradient")
        _, ag_valid, _ = gradient_autograd(sq_loss, pose, translation, joint=27)
        fd_valid = [central_difference(sq_loss, pose, translation, 27, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
        self.assertTrue(np.isfinite(np.asarray(fd_valid, dtype=float)).all())
        self.assertGreater(float(np.linalg.norm(np.asarray(fd_valid, dtype=float))), NEAR_ZERO)
        self.assertTrue(np.allclose(fd_detach_array, np.asarray(fd_valid, dtype=float), rtol=0.0, atol=0.0))
        valid_result = validate_gradient_sample(ag_valid, fd_valid, require_nonzero=True)
        self.assertTrue(valid_result["pass"])
        self.assertEqual(valid_result["reason"], "ok")


@unittest.skipUnless(TEMPLATE_PATH is not None and REAL_MANIFEST is not None and REAL_MANIFEST.is_file(), "local real-pose supplemental manifest not supplied via AZIMUTH_HUMAN_GRADIENT_REAL_MANIFEST")
class HumanGradientLocalPoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template, cls.model32, cls.model64 = build_models()
        cls.cases32 = load_fixture_cases(REAL_MANIFEST, REAL_CASE_IDS)
        cls.cases64 = {name: (torch.as_tensor(pose, dtype=torch.float64), torch.as_tensor(trans, dtype=torch.float64)) for name, (pose, trans) in cls.cases32.items()}

    def test_local_real_pose_terminal_gradients_match_double_central_difference(self):
        _assert_terminal_gradients(self, self.model64, self.cases64)

    def test_local_real_pose_joint_center_and_root_controls(self):
        for case_id, (pose, translation) in self.cases64.items():
            for joint in (27, 42):
                loss, _ = make_loss(self.model64, pose, translation, joint, "projection")
                _, vector, _ = gradient_autograd(loss, pose, translation, joint=joint)
                fd_vector = [central_difference(loss, pose, translation, joint, axis, PRIMARY_STEP)["finite_difference"] for axis in range(3)]
                self.assertTrue(validate_gradient_sample(vector, fd_vector, require_nonzero=True)["pass"], f"{case_id} joint={joint}")
                center_loss, _ = make_loss(self.model64, pose, translation, joint, "joint_center")
                center_grad, center_vector, _ = gradient_autograd(center_loss, pose, translation, joint=joint)
                self.assertEqual(center_grad, 0.0)
                self.assertTrue(torch.equal(center_vector, torch.zeros_like(center_vector)))
            loss, _ = make_loss(self.model64, pose, translation, 27, "projection")
            _, ag_t, _ = gradient_autograd(loss, pose, translation, variable="translation")
            fd_t = [central_difference(loss, pose, translation, 0, axis, PRIMARY_STEP, variable="translation")["finite_difference"] for axis in range(3)]
            self.assertTrue(validate_gradient_sample(ag_t, fd_t, require_nonzero=True)["pass"], case_id)


if __name__ == "__main__":
    unittest.main()
