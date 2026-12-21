"""Independent research CLI. Read pose parameters only, never adjacent mesh/check files."""
import argparse
import json
from pathlib import Path
from zipfile import BadZipFile

from azimuth.adapters.assets import resolve_project_target
from azimuth.adapters.replay_assets import resolver, cad_inputs
from azimuth.human.pose import BodyPose
from azimuth.pipeline.research_output import research_output
from azimuth.verification.environment import Binding, Request, body_parameters, interrupted, strategy, verify


def request_for(project_root, pose, furniture_id, *, policy, body_policy=None, historical_cad=None,
                cad_sha256=None, surfaces_sha256=None, interaction_policy=None,
                intent=None, intent_sha256=None):
    strategy(policy)
    body_parameters(body_policy, policy)
    assets = resolver(project_root)
    limits = None
    if body_policy:
        from azimuth.verification.joint_limits import ASSET
        table = assets.resolve(ASSET, expected_kind="human_asset").require_content_verified()
        limits = Binding(table.ref.logical_id, table.ref.version, table.path, table.ref.sha256)
    if not isinstance(pose, BodyPose):
        pose = resolve_project_target(assets.context, pose, label="candidate pose", allow_missing_parent=True)
        if not pose.is_relative_to(assets.context.project_root / "outputs"):
            raise ValueError("Expected a project run output")
        if pose.suffix.lower() != ".npz":
            raise ValueError("Expected a pose archive")
    ref = assets.resolve("smplx_neutral_template", expected_kind="human_template").require_content_verified()
    template = Binding(ref.ref.logical_id, ref.ref.version, ref.path, ref.ref.sha256)

    def build(version, members):
        bound = None
        if intent is not None or intent_sha256 is not None:
            from azimuth.interaction.intent import bind
            if intent is None or interaction_policy != "static/1":
                raise ValueError("Expected static intent and independent pin")
            path = resolve_project_target(assets.context, intent, label="task intent")
            if path.suffix.lower() != ".json" or not path.is_relative_to(assets.context.project_root / "outputs"):
                raise ValueError("Expected a project task JSON")
            bound = bind(path.read_bytes(), intent_sha256, furniture_id, template.digest,
                         members["cad_mesh"][1], members["surfaces"][1])
        return Request(pose, template, furniture_id, version, members, policy, body_policy, limits,
                       interaction_policy, bound)

    if historical_cad is None:
        if cad_sha256 is not None or surfaces_sha256 is not None:
            raise ValueError("Unexpected external CAD hashes")
        bundle = assets.resolve_bundle(furniture_id, expected_kind="furniture_bundle").require_content_verified()
        members = {m.role: (m.path, m.sha256) for m in bundle.members if m.content_verified and
                   m.role in ("cad_mesh", "surfaces", "collision_contract", "collision_regions")}
        return build(bundle.bundle.version, members)
    root = Path(historical_cad)
    if (policy != "cad/1" or not root.is_absolute() or furniture_id != root.name
            or not furniture_id.startswith("s2_") or not cad_sha256 or not surfaces_sha256):
        raise ValueError("Expected explicitly pinned Stage 2 CAD")
    if root.resolve().is_relative_to(assets.context.project_root):
        raise ValueError("Project CAD requires a registered bundle")
    cad_inputs(assets, {"cad": cad_sha256, "surfaces": surfaces_sha256}, root)
    members = {"cad_mesh": (root / "furniture.obj", cad_sha256),
               "surfaces": (root / "surfaces.json", surfaces_sha256)}
    return build("stage2/1", members)


def run(project_root, pose, furniture_id, output, *, policy, **archive):
    body_parameters(archive.get("body_policy"), policy)
    dest = research_output(project_root, output)
    strategy(policy)
    try:
        result = verify(request_for(project_root, pose, furniture_id, policy=policy, **archive))
    except (OSError, KeyError, ImportError, ValueError, BadZipFile, FloatingPointError, RuntimeError) as exc:
        if isinstance(exc, (OSError, KeyError, ImportError)) or str(exc).startswith("Project asset unavailable:"):
            code = "missing_evidence"
        elif isinstance(exc, (FloatingPointError, RuntimeError)):
            code = "numerical_failure"
        else:
            code = "invalid_input"
        result = interrupted(policy, code, str(exc), body_policy=archive.get("body_policy"),
                             interaction_policy=archive.get("interaction_policy"))
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    dest = research_output(project_root, dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf8") as stream:
        stream.write(payload)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path)
    parser.add_argument("furniture_id")
    parser.add_argument("output", type=Path)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--policy", required=True, choices=("expanded/1", "placement/1", "cad/1"))
    parser.add_argument("--body-policy", choices=("body/1",))
    parser.add_argument("--interaction-policy", choices=("seat", "sit_seat", "lean_back", "touch_back",
                                                         "stand_beside", "static/1"))
    parser.add_argument("--intent", type=Path)
    parser.add_argument("--intent-sha256")
    parser.add_argument("--historical-cad", type=Path)
    parser.add_argument("--cad-sha256")
    parser.add_argument("--surfaces-sha256")
    result = run(**vars(parser.parse_args()))
    print(result["policy_status"])
    return {"PASS": 0, "FAIL": 1}.get(result["policy_status"], 2)


if __name__ == "__main__":
    raise SystemExit(main())
