"""Run a new r2 factorial cell under its own preflight and asset lock."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from . import p9a_v2_gpu as v2
from . import p9a_v3a_gpu as v3
from .body import save_shape_pose


CELLS = ("10", "01", "11")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require_admission(protocol_path):
    """Use the same independent hard gates in the launcher and CUDA process."""
    v3.require_open_matrix(protocol_path)
    root = protocol_path.parent
    protocol, protocol_hash = read(protocol_path), sha(protocol_path)
    design = protocol["r2"]
    history = root / "historical-00-reference.json"
    if (sha(history) != design["historical_reference_sha256"]
            or read(history).get("historical_reuse_verified") is not True):
        raise ValueError("The historical 00 reference must pass compatibility checks.")
    fixture_hash = sha(root / "preflight-fixtures.json")
    receipt_path = root / "preflight-v3a-r2.json"
    receipt = read(receipt_path)
    if (fixture_hash != design["preflight_fixtures_sha256"]
            or receipt.get("fixtures_sha256") != fixture_hash
            or receipt.get("protocol_sha256") != protocol_hash
            or receipt.get("source_sha256") != protocol["code_fingerprints"]
            or receipt.get("passed") is not True or receipt.get("exit_code") != 0
            or not all(receipt.get(f"gate_{i}", {}).get("passed") is True for i in range(1, 7))):
        raise ValueError("All six r2 preflight gates must pass under the exact protocol.")
    repo = Path(__file__).resolve().parents[2]
    for name, digest in protocol["code_fingerprints"].items():
        if sha(repo / name) != digest:
            raise ValueError(f"The registered r2 source changed: {name}")
    return protocol, protocol_hash, sha(receipt_path)


def binding(args, protocol_hash, preflight_hash, digests):
    return {
        "cell": args.cell, "protocol_sha256": protocol_hash,
        "preflight_sha256": preflight_hash, "input_sha256": digests["input_sha256"],
        "sdf_sha256": digests["sdf_sha256"], "model_sha256": digests["model_sha256"],
        "hold_pose_sha256": digests["hold_pose_sha256"], "variant": args.variant,
        "input": str(args.input.resolve()), "output": str(args.output.resolve()),
    }


def load_job(args):
    protocol, protocol_hash, preflight_hash = require_admission(args.protocol)
    assets = protocol["assets"]
    digests = {
        "model_sha256": sha(args.model), "sdf_sha256": sha(args.sdf),
        "input_sha256": sha(args.input), "planes_sha256": None,
        "hold_pose_sha256": None if args.hold_pose is None else sha(args.hold_pose),
    }
    for key in ("model_sha256", "sdf_sha256"):
        if digests[key] != assets[key]:
            raise ValueError(f"Locked asset mismatch: {key}.")
    case = v3.validate_job(assets, digests["input_sha256"], digests["hold_pose_sha256"])
    if args.output.resolve().parent == args.protocol.resolve().parent or not args.output.resolve().is_relative_to(
            args.protocol.resolve().parent / "cells" / args.cell):
        raise ValueError("The r2 output must stay in its registered cell directory.")
    descriptor = read(args.launch_binding)
    expected = binding(args, protocol_hash, preflight_hash, digests)
    if descriptor.get("binding") != expected or descriptor.get("code_fingerprints") != protocol["code_fingerprints"]:
        raise ValueError("The launch binding differs from the registered process.")
    fixture = descriptor.get("fixture")
    file = args.input.parent / "intent.json"
    if args.hold_pose is None:
        if (fixture not in protocol["r2"]["intent_fixtures"].values()
                or file.is_file() != fixture["exists"]):
            raise ValueError("The registered intent fixture state is absent or wrong.")
    elif fixture is not None:
        raise ValueError("Preservation does not use a cold-start intent fixture.")
    return protocol, protocol_hash, preflight_hash, digests, case, fixture


def run(args):
    from . import p9a_v3a_r2_energy as proposal

    started = perf_counter()
    protocol, protocol_hash, preflight_hash, digests, case, fixture = load_job(args)
    source = Path(proposal.__file__).resolve()
    relative = source.relative_to(Path(__file__).resolve().parents[2]).as_posix()
    if sha(source) != protocol["code_fingerprints"].get(relative):
        raise ValueError("The actual imported CAD proposal is outside the execution lock.")
    config = protocol["gpu"]
    v2._set_deterministic_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("The registered r2 replay requires CUDA.")
    registered = protocol["r2"]["execution"]["registered_devices"]["cuda"]
    if (Path(sys.executable).resolve() != Path(registered["python"]).resolve()
            or platform.python_version() != registered["python_version"]
            or torch.__version__ != registered["torch"] or np.__version__ != registered["numpy"]
            or torch.version.cuda != registered["cuda_version"]
            or torch.cuda.get_device_name() != registered["device"]):
        raise ValueError("CUDA job differs from the registered interpreter or device.")
    device = torch.device("cuda")
    arrays = v2.load_input(args.input, config["v2"]["planes"]["numeric_frame_tolerance"])
    body = v2.ShapeBodyModel(args.model, arrays["betas"]).to(device)
    inputs = {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}
    sdf, cad_sha = v2._load_sdf(args.sdf, config["geometry"]["expected_voxel_m"], device)
    energy = proposal.build_energy(body, sdf, inputs, config, args.variant, tuple(map(int, args.cell)))
    args.output.mkdir(parents=True, exist_ok=False)
    config, starts, away, alignment = v3._prepare_starts(args, body, arrays, inputs, protocol)
    timing = dict(load_and_prepare_seconds=perf_counter() - started, pure_k4_seconds=0.,
                  warm_seconds=0., preservation_seconds=0.)
    seeds, traces, starts_hash, start_artifacts, cad_traces = {}, {}, {}, {}, {}
    for start in starts:
        name, q, t, center, support = start
        q_initial, t_initial = q.cpu().numpy(), t.cpu().numpy()
        starts_hash[name] = v2._pose_hash(q_initial, t_initial)
        native_start = args.output / f"{name}_start.npz"
        if args.hold_pose is None:
            save_shape_pose(native_start, q_initial, t_initial, arrays["betas"])
        start_artifacts[name] = dict(file=native_start.name, sha256=sha(native_start),
                                     pose_sha256=starts_hash[name])
        tick = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        if args.cell[0] == "1":
            energy.audit_trace = []
        try:
            history, row = v2._optimize(body, energy, start, config, args.output / f"{name}.npz", arrays["betas"])
            for suffix, values in zip(("", "_sites", "_self"), history, strict=True):
                traces[name + suffix] = values
            if args.cell[0] == "1":
                cad_traces[name] = torch.stack(energy.audit_trace).cpu().numpy()
        except RuntimeError as error:
            row = dict(status="error", error=str(error))
        elapsed = perf_counter() - tick
        row.setdefault("timing", {})["total_seconds"] = elapsed
        row["seed_grounding"] = support
        row["root_box_center_native_m"] = center.tolist()
        row["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        bucket = ("preservation_seconds" if args.hold_pose else
                  "warm_seconds" if name.startswith("seed_warm") else "pure_k4_seconds")
        timing[bucket] += elapsed
        seeds[name] = row
        print(f"{name}: {row['status']} ({elapsed:.2f} s)", flush=True)
    ranked = [] if args.hold_pose else v2.blind_rank(seeds, config["v2"]["selection"]["penetration_epsilon_m"])
    selected = ranked[0] if ranked else None
    trace_file = args.output / "trace.npz"
    np.savez(trace_file, columns=np.asarray(v2.READOUT), site_columns=np.asarray(v2.SITE_METRICS),
             proxy_columns=np.asarray(v2.PROXY_FIELDS), proxy_regions=np.asarray(energy.proxy.regions), **traces)
    cad_trace_file = args.output / "cad-trace.npz"
    if cad_traces:
        np.savez(cad_trace_file, columns=np.asarray(proposal.CAD_AUDIT_COLUMNS), **cad_traces)
    timing["total_wall_seconds"] = perf_counter() - started
    record = dict(protocol_sha256=protocol_hash, preflight_sha256=preflight_hash,
                  binding_sha256=sha(args.launch_binding), fixture=fixture,
                  variant=args.variant, cell=args.cell, case=case,
                  mode="preservation" if args.hold_pose else "cold_with_diagnostic_warm",
                  cad_sha256=cad_sha, **digests, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  sdf_range_m=[sdf[1].tolist(), sdf[2].tolist()], selected_id=selected,
                  selected_sha256=seeds[selected]["sha256"] if selected else None,
                  selected_pose_sha256=seeds[selected]["pose_sha256"] if selected else None,
                  ranked_ids=ranked, seeds=seeds, start_pose_sha256=starts_hash, start_artifacts=start_artifacts,
                  initial_back_direction_xy=away, raw_ground_alignment=alignment, timing=timing,
                  trace=dict(file=trace_file.name, sha256=sha(trace_file), columns=v2.READOUT))
    if cad_traces:
        record["cad_trace"] = dict(file=cad_trace_file.name, sha256=sha(cad_trace_file),
                                   columns=proposal.CAD_AUDIT_COLUMNS, every_step=True)
    if args.hold_pose:
        record["start"] = {**start_artifacts["seed_keep"], "source_sha256": digests["hold_pose_sha256"]}
    v2._json(args.output / "sealed.json", record)


def main():
    v2.install_intent_read_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "model", "sdf", "protocol", "output", "launch-binding"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=v2.VARIANTS)
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--hold-pose", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
