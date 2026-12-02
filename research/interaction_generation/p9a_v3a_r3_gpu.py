"""Run an r3 factorial cell under its own preflight and asset lock."""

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
from .body import load_shape_pose, save_shape_pose


CELLS = ("10", "01", "11")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


VARIANT = "loo_weighted_2d"


def check_registered_root(protocol_path, registered_root):
    if protocol_path.resolve() != Path(registered_root).resolve() / "protocol.json":
        raise ValueError("Protocol must be opened in its registered run directory.")


def check_variant(variant):
    if variant != VARIANT:
        raise ValueError("The observation variant was not registered.")


def require_preflight(protocol_path):
    """Check only the six gates and their binding, before sealing admission."""
    canonical = protocol_path.resolve()
    v3.require_open_matrix(canonical)
    if canonical != protocol_path.absolute():
        raise ValueError("Protocol must be opened in its registered run directory.")
    root = canonical.parent
    protocol, protocol_hash = read(protocol_path), sha(protocol_path)
    design = protocol["r3"]
    check_registered_root(protocol_path, design["audit_root"])
    if (root / "protocol.sha256").read_text(encoding="utf-8").strip() != protocol_hash:
        raise ValueError("The protocol fingerprint changed.")
    history = root / "historical-reference.json"
    if (sha(history) != design["historical_reference_sha256"]
            or read(history).get("historical_reuse_verified") is not True):
        raise ValueError("The historical reference is not verified.")
    fixture_hash = sha(root / "preflight-fixtures.json")
    program_hash = sha(root / "preflight-r3.py")
    receipt_path = root / "preflight-r3.json"
    receipt = read(receipt_path)
    if (fixture_hash != design["preflight_fixtures_sha256"]
            or receipt.get("fixtures_sha256") != fixture_hash
            or receipt.get("protocol_sha256") != protocol_hash
            or receipt.get("source_sha256") != protocol["code_fingerprints"]
            or receipt.get("program_sha256") != program_hash
            or program_hash != design["preflight_program_sha256"]
            or receipt.get("passed") is not True or receipt.get("exit_code") != 0
            or not all(receipt.get(f"gate_{i}", {}).get("passed") is True for i in range(1, 7))):
        raise ValueError("All six r3 gates and the exact preflight program must pass.")
    repo = Path(__file__).resolve().parents[2]
    for name, digest in protocol["code_fingerprints"].items():
        if sha(repo / name) != digest:
            raise ValueError(f"The registered r3 source changed: {name}")
    return protocol, protocol_hash, sha(receipt_path)


def admission_record(protocol_path, protocol_hash, preflight_hash):
    return {
        "audit_root": str(protocol_path.resolve().parent),
        "protocol_sha256": protocol_hash, "preflight_sha256": preflight_hash,
    }


def require_admission(protocol_path):
    protocol, protocol_hash, preflight_hash = require_preflight(protocol_path)
    receipt = protocol_path.with_name("admission.json")
    if read(receipt) != admission_record(protocol_path, protocol_hash, preflight_hash):
        raise ValueError("The passed preflight receipt is not sealed to this run.")
    return protocol, protocol_hash, preflight_hash


def complete_seed(seed, steps):
    return seed.get("status") == "completed" and seed.get("steps") == steps


def _require_B_artifacts(folder, seal):
    seed = seal["seeds"]["seed_keep"]
    if not complete_seed(seed, 50):
        raise ValueError("B seed did not complete 50 steps.")
    records = (("seed_keep_start.npz", seal["start"]), ("seed_keep.npz", seed),
               ("seed_keep_step0.npz", seed["step0"]), ("trace.npz", seal["trace"]))
    for name, record in records:
        if record["file"] != name or sha(folder / name) != record["sha256"]:
            raise ValueError(f"B artifact failed its seal: {name}")
    for name, _ in records[:3]:
        if not all(np.isfinite(field).all() for field in load_shape_pose(folder / name)):
            raise ValueError(f"B contains an invalid pose: {name}")
    with np.load(folder / "trace.npz", allow_pickle=False) as archive:
        checks = [archive[key] for key in ("seed_keep", "seed_keep_sites", "seed_keep_self")]
        curve = checks[0]
        regions = archive["proxy_regions"]
        columns = (v2.READOUT, v2.SITE_METRICS, v2.PROXY_FIELDS)
        if any(tuple(archive[key]) != tuple(names)
               for key, names in zip(("columns", "site_columns", "proxy_columns"), columns, strict=True)):
            raise ValueError("B trace has an unregistered schema.")
        if (curve.shape != (51, len(v2.READOUT))
                or checks[1].shape != (51, 4, len(v2.SITE_METRICS))
                or regions.ndim != 1 or not len(regions) or len(set(regions)) != len(regions)
                or checks[2].shape != (51, len(regions), len(v2.PROXY_FIELDS))
                or any(len(item) != 51 or not np.isfinite(item).all() for item in checks)
                or not np.array_equal(curve[:, 0], np.arange(51))
                or not np.array_equal(curve[:, 1], np.r_[np.ones(25), np.full(26, 2)])):
            raise ValueError("B trace is incomplete, nonfinite or uses another schedule/schema.")


def require_complete_B(root, protocol, protocol_hash, admission_hash):
    """A scientific B failure is valid once the 50-step run is complete."""
    for cell in CELLS:
        for shape in ("neutral", "short_slender"):
            folder = root / "cells" / cell / "kept" / shape
            try:
                seal_path, launch_path = folder / "sealed.json", folder / "launch.json"
                seal, launch = read(seal_path), read(launch_path)
                descriptor = folder.with_name(folder.name + "-binding.json")
                bound = read(descriptor)["binding"]
                case = f"p6c/{shape}"
                registered_pose = protocol["assets"]["preservation_pose_by_case"][case]
                registered_input = protocol["assets"]["shape_inputs_sha256"][case]
                if (launch["exit_code"] != 0 or launch["passed"] is not True
                        or launch["sealed_sha256"] != sha(seal_path)
                        or not (sha(descriptor) == launch["binding_sha256"] == seal["binding_sha256"])
                        or not (admission_hash == launch["admission_sha256"] == seal["admission_sha256"]
                                == bound["admission_sha256"])
                        or not (protocol_hash == launch["protocol_sha256"] == seal["protocol_sha256"]
                                == bound["protocol_sha256"])
                        or not (launch["preflight_sha256"] == seal["preflight_sha256"]
                                == bound["preflight_sha256"])
                        or seal["cell"] != cell or bound["cell"] != cell or seal["case"] != case
                        or Path(bound["output"]).resolve() != folder.resolve()
                        or seal["mode"] != "preservation" or seal["variant"] != VARIANT
                        or not (registered_pose == seal["hold_pose_sha256"] == bound["hold_pose_sha256"]
                                == seal["start"]["source_sha256"])
                        or not (registered_input == seal["input_sha256"] == launch["input_sha256"]
                                == bound["input_sha256"])):
                    raise ValueError("B launch and seal do not match.")
                _require_B_artifacts(folder, seal)
            except (ValueError, KeyError, OSError) as error:
                raise ValueError(f"C requires six complete r3 B jobs; {cell}/{shape}: {error}") from error


def load_job(args):
    check_variant(args.variant)
    protocol, protocol_hash, preflight_hash = require_admission(args.protocol)
    root = args.protocol.resolve().parent
    admission_sha = sha(root / "admission.json")
    assets = protocol["assets"]
    input_sha = sha(args.input)
    hold_sha = None if args.hold_pose is None else sha(args.hold_pose)
    case = v3.validate_job(assets, input_sha, hold_sha)
    case_root = root / "cells" / args.cell / "cases" / case
    output = args.output.resolve()
    if hold_sha:
        expected = root / "cells" / args.cell / "kept" / case.split("/")[-1]
        permitted = [(case_root / "input.npz", expected)]
    else:
        permitted = [(case_root / "input.npz", case_root / "gpu" / VARIANT)]
        for mode in ("removed", "replaced"):
            target = case_root / "negative-controls" / mode
            permitted.append((target / "input.npz", target / "gpu"))
    if (args.input.resolve(), output) not in permitted:
        raise ValueError("Input or output is outside the registered case directory.")
    descriptor = read(args.launch_binding)
    if args.launch_binding.resolve() != output.with_name(output.name + "-binding.json"):
        raise ValueError("Launch descriptor is outside the registered job directory.")
    if hold_sha is None:
        require_complete_B(root, protocol, protocol_hash, admission_sha)
    digests = {
        "model_sha256": sha(args.model), "sdf_sha256": sha(args.sdf), "input_sha256": input_sha,
        "planes_sha256": None, "hold_pose_sha256": hold_sha,
        "admission_sha256": admission_sha,
    }
    for key in ("model_sha256", "sdf_sha256"):
        if digests[key] != assets[key]:
            raise ValueError(f"Locked asset mismatch: {key}.")
    expected = binding(args, protocol_hash, preflight_hash, digests)
    expected["admission_sha256"] = admission_sha
    if descriptor.get("binding") != expected or descriptor.get("code_fingerprints") != protocol["code_fingerprints"]:
        raise ValueError("The launch binding differs from the registered process.")
    fixture = descriptor.get("fixture")
    registered = protocol["r3"]["intent_fixtures"]
    if hold_sha is None:
        mode = output.parent.name if output.parent.name in ("removed", "replaced") else "baseline"
        if fixture != registered[mode] or (args.input.parent / "intent.json").is_file() != fixture["exists"]:
            raise ValueError("Bad registered intent fixture state.")
    elif fixture is not None:
        raise ValueError("Preservation does not use a cold-start intent fixture.")
    return protocol, protocol_hash, preflight_hash, digests, case, fixture


def binding(args, protocol_hash, preflight_hash, digests):
    return {
        "cell": args.cell, "protocol_sha256": protocol_hash,
        "preflight_sha256": preflight_hash, "input_sha256": digests["input_sha256"],
        "sdf_sha256": digests["sdf_sha256"], "model_sha256": digests["model_sha256"],
        "hold_pose_sha256": digests["hold_pose_sha256"], "variant": args.variant,
        "input": str(args.input.resolve()), "output": str(args.output.resolve()),
    }


def run(args):
    from . import p9a_v3a_r2_energy as proposal
    from .p9a_v3a_r3_telemetry import optimize

    started = perf_counter()
    protocol, protocol_hash, preflight_hash, digests, case, fixture = load_job(args)
    source = Path(proposal.__file__).resolve()
    relative = source.relative_to(Path(__file__).resolve().parents[2]).as_posix()
    if sha(source) != protocol["code_fingerprints"].get(relative):
        raise ValueError("The actual imported CAD proposal is outside the execution lock.")
    config = protocol["gpu"]
    v2._set_deterministic_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("The registered r3 replay requires CUDA.")
    registered = protocol["r3"]["execution"]["registered_devices"]["cuda"]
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
            history, row = optimize(body, energy, start, config, args.output / f"{name}.npz", arrays["betas"])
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
    record["admission_sha256"] = sha(args.protocol.parent / "admission.json")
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
