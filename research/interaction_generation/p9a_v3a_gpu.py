"""Opt-in CUDA replay for the P9A-v3A energy factorial."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import p9a_v2_gpu as v2
from .body import load_shape_pose, save_shape_pose


CELLS = ("00", "10", "01", "11")


def preservation_config(cold, keep):
    """Compress the two phases and cosine schedule onto the declared probe length."""
    return {**cold, "optimization": {**cold["optimization"],
            "steps": keep["steps"], "stage_switch_step": keep["stage_switch_step"]}}


def validate_job(assets, input_hash, hold_hash):
    matches = [case for case, digest in assets["shape_inputs_sha256"].items() if digest == input_hash]
    if len(matches) != 1:
        raise ValueError("The runtime input is not registered exactly once.")
    case = matches[0]
    if hold_hash is not None and assets["preservation_pose_by_case"].get(case) != hold_hash:
        raise ValueError("The reference pose is not registered for preservation on this input.")
    return case


def require_open_matrix(protocol_path):
    """Honor a stop receipt, including one issued by a later preflight review."""
    stop = protocol_path.with_name("formal-matrix-stop.json")
    if stop.exists():
        raise ValueError(f"The formal matrix has been stopped. See {stop}.")


def _load_job(args):
    require_open_matrix(args.protocol)
    protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
    protocol_hash = v2._sha(args.protocol)
    assets = protocol["assets"]
    digests = dict(model_sha256=v2._sha(args.model), sdf_sha256=v2._sha(args.sdf),
                   input_sha256=v2._sha(args.input), planes_sha256=None)
    preflight = args.protocol.with_name("preflight-v3a.json")
    if v2._sha(preflight) != assets["v3a_preflight_receipt_sha256"]:
        raise ValueError("The exact P9A-v3A preflight receipt is required.")
    v2._verify_gate(args.protocol.with_name("optimization-gate.json"), protocol_hash, assets, digests)
    if args.cell != "00":
        baseline = json.loads(args.protocol.with_name("baseline-parity.json").read_text(encoding="utf-8-sig"))
        if baseline.get("passed") is not True or baseline.get("protocol_sha256") != protocol_hash:
            raise ValueError("Verify (0,0) against the frozen v2 endpoints before testing new cells.")
    hold_hash = None if args.hold_pose is None else v2._sha(args.hold_pose)
    case = validate_job(assets, digests["input_sha256"], hold_hash)
    return protocol, protocol_hash, digests, hold_hash, case


def _prepare_starts(args, body, arrays, inputs, protocol):
    config = protocol["gpu"]
    if args.hold_pose is None:
        starts, away, alignment = v2.build_starts(body, inputs, config, warm=True)
        return config, starts, away.tolist(), alignment
    q, t, betas = load_shape_pose(args.hold_pose)
    if not np.array_equal(betas, arrays["betas"]):
        raise ValueError("Preservation pose has a different fixed body shape.")
    save_shape_pose(args.output / "seed_keep_start.npz", q, t, betas)
    q, t = [torch.as_tensor(value, device=body.template.device) for value in (q, t)]
    fixed = preservation_config(config, protocol["v3a"]["preservation"])
    return fixed, [("seed_keep", q, t, t, {"frozen_pose_verbatim": True})], None, None


def run(args):
    from .p9a_v3a_energy import build_energy

    started = perf_counter()
    protocol, protocol_hash, digests, hold_hash, case = _load_job(args)
    config = protocol["gpu"]
    v2._set_deterministic_cuda()
    if not torch.cuda.is_available():
        raise RuntimeError("The registered P9A-v3A replay requires CUDA.")
    device = torch.device("cuda")
    arrays = v2.load_input(args.input, config["v2"]["planes"]["numeric_frame_tolerance"])
    body = v2.ShapeBodyModel(args.model, arrays["betas"]).to(device)
    inputs = {key: torch.as_tensor(value, device=device) for key, value in arrays.items()}
    sdf, cad_sha = v2._load_sdf(args.sdf, config["geometry"]["expected_voxel_m"], device)
    energy = build_energy(body, sdf, inputs, config, args.variant, tuple(map(int, args.cell)))
    args.output.mkdir(parents=True, exist_ok=False)
    config, starts, away, alignment = _prepare_starts(args, body, arrays, inputs, protocol)
    timing = dict(load_and_prepare_seconds=perf_counter()-started, pure_k4_seconds=0.,
                  warm_seconds=0., preservation_seconds=0.)
    seeds, traces, starts_hash = {}, {}, {}
    for start in starts:
        name, q, t, center, support = start
        starts_hash[name] = v2._pose_hash(q.cpu().numpy(), t.cpu().numpy())
        tick = perf_counter()
        torch.cuda.reset_peak_memory_stats()
        try:
            history, row = v2._optimize(body, energy, start, config, args.output / f"{name}.npz",
                                        arrays["betas"])
            for suffix, values in zip(("", "_sites", "_self"), history, strict=True):
                traces[name+suffix] = values
        except RuntimeError as error:
            row = dict(status="error", error=str(error))
        elapsed = perf_counter()-tick
        row.setdefault("timing", {})["total_seconds"] = elapsed
        row["seed_grounding"] = support
        row["root_box_center_native_m"] = center.tolist()
        row["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        bucket = ("preservation_seconds" if hold_hash else
                  "warm_seconds" if name.startswith("seed_warm") else "pure_k4_seconds")
        timing[bucket] += elapsed
        seeds[name] = row
        print(f"{name}: {row['status']} ({elapsed:.2f} s)", flush=True)
    ranked = [] if hold_hash else v2.blind_rank(seeds, config["v2"]["selection"]["penetration_epsilon_m"])
    selected = ranked[0] if ranked else None
    trace_file = args.output / "trace.npz"
    np.savez(trace_file, columns=np.asarray(v2.READOUT), site_columns=np.asarray(v2.SITE_METRICS),
             proxy_columns=np.asarray(v2.PROXY_FIELDS), proxy_regions=np.asarray(energy.proxy.regions), **traces)
    timing["total_wall_seconds"] = perf_counter()-started
    record = dict(protocol_sha256=protocol_hash, variant=args.variant, cell=args.cell, case=case,
                  mode="preservation" if hold_hash else "cold_with_diagnostic_warm",
                  cad_sha256=cad_sha, **digests, torch=torch.__version__, device=torch.cuda.get_device_name(),
                  torch_deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  sdf_range_m=[sdf[1].tolist(), sdf[2].tolist()], selected_id=selected,
                  selected_sha256=seeds[selected]["sha256"] if selected else None,
                  selected_pose_sha256=seeds[selected]["pose_sha256"] if selected else None,
                  ranked_ids=ranked, seeds=seeds, start_pose_sha256=starts_hash, initial_back_direction_xy=away,
                  raw_ground_alignment=alignment, timing=timing,
                  trace=dict(file=trace_file.name, sha256=v2._sha(trace_file), columns=v2.READOUT))
    if hold_hash:
        name = "seed_keep_start.npz"
        record["start"] = dict(file=name, sha256=v2._sha(args.output / name), source_sha256=hold_hash,
                               pose_sha256=starts_hash["seed_keep"])
    v2._json(args.output / "sealed.json", record)


def main():
    v2.install_intent_read_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "model", "sdf", "protocol", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=v2.VARIANTS)
    parser.add_argument("--cell", required=True, choices=CELLS)
    parser.add_argument("--hold-pose", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
