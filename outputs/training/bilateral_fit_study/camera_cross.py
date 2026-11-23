"""Compare each locked pose with the two registered camera-slot triplets."""

from pathlib import Path
from statistics import mean
import sys

import torch

from run_fit import HERE, OLD, PROTOCOL, RESULTS, STEPS, hashes, prior, setup, source, start
from bar_data import CACHE, training_data
from run_diagnostics import LOCK, select_rows

sys.path.insert(0, str(HERE.with_name("normal_support_diagnostic")))
from oracle_replay import score


CAMERA_FIELDS = slice(1170, 1186)
POSE_SPLITS = {"train": "fixed_train", "val": "fixed_val"}


def cameras_in_chair_frame(poses):
    vectors = poses.tokens[..., CAMERA_FIELDS]
    rotation = vectors[..., :9].unflatten(-1, (3, 3))
    translation = vectors[..., 9:12]
    centers = -torch.einsum("...ij,...i->...j", rotation, translation)
    inward = torch.nn.functional.normalize(poses.joints[:, None, 0, :] - centers, dim=-1)
    pairs = torch.triu_indices(3, 3, offset=1)
    dot = (inward[:, pairs[0]] * inward[:, pairs[1]]).sum(-1).clamp(-1., 1.)
    angles = torch.rad2deg(torch.acos(dot))
    assert centers.shape == (len(poses.items), 3, 3) and centers.isfinite().all()
    return centers, dict(min_pair_angle_deg=float(angles.min()), mean_pair_angle_deg=float(angles.mean()),
                         max_pair_angle_deg=float(angles.max()))


def make_crossed(runtime, original, seal, audited):
    archive = dict(zip(POSE_SPLITS, training_data(runtime), strict=True))
    slots = {key: tuple(entry["cameras"]) for key, entry in seal["split"].items()}
    specs = []
    data = dict(original)
    cams = {}
    absent = []
    for pose_split, old_key in POSE_SPLITS.items():
        definition = seal["split"][pose_split]
        base = original[old_key]
        both = audited[old_key]["both_indices"]
        assert len(both) == 16 and len(set(both)) == 16
        assert [base.items[i]["row"]["id"] for i in both] == audited[old_key]["both_ids"]
        for camera_split, views in slots.items():
            recorded_views = archive[pose_split].tokens.shape[1]
            if max(views) >= recorded_views:
                absent.append(dict(pose_split=pose_split, camera_split=camera_split, camera_slots=views,
                                   archived_slots=list(range(recorded_views))))
                continue
            name = old_key if pose_split == camera_split else f"{old_key}_cams_{camera_split}"
            cohort = select_rows(archive[pose_split], dict(definition, cameras=views))
            assert [row["row"] for row in cohort.items] == [row["row"] for row in base.items]
            assert cohort.assets == base.assets and cohort.support == base.support
            assert all(torch.equal(getattr(cohort, field), getattr(base, field)) for field in
                       ("q", "t", "joints", "surfaces", "groups"))
            assert cohort.tokens.shape == base.tokens.shape and cohort.tokens.shape[1] == 3
            if pose_split == camera_split:
                assert torch.equal(cohort.tokens, base.tokens)
            else:
                assert not torch.equal(cohort.tokens, base.tokens)
                shared = set(slots[pose_split]) & set(views)
                for shared_slot in shared:
                    assert torch.equal(cohort.tokens[:, views.index(shared_slot)],
                                       base.tokens[:, slots[pose_split].index(shared_slot)])
                data[name] = cohort
            centers, stats = cameras_in_chair_frame(cohort)
            cams[(pose_split, camera_split)] = centers[both]
            specs.append(dict(name=name, pose_split=pose_split, camera_split=camera_split, camera_slots=views,
                              indices=both, pose_ids=audited[old_key]["both_ids"],
                              memberships=[{k: cohort.items[i]["row"][k] for k in
                                            ("id", "paired_family", "action", "pair_type", "furniture")}
                                           for i in both], camera_span=stats))
    comparisons = {}
    for camera_split, views in slots.items():
        if any((pose_split, camera_split) not in cams for pose_split in POSE_SPLITS):
            continue
        same_slot = (cams[("train", camera_split)][:, None] - cams[("val", camera_split)][None, :]).norm(dim=-1)
        comparisons[camera_split] = {str(view): dict(min_m=float(same_slot[..., i].min()),
                                                       median_m=float(same_slot[..., i].median()),
                                                       max_m=float(same_slot[..., i].max()))
                                     for i, view in enumerate(views)}
    return data, specs, comparisons, absent


def archived_case(row):
    from bar_metrics import joint_ok, physical

    return dict(id=row["id"], planted=row["planted"], strict=joint_ok(row), physical=physical(row),
                good_action=row["metrics"]["good"], seat_supported=row["seat_supported"],
                floor_hit_mm=row["floor_hit"], crossbar_collision=row["crossbar_collision"],
                projection_px=row["projection_px"], lowest_foot_mm=dict(zip(("left", "right"), row["metrics"]["feet_mm"])))


def outcome(cases):
    return dict(n=len(cases), support=sum(row["planted"] for row in cases),
                strict=sum(row["strict"] for row in cases), physical=sum(row["physical"] for row in cases),
                seat=sum(row["seat_supported"] for row in cases), action=sum(row["good_action"] for row in cases),
                deep_floor=sum(row["floor_hit_mm"] > 5. for row in cases),
                crossbar_collision=sum(row["crossbar_collision"] for row in cases),
                mean_projection_px=mean(row["projection_px"] for row in cases))


@torch.no_grad()
def evaluate_seed(runtime, weights, norm, data, seed, specs, sealed, protocol):
    model = start(runtime, weights, norm, data, seed, sealed)
    model.head.eval()
    source_dir = OLD / "coupled" / f"seed_{seed}"
    results = {}
    for mode in ("start", "ordinary", "contact"):
        if mode == "start":
            checkpoint = source_dir / "final.pt"
            scores_file = source_dir / "final.json"
            checksum = sealed["final_sha256"]
        else:
            folder = RESULTS / mode / f"seed_{seed}"
            receipt = prior.read(folder / "run.json")
            assert (receipt["mode"], receipt["seed"], receipt["protocol_sha256"]) == (mode, seed, protocol)
            assert receipt["source_sha256"] == sealed["final_sha256"]
            assert receipt["history"][-1]["step"] == STEPS
            checkpoint = folder / "final.pt"
            scores_file = folder / f"step_{STEPS:03}.json"
            checksum = receipt["weight_sha256"]
        assert prior.digest(checkpoint) == checksum
        model.head.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        saved = prior.read(scores_file)
        cells = {}
        for spec in specs:
            name, indices = spec["name"], spec["indices"]
            values = model.emit(name)
            assert values.shape == (len(data[name].items), 69) and values.isfinite().all()
            diagonal = spec["pose_split"] == spec["camera_split"]
            if diagonal:
                rows = saved[name]["cases"]
                assert [r["id"] for r in rows] == [x["row"]["id"] for x in data[name].items]
                assert torch.equal(values, values.new_tensor([r["raw_69"] for r in rows]))
                cases = [archived_case(rows[i]) for i in indices]
            else:
                cases = score(runtime, norm, data[name], indices, values[indices])
            assert [row["id"] for row in cases] == spec["pose_ids"]
            cells[f'{spec["pose_split"]}_poses_{spec["camera_split"]}_slots'] = dict(
                summary=outcome(cases), cases=cases, archived_prediction_verified=diagonal)
        results[mode] = dict(cells=cells, weight_sha256=checksum, recorded_meshes_sha256=prior.digest(scores_file))
        print(seed, mode, {name: (v["summary"]["support"], v["summary"]["strict"])
                           for name, v in cells.items()}, flush=True)
    return results


@torch.no_grad()
def main():
    protocol = prior.read(PROTOCOL)
    assert protocol["hashes"] == hashes()
    protocol_sha = prior.digest(PROTOCOL)
    cohort = prior.read(HERE / "cohort_audit.json")
    source_protocol, receipts = source()
    assert cohort["provenance"]["protocol_sha256"] == prior.digest(OLD / "protocol.json")
    assert source_protocol["rows"] == protocol["rows"]
    runtime, weights, norm, data, _ = setup()
    data, specs, comparison, absent = make_crossed(runtime, data, prior.read(LOCK), cohort["cohorts"])
    outputs = {mode: {} for mode in ("start", "ordinary", "contact")}
    for seed in prior.SEEDS:
        for mode, outcome_ in evaluate_seed(runtime, weights, norm, data, seed, specs,
                                            receipts[seed], protocol_sha).items():
            outputs[mode][str(seed)] = outcome_
    prior.persist(RESULTS / "camera_cross.json", dict(
        method="Frozen weights, independently swapping only cached camera-slot triplets within a pose cohort. "
               "The same slot numbers across capture cohorts need not be the same physical cameras. "
               "Only training poses have both triplets available. The between-cohort difference still "
               "includes pose, furniture and capture-specific calibration.",
        protocol_sha256=protocol_sha, source_sha256=prior.digest(Path(__file__)),
        camera_cache_sha256=prior.digest(CACHE), camera_lock_sha256=prior.digest(LOCK),
        cohort_audit_sha256=prior.digest(HERE / "cohort_audit.json"), specifications=specs, absent_cells=absent,
        same_slot_across_cohort_camera_center_distance=comparison, modes=outputs))


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    main()
