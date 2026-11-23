"""Score unchanged direct meshes in the calibrated scene and original views."""
import torch

from azimuth.training.geometry_pose_net import project_joints


_PAD_NAMES = ("left_heel", "left_forefoot", "right_heel", "right_forefoot")
_JOINTS = {"shoulder": (16, 17), "wrist": (20, 21), "knee": (4, 5)}


def _projection(predicted, reference, cameras):
    projected, _ = project_joints(predicted, cameras)
    target, depth = project_joints(reference, cameras)
    in_frame = (depth > .05) & ((target >= 0.) & (target <= 1.)).all(dim=-1)
    px = ((projected - target) * target.new_tensor([512., 384.])).norm(dim=-1)
    return {
        name: [drift[:, list(ids)][valid[:, list(ids)]] for drift, valid in zip(px, in_frame, strict=True)]
        for name, ids in _JOINTS.items()
    }


def _stats(values):
    return dict(count=values.numel(), mean=float(values.mean()) if values.numel() else None)


def _pad_details(predicted, reference, floor, supporting):
    drift = 1000. * (predicted - reference)
    heights = 1000. * (predicted[:, 2] - floor)
    reference_heights = 1000. * (reference[:, 2] - floor)
    return [
        dict(pad=name, expected_support=name.split("_")[0] in supporting,
             error_mm=float(delta.norm()), horizontal_error_mm=float(delta[:2].norm()),
             height_mm=float(z), reference_height_mm=float(rz),
             height_error_mm=float(delta[2]))
        for name, delta, z, rz in zip(_PAD_NAMES, drift, heights, reference_heights, strict=True)
    ]


def _responsive(history):
    return history["eligible"] and history["passes"] and history["fixed_pad_drift_mm"] <= 5.


def _mesh_summary(rows):
    from bar_metrics import joint_ok, physical

    support = sum(row["planted"] for row in rows)
    return dict(
        count=len(rows), physical=sum(physical(row) for row in rows),
        joint=sum(joint_ok(row) for row in rows), action=sum(row["metrics"]["good"] for row in rows),
        floor=sum(row["floor_hit"] > .1 for row in rows),
        floor_gt_5=sum(row["floor_hit"] > 5. for row in rows),
        seat=sum(not row["seat_supported"] for row in rows), support=len(rows) - support,
        support_pass=support, bar=sum(row["crossbar_collision"] for row in rows),
    )


def _auditable_pads(rows, select):
    selected = [pad for row in rows for pad in row["pads"] if select(row, pad)]
    return dict(
        distance_mm=_stats(torch.tensor([pad["error_mm"] for pad in selected])),
        horizontal_mm=_stats(torch.tensor([pad["horizontal_error_mm"] for pad in selected])),
        vertical_abs_mm=_stats(torch.tensor([abs(pad["height_error_mm"]) for pad in selected])),
    )


@torch.no_grad()
def normal_checks(runtime, norm, model, dataset, report):
    """Record normal mesh outcomes plus projected error and exact pad positions.

    Camera masks use positive depth and an in-frame reference. They do not
    establish visibility through occluding body parts or furniture.
    """
    rows = report["cases"]
    assert [row["id"] for row in rows] == [item["row"]["id"] for item in dataset.items]
    values = dataset.q.new_tensor([row["raw_69"] for row in rows])
    estimated_pads = model.skin(values)
    reference_pads = model.pads(dataset.q, dataset.t)
    joints = dataset.joints.new_tensor([row["joints"] for row in rows])
    projection = _projection(joints, dataset.joints[:, :22], dataset.tokens[..., 1170:1186])
    cases = []
    for i, row in enumerate(rows):
        floor = dataset.assets[row["asset"]]["floor_z"]
        supporting = dataset.support[row["id"]]
        detail = {key: row[key] for key in (
            "id", "action", "planted", "seat_supported", "seat_gap_mm", "collision_free",
            "floor_hit", "crossbar_collision", "projection_px",
        )}
        detail["pads"] = _pad_details(estimated_pads[i], reference_pads[i], floor, supporting)
        detail["projection"] = {name: _stats(values[i]) for name, values in projection.items()}
        cases.append(detail)
    return dict(**_mesh_summary(rows),
                projection={name: _stats(torch.cat(values)) for name, values in projection.items()},
                support_pad_mm=_auditable_pads(cases, lambda row, pad: pad["expected_support"]),
                cases=cases)


@torch.no_grad()
def swap_checks(runtime, norm, model, data, pairs, response=None):
    """Check both swap directions at the target mesh, keeping original input views."""
    from freedom import assess_single

    name = "role_val"
    data_split = data[name]
    a, b = pairs[name].unbind(1)
    response = model.response(pairs[name]) if response is None else response
    forward_records = response["cases"]
    assert len(a) == len(forward_records)
    rows = []
    for direction, (src, dst) in enumerate(((a, b), (b, a))):
        swaps = model.emit(name, src, dst)
        predicted_pads = model.skin(swaps)
        for pair_index, (i, k) in enumerate(zip(src, dst, strict=True)):
            row = assess_single(runtime, norm, data_split, int(k), swaps[pair_index])
            row["source_id"] = data_split.items[int(i)]["row"]["id"]
            row["direction"] = "base_to_lift" if direction == 0 else "lift_to_base"
            moving_case = data_split.items[int(k if direction == 0 else i)]["row"]
            other_side = "right" if moving_case["action"] == "left" else "left"
            assert moving_case["action"] in ("right", "left")
            row["fixed_side"] = other_side
            row["fixed_foot_height_mm"] = row["metrics"]["feet_mm"][other_side == "right"]
            row["fixed_foot_supported"] = -.1 <= row["fixed_foot_height_mm"] <= 5.
            row["pads"] = _pad_details(predicted_pads[pair_index], model.refs[name][k],
                                       model.floor[name][k], data_split.support[row["id"]])
            if direction == 0:
                cue = forward_records[pair_index]
                assert cue["side"] == moving_case["action"]
                row["response"] = cue
                row["stable_response"] = _responsive(cue)
            rows.append(row)
    responsive = [row for row in rows[:len(a)] if row["stable_response"]]
    assert len(responsive) == response["passes_with_fixed"]
    return dict(**_mesh_summary(rows),
                stable_responsive_count=len(responsive),
                support_pass_when_responsive=sum(row["planted"] for row in responsive),
                support_pad_mm=_auditable_pads(rows, lambda row, pad: pad["expected_support"]),
                fixed_pad_mm=_auditable_pads(rows, lambda row, pad: pad["pad"].startswith(row["fixed_side"] + "_")),
                cases=rows)