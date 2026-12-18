"""Original collision/seat/ground checking math (independent verification)."""

import torch


def clear(check):
    return (check['ground_penetration_mm'] <= .1
            and check['maximum_sampled_penetration_mm'] <= .1
            and not any(check['intersecting_triangles_by_component'].values())
            and not check['components_enclosed_by_human_mesh'])


def foot_heights(check):
    return torch.tensor([min(check['feet_gap_mm'][side].values()) for side in ('left', 'right')])


def seat_gap(check):
    return min((g for g in check['seat_gap_mm'].values() if g is not None), default=None)


def within_motion_budget(before, after, joint_drift_mm, image_drift_px):
    first, second = foot_heights(before), foot_heights(after)
    raised = first > 8
    support_gap = seat_gap(after)
    old_gap = seat_gap(before)
    max_gap = max(5., (old_gap or 0.) + 3.)
    return (joint_drift_mm <= 5. and image_drift_px <= 1.5
            and bool(torch.equal(raised, second > 8))
            and bool(((second - first).abs() <= 4.).all())
            and support_gap is not None and support_gap <= max_gap)


def build_checks(after, initial, method, joint_drift_mm, image_error_px_before, image_error_px_after, observations):
    return dict(method=method, collision_free=clear(after), initial=initial, final=after,
                seat_supported=seat_gap(after) is not None and -.1 <= seat_gap(after) <= 5.,
                joint_drift_mm=joint_drift_mm, image_error_px_before=image_error_px_before,
                image_error_px_after=image_error_px_after,
                image_observations=sum(int((item.weights > 0).sum()) for item in observations))
