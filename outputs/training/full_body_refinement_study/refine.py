"""Refine a three-view SMPL-X estimate in the coordinate frame of the known chair."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
sys.path.insert(0, str(HERE.with_name('full_body_geometry_study')))
import geometry_study as geometry
from azimuth.collision import assess_mesh

base = geometry.base
ARM = (16, 17, 18, 19, 20, 21)
LEG = (4, 5, 7, 8, 10, 11)
MARGIN_M = .00035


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


@dataclass
class Observations:
    camera: torch.Tensor
    ids: tuple
    pixels: torch.Tensor
    weights: torch.Tensor

    def error(self, joints):
        projection, _ = base.shared.project_joints(joints[None, list(self.ids)], self.camera[None])
        return (projection[0] - self.pixels) * self.pixels.new_tensor([192., 144.])


def image_evidence(tokens, joints):
    items = []
    # The lower locator predicts six joints followed by four sole stations.
    for start, count, ids in ((0, 6, ARM), (1186, 10, LEG)):
        points = (tokens[:, start+1152:start+1152+2*count].reshape(3, count, 2) + 1.) / 2.
        confidence = tokens[:, start+1152+2*count:start+1152+3*count]
        camera = tokens[:, start+1152+3*count:start+1152+3*count+16]
        expected, depth = base.shared.project_joints(joints[None, list(ids)], camera[None])
        points = points[:, :6]
        displacement = (expected[0] - points).norm(dim=-1)
        valid = ((confidence[:, :6] >= .4) & (depth[0] > .05) & (displacement <= .09)
                 & ((points >= 0) & (points <= 1)).all(-1))
        items.append(Observations(camera, ids, points, confidence[:, :6] * valid))
    return items


def image_scores(observations, joints):
    weight = sum(o.weights.sum() for o in observations).clamp_min(1.)
    errors = [(o.error(joints).norm(dim=-1), o.weights) for o in observations]
    robust = sum(((torch.sqrt(1 + (e / 4.).square()) - 1.) * w).sum() for e,w in errors) / weight
    mean_px = sum((e * w).sum() for e,w in errors) / weight
    return robust, mean_px


class Refiner:
    def __init__(self):
        self.body, self.chair, self.locator = base.runtime()
        self.mesh = geometry.MeshTraining(self.body, self.chair)
        self.mode = base.read(geometry.S/'results/decision.json')['selected']
        self.model, self.normal = geometry.load_model(self.mode)

    @torch.no_grad()
    def tokens(self, folder, records):
        pictures = base.shared.frames(folder, records)
        spatial = []
        hook = self.locator.location.register_forward_pre_hook(lambda _, x: spatial.append(x[0][:,:24]))
        try:
            maps, confidence = self.locator(base.shared.lift.normalize(pictures))
        finally:
            hook.remove()
        visual = F.adaptive_avg_pool2d(spatial.pop(), (6, 8)).flatten(1)
        camera = torch.stack([base.shared.lift.camera_vector(r) for r in records])
        upper = torch.cat((visual,base.shared.decode_pixels(maps).flatten(1)*2-1,confidence.sigmoid(),camera),1)
        _, lower, _, crop_camera = base.shared.lift.observations(folder, records)
        return torch.cat((upper, base.encode_lower(lower, crop_camera)), 1)

    @torch.no_grad()
    def measure(self, pose, translation):
        vertices, joints = self.body(pose, translation)
        check = assess_mesh(vertices.numpy(), self.body.faces, self.chair, self.body.template)
        return check, joints, vertices

    def optimize(self, q, t, initial_t, joints, obs, before):
        # Restrict edits to small leg-pitch and root translations. The source
        # carries the upper-body pose, twist, and fully occluded joints.
        pitch_ids = (1, 2, 4, 5, 7, 8, 10, 11)
        correction = torch.zeros(11, requires_grad=True)
        source_heights = foot_heights(before).clamp_min(.3) / 1000.
        low, high = self.mesh.chair_boxes.unbind(1)
        solver = torch.optim.LBFGS([correction], max_iter=26, line_search_fn='strong_wolfe')

        def candidate():
            pose = q.clone()
            pose[list(pitch_ids),0] += .10 * correction[:8].tanh()
            return pose, initial_t + .006 * correction[8:].tanh()

        def closure():
            solver.zero_grad()
            p, shift = candidate()
            vertices, fitted = self.mesh.surface(p,shift)
            points = vertices[:,None,:]
            depth = torch.minimum(points-low, high-points).amin(-1).amax(0)
            penetration = (depth + MARGIN_M).relu().square().sum()
            floor = (self.mesh.floor_z + MARGIN_M - vertices[:,2].amin()).relu().square()
            prior = ((fitted[:22] - joints[:22]) / .004).square().sum(-1).mean()
            sole = ((geometry.sole_heights(self.mesh,vertices[None])[0]-source_heights)/.003).square().mean()
            image, _ = image_scores(obs, fitted)
            loss = prior + .4 * sole + .8 * image + 40e6 * (floor + penetration)
            loss.backward()
            return loss

        solver.step(closure)
        return tuple(x.detach() for x in candidate())

    def refine(self, q, t, tokens):
        before, joints, _ = self.measure(q,t)
        obs = image_evidence(tokens, joints)
        image_before = image_scores(obs, joints)[1].item()
        selected = (q, t, before, joints, 'unchanged' if clear(before) else 'unresolved', 0., image_before)
        if not clear(before):
            upward = max(before['ground_penetration_mm'],
                         before['sampled_penetration_mm_by_component'].get('seat',0.)) / 1000. + MARGIN_M
            vertical = self.body.model_to_chair[2] * min(upward, .012)
            # Exact geometry is checked after each candidate; the optimizer's
            # sampled penalties are only used to propose a pose.
            moved = t + vertical
            local = self.optimize(q,t,moved,joints,obs,before)
            candidates = [('vertical_clearance',q,moved),('image_geometry_fit',*local)]
            best_score = float('inf')
            for name, pose, translation in candidates:
                current, fitted, _ = self.measure(pose,translation)
                drift = (fitted[:22] - joints[:22]).norm(dim=-1).mean().item()*1000
                image_loss, pixel_error = image_scores(obs,fitted)
                pixel_error = pixel_error.item()
                if clear(current) and within_motion_budget(before,current,drift,pixel_error-image_before):
                    score = (drift/4.)**2 + .8 * image_loss.item()
                    if score < best_score:
                        best_score = score
                        selected = (pose, translation, current, fitted, name, drift, pixel_error)
        pose, translation, after, fitted, method, drift, image_after = selected
        return pose, translation, dict(method=method,collision_free=clear(after), initial=before,final=after,
            seat_supported=seat_gap(after) is not None and -.1 <= seat_gap(after) <= 5.,
            joint_drift_mm=drift, image_error_px_before=image_before, image_error_px_after=image_after,
            image_observations=sum(int((item.weights > 0).sum()) for item in obs))

    def predict(self, folder, output):
        records = sorted(base.read(folder/'cameras.json'), key=lambda r:r['id'])
        if len(records) != 3 or len({r['id'] for r in records}) != 3:
            raise ValueError('Expected exactly three different calibrated views')
        tokens = self.tokens(folder, records)
        with torch.no_grad():
            q, t, _ = base.decode(self.model,tokens[None],self.normal)
        pose, translation, checks = self.refine(q[0],t[0],tokens)
        base.shared.lift.export(output,self.body,pose,translation)
        base.write(output/'checks.json',checks)
        return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    args = parser.parse_args()
    target = args.destination.resolve()
    if target.exists() or not target.is_relative_to(PROJECT):
        parser.error('Choose a new output directory inside Azimuth')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    checks = Refiner().predict(args.case,target)
    print({k:checks[k] for k in ('method','collision_free','seat_supported','joint_drift_mm')}, flush=True)
    return 0 if checks['collision_free'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
