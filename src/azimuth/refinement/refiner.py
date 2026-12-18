"""Runtime expanded Refiner: measurement, LBFGS optimization and candidate selection."""

import torch

from azimuth.refinement.geometry import MARGIN_M, optimize_loss
from azimuth.refinement.mesh import MeshTraining
from azimuth.refinement.observations import image_evidence, image_scores


class Refiner:
    def __init__(self, body, chair, locator, mesh, model, normal, mode, verification):
        self.body = body
        self.chair = chair
        self.locator = locator
        self.mesh = mesh
        self.model = model
        self.normal = normal
        self.mode = mode
        self.verification = verification

    @torch.no_grad()
    def measure(self, pose, translation):
        vertices, joints = self.body(pose, translation)
        check = self.verification.assess_mesh(vertices.numpy(), self.body.faces, self.chair, self.body.template)
        return check, joints, vertices

    def optimize(self, q, t, initial_t, joints, obs, before):
        pitch_ids = (1, 2, 4, 5, 7, 8, 10, 11)
        correction = torch.zeros(11, requires_grad=True)
        source_heights = self.verification.foot_heights(before).clamp_min(.3) / 1000.
        low, high = self.mesh.chair_boxes.unbind(1)
        solver = torch.optim.LBFGS([correction], max_iter=26, line_search_fn='strong_wolfe')

        def candidate():
            pose = q.clone()
            pose[list(pitch_ids), 0] += .10 * correction[:8].tanh()
            return pose, initial_t + .006 * correction[8:].tanh()

        def closure():
            solver.zero_grad()
            p, shift = candidate()
            vertices, fitted = self.mesh.surface(p, shift)
            loss = optimize_loss(self.mesh, vertices, fitted, joints, source_heights, low, high, obs, image_scores)
            loss.backward()
            return loss

        solver.step(closure)
        return tuple(x.detach() for x in candidate())

    def refine(self, q, t, tokens):
        before, joints, _ = self.measure(q, t)
        obs = image_evidence(tokens, joints)
        image_before = image_scores(obs, joints)[1].item()
        selected = (q, t, before, joints, 'unchanged' if self.verification.clear(before) else 'unresolved', 0., image_before)
        if not self.verification.clear(before):
            upward = max(before['ground_penetration_mm'],
                         before['sampled_penetration_mm_by_component'].get('seat', 0.)) / 1000. + MARGIN_M
            vertical = self.body.model_to_chair[2] * min(upward, .012)
            moved = t + vertical
            local = self.optimize(q, t, moved, joints, obs, before)
            candidates = [('vertical_clearance', q, moved), ('image_geometry_fit', *local)]
            best_score = float('inf')
            for name, pose, translation in candidates:
                current, fitted, _ = self.measure(pose, translation)
                drift = (fitted[:22] - joints[:22]).norm(dim=-1).mean().item() * 1000
                image_loss, pixel_error = image_scores(obs, fitted)
                pixel_error = pixel_error.item()
                if self.verification.clear(current) and self.verification.within_motion_budget(before, current, drift, pixel_error - image_before):
                    score = (drift / 4.) ** 2 + .8 * image_loss.item()
                    if score < best_score:
                        best_score = score
                        selected = (pose, translation, current, fitted, name, drift, pixel_error)
        pose, translation, after, fitted, method, drift, image_after = selected
        checks = self.verification.build_checks(after, before, method, drift, image_before, image_after, obs)
        return pose, translation, checks
