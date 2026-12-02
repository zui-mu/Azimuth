"""CPU float64 controls for the declared-chain additive CAD barrier."""

import unittest
from unittest.mock import patch

import torch

from interaction_generation import p9a_v3a_energy as v3
from interaction_generation import p9a_v3a_r2_energy as r2
from interaction_generation.p9a_v2_energy import LOSS, METRICS, SITE_METRICS


def tensor(value):
    return torch.tensor(value, dtype=torch.float64)


def planes(count=1):
    basis = torch.eye(3, dtype=torch.float64)
    return (
        tensor([[0., 0., .025]]).expand(count, -1), basis[2:][None].expand(count, -1, -1).squeeze(1),
        basis[:2][None].expand(count, -1, -1),
        tensor([[[1., 0., .15], [-1., 0., .15], [0., 1., .15], [0., -1., .15]]]).expand(count, -1, -1),
    )


def box_sdf(vertices, center, half):
    q = (vertices-tensor(center)).abs() - tensor(half)
    return torch.linalg.vector_norm(q.clamp_min(0), dim=-1) + q.amax(-1).clamp_max(0)


def slab(vertices):
    return box_sdf(vertices, [0., 0., 0.], [.15, .15, .025])


def with_boss(vertices):
    boss = box_sdf(vertices, [0., 0., .035], [.015, .015, .015])
    return torch.minimum(slab(vertices), boss)


def evaluate(vertices, field, *, count=1, chain=True, ground=False, margin=.0008):
    linked = torch.full((count, len(vertices)), chain, dtype=torch.bool)
    return r2.cad_contributions(
        vertices, field(vertices), vertices.new_full((len(vertices),), margin), *planes(count),
        linked, linked, torch.full((count,), ground, dtype=torch.bool), contact_floor_m=.0005,
    )


class V3aR2EnergyTests(unittest.TestCase):
    def test_original_bottom_edge_reversals_both_get_positive_normal_force(self):
        linked = torch.ones((1, 1), dtype=torch.bool)
        normal_step = tensor([[0., 0., 1e-7]])
        for z, old_expected, new_expected in (
            (-.02498, -.00145083125, .20148),
            (-.02502, -.00137083125, .20172),
        ):
            with self.subTest(z=z):
                point = tensor([[.14995, 0., z]]).requires_grad_()
                old = v3.cad_contributions(
                    point, slab(point), tensor([.0008]), *planes(), linked, linked,
                    torch.tensor([False]), edge_blend_m=.002, contact_floor_m=.0005,
                )
                self.assertAlmostEqual(old["blend"].item(), .00184375, places=12)
                self.assertAlmostEqual(-torch.autograd.grad(old["total_m2"].sum(), point)[0][0, 2].item(),
                                       old_expected, places=12)
                new = evaluate(point, slab)
                force = -torch.autograd.grad(new["total_m2"].sum(), point)[0][0, 2]
                fd = (evaluate(point+normal_step, slab)["total_m2"] -
                      evaluate(point-normal_step, slab)["total_m2"]) / (2e-7)
                self.assertAlmostEqual(force.item(), new_expected, places=12)
                torch.testing.assert_close(-force, fd.squeeze(), atol=1e-9, rtol=1e-7)

    def test_protrusion_retains_sdf_energy_depth_and_horizontal_exit(self):
        vertices = tensor([[0., 0., .035], [.001, 0., .035], [-.001, 0., .035]]).requires_grad_()
        result = evaluate(vertices, with_boss)
        torch.testing.assert_close(result["sdf_m2"], tensor([.0158, .0148, .0148]).square())
        self.assertAlmostEqual(result["effective_penetration_m"].item(), .015, places=12)
        self.assertEqual(result["barrier_m2"].count_nonzero().item(), 0)
        force = -torch.autograd.grad(result["total_m2"][1:].sum(), vertices)[0]
        torch.testing.assert_close(force[1:, 0], tensor([.0296, -.0296]))
        torch.testing.assert_close(force[1:, 1:], tensor([[0., 0.], [0., 0.]]))

    def test_outside_distance_and_cubic_taper_include_corners(self):
        vertices = tensor([[.1513, 0., 0.], [.1533, 0., 0.], [.1553, 0., 0.],
                           [.151, .151, 0.], [.18, 0., 0.]])
        result = evaluate(vertices, slab)
        torch.testing.assert_close(result["r_out_m"][0], tensor([.0013, .0033, .0053, 2**.5*.001, .03]))
        torch.testing.assert_close(result["blend"][0, :3], tensor([1., .5, 0.]), atol=1e-14, rtol=0)
        self.assertLess(result["blend"][0, 3].item(), 1.)
        self.assertEqual(result["barrier_m2"][-1].item(), 0.)
        body = evaluate(vertices, slab, margin=.0017)
        self.assertEqual(body["blend"][0, 3].item(), 1.)

    def test_distinct_overlap_uses_max_and_duplicate_rows_never_charge_twice(self):
        vertices = tensor([[0., 0., -.020], [0., 0., .035]])
        one = evaluate(vertices, with_boss)
        doubled = evaluate(vertices, with_boss, count=2)
        for term in ("sdf_m2", "barrier_m2", "total_m2", "effective_penetration_m"):
            torch.testing.assert_close(one[term], doubled[term])
        self.assertEqual(doubled["declaration_count"], 1)
        bounds = list(planes(2))
        bounds[0] = bounds[0].clone()
        bounds[0][1, 2] += .010
        mask = torch.ones((2, len(vertices)), dtype=torch.bool)
        overlap = r2.cad_contributions(
            vertices, with_boss(vertices), tensor([.0008, .0008]), *bounds,
            mask, mask, torch.zeros(2, dtype=torch.bool), contact_floor_m=.0005,
        )
        self.assertEqual(overlap["declaration_count"], 2)
        torch.testing.assert_close(overlap["barrier_m2"][0], tensor(2 * .0558**2))
        torch.testing.assert_close(overlap["sdf_m2"], one["sdf_m2"])

    def test_ground_and_undeclared_skin_retain_complete_sdf(self):
        vertices = tensor([[0., 0., -.35], [0., 0., -.02]])
        for kwargs in ({"ground": True}, {"chain": False}):
            with self.subTest(kwargs=kwargs):
                result = evaluate(vertices, slab, **kwargs)
                self.assertEqual(result["barrier_m2"].count_nonzero().item(), 0)
                torch.testing.assert_close(result["total_m2"], (.0008-slab(vertices)).clamp_min(0).square())

    def test_unchanged_cells_are_direct_delegates_including_original_d1(self):
        for cell in ((0, 0), (0, 1)):
            args = (object(), object(), object(), object(), "test", cell)
            with patch.object(r2, "_build_previous_energy", return_value=object()) as previous:
                self.assertIs(r2.build_energy(*args), previous.return_value)
                previous.assert_called_once_with(*args)

    def test_production_energy_preserves_sdf_depth_metric_and_trace_shape(self):
        origin, normal, tangents, halfplanes = planes()
        frozen_metrics = tensor([0.] * len(METRICS))
        site_metrics = torch.zeros((1, len(SITE_METRICS)), dtype=torch.float64)
        reference_loss = torch.arange(len(LOSS), dtype=torch.float64)
        weights = torch.nn.functional.one_hot(torch.tensor([20, 20]), num_classes=55).double()
        mask = torch.ones((1, 2), dtype=torch.bool)

        class Body:
            pass

        body = Body()
        body.weights = weights

        class Base:
            proxy = object()
            role_barrier = mask
            ground = torch.tensor([False])
            fields = {"contact_lo_m": .0005, "numeric_frame_tolerance": 5e-5, "edge_transition_m": .002}
            inp = dict(plane_origin=origin, plane_normal=normal, plane_tangents=tangents,
                       plane_uv_limits=halfplanes)
            margin = tensor([.0008, .0008])
            sdf = (torch.full((1, 1, 2, 2, 2), -.015, dtype=torch.float64),
                   tensor([-.2, -.2, -.2]), tensor([.2, .2, .2]))
            geo = {"distance_scale_m": .01, "collision_peak_multiplier": 1}

            def __call__(self, *args):
                return reference_loss, frozen_metrics, site_metrics, self.proxy

        base = Base()
        with patch.object(r2, "_build_v2_energy", return_value=base):
            energy = r2.build_energy(body, base.sdf, base.inp, {}, "test", (1, 0))
        vertices = tensor([[0., 0., -.040], [0., 0., .035]])
        loss, metrics, sites, proxy = energy(None, vertices, None, None)
        self.assertAlmostEqual(metrics[METRICS.index("max_cad_vertex_penetration_m")].item(), .015)
        self.assertAlmostEqual(metrics[METRICS.index("max_plane_vertex_penetration_m")].item(), .065)
        expected = energy.cad_terms(vertices)["total_m2"]
        torch.testing.assert_close(loss[LOSS.index("cad")], (expected.mean()+expected.max())/.01**2)
        torch.testing.assert_close(loss[1:], reference_loss[1:])
        self.assertEqual(metrics.shape, frozen_metrics.shape)
        torch.testing.assert_close(sites, site_metrics)
        self.assertIs(proxy, base.proxy)
        energy.audit_trace = []
        traced = energy(None, vertices, None, None)
        for value, expected_value in zip(traced[:3], (loss, metrics, sites), strict=True):
            torch.testing.assert_close(value, expected_value, atol=0., rtol=0.)
        self.assertEqual(len(energy.audit_trace), 1)
        rows = torch.stack(energy.audit_trace)
        self.assertEqual(rows.device, vertices.device)
        self.assertFalse(rows.requires_grad)
        audit = dict(zip(r2.CAD_AUDIT_COLUMNS, rows[0].cpu().numpy(), strict=True))
        self.assertAlmostEqual(audit["sdf_max_m2"], .0158**2, places=12)
        self.assertAlmostEqual(audit["barrier_max_m2"], 2*.0658**2, places=12)
        self.assertEqual(audit["approx_edge_underside_visit_vertices"], 0)

    def test_audit_counts_unique_active_vertices_in_outside_taper_and_legacy_region(self):
        p = tensor([[.14995, 0., -.02498], [.1533, 0., -.02], [.1505, 0., -.02],
                    [.18, 0., -.02], [.12, 0., -.02498]])
        result = evaluate(p, slab, count=2)
        audit = dict(zip(r2.CAD_AUDIT_COLUMNS, r2.cad_audit_row(result, edge_band_m=.002), strict=True))
        self.assertEqual(audit["active_distal_vertices"], 4)
        self.assertEqual(audit["outside_active_distal_vertices"], 2)
        self.assertEqual(audit["taper_active_distal_vertices"], 1)
        self.assertEqual(audit["approx_edge_underside_visit_vertices"], 1)
        self.assertAlmostEqual(audit["sdf_mean_m2"], result["sdf_m2"].mean().item(), places=12)
        self.assertAlmostEqual(audit["barrier_mean_m2"], result["barrier_m2"].mean().item(), places=12)


if __name__ == "__main__":
    unittest.main()
