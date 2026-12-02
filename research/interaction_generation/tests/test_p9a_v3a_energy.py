"""Analytic CPU controls for the two independent v3A energy factors."""

import unittest
from unittest.mock import patch

import torch

from interaction_generation import p9a_v3a_energy as v3


DTYPE = torch.float64


def geometry(axis=2):
    axes = torch.eye(3, dtype=DTYPE)
    origin = torch.zeros((1, 3), dtype=DTYPE)
    normal = axes[axis][None]
    tangents = axes[[i for i in range(3) if i != axis]][None]
    halfplanes = torch.tensor([[[1., 0., .1], [-1., 0., .1],
                                [0., 1., .1], [0., -1., .1]]], dtype=DTYPE)
    return origin, normal, tangents, halfplanes


def barrier(v, sdf, chain, axis=2):
    roles = torch.as_tensor([chain], dtype=torch.bool)
    return v3.cad_contributions(
        v, sdf, v.new_full((len(v),), .0017), *geometry(axis), roles, roles,
        torch.zeros(1, dtype=torch.bool), edge_blend_m=.002, contact_floor_m=.0005,
    )


def contact(v, declared, support=True, floor=False):
    shape = list(geometry())
    if floor:
        shape[-1] = torch.zeros_like(shape[-1])
    return v3.coverage_contact_terms(
        v, *shape, declared, torch.tensor([support]), max_gap_m=.010, side_tol_m=1e-7,
    )


class V3aEnergyTests(unittest.TestCase):
    def test_role_column_pulls_from_midline_and_back_to_outside_for_two_axes(self):
        for axis in (1, 2):
            with self.subTest(axis=axis):
                n = geometry(axis)[1][0]
                v = (n * torch.tensor([-.0245, -.060], dtype=DTYPE)[:, None]).requires_grad_()
                current = (v @ n + .0245).abs() - .0245
                result = barrier(v, current, [True, True], axis)
                self.assertTrue(torch.equal(result["sdf_m2"], torch.zeros_like(current)))
                force = -torch.autograd.grad(result["total_m2"].sum(), v)[0]
                torch.testing.assert_close(force, torch.tensor([[.050], [.121]], dtype=DTYPE) * n)

    def test_undeclared_skin_inside_projection_retains_nearest_sdf_exit(self):
        v = torch.tensor([[0., 0., -.040], [0., 0., -.350]], dtype=DTYPE, requires_grad=True)
        sdf = (v[:, 2] + .0245).abs() - .0245
        result = barrier(v, sdf, [False, False])
        self.assertTrue(torch.equal(result["barrier_m2"], torch.zeros_like(sdf)))
        self.assertGreater(result["sdf_m2"][0].item(), 0)
        self.assertEqual(result["sdf_m2"][1].item(), 0)
        force = -torch.autograd.grad(result["total_m2"].sum(), v)[0]
        self.assertLess(force[0, 2].item(), 0)
        torch.testing.assert_close(force[1], torch.zeros_like(force[1]))

    def test_declared_chain_outside_footprint_retains_sdf_sidewall_repulsion(self):
        v = torch.tensor([[.106, 0., -.04], [.104, 0., -.01]], dtype=DTYPE, requires_grad=True)
        sdf = v[:, 0] - .105
        result = barrier(v, sdf, [True, True])
        self.assertTrue(torch.equal(result["barrier_m2"], torch.zeros_like(sdf)))
        force = -torch.autograd.grad(result["total_m2"][1], v)[0]
        torch.testing.assert_close(force[1], torch.tensor([.0054, 0., 0.], dtype=DTYPE))
        self.assertEqual(result["blend"].sum().item(), 0)

    def test_terminal_expansion_is_symmetric_and_bound_to_the_declared_face(self):
        labels = torch.tensor([20, 25, 21, 40, 7, 10, 16, 0])
        weights = torch.nn.functional.one_hot(labels, num_classes=55).float()
        roles = torch.zeros((4, len(labels)), dtype=torch.bool)
        roles[0, 1], roles[1, 3], roles[2, 5], roles[3, 6] = True, True, True, True
        result = v3.terminal_chain_mask(weights, roles, torch.tensor([False, False, True, False]))
        want = torch.zeros_like(result)
        want[0, :2], want[1, 2:4], want[3, 6] = True, True, True
        torch.testing.assert_close(result, want)

    def test_d1_cardinality_counts_touch_floor_and_fraction(self):
        count = torch.tensor([1, 2, 4, 20, 21, 144, 0])
        support = torch.tensor([True, True, True, False, True, True, True])
        want = torch.tensor([1, 2, 3, 1, 4, 22, 0])
        torch.testing.assert_close(v3.d1_required_count(count, support), want)

    def test_valid_coverage_is_force_free_and_detachment_restores_pull(self):
        z = torch.tensor([.004, .006, .008, .022, .038], dtype=DTYPE)
        for floor in (False, True):
            with self.subTest(floor=floor):
                mask = torch.ones((1, len(z)), dtype=torch.bool)
                v = torch.stack((torch.zeros_like(z), torch.zeros_like(z), z), dim=-1)
                dz = torch.zeros((), dtype=DTYPE, requires_grad=True)
                normal = v.new_tensor([0., 0., 1.])
                valid = contact(v + dz*normal, mask, floor=floor)
                self.assertEqual(valid["close_count"].item(), 3)
                self.assertEqual(valid["pull_m2"].item(), 0.)
                self.assertEqual(torch.autograd.grad(valid["pull_m2"].sum(), dz)[0].item(), 0.)
                detached = contact(v + (.020 + dz)*normal, mask, floor=floor)
                derivative = torch.autograd.grad(detached["pull_m2"].sum(), dz)[0]
                torch.testing.assert_close(derivative, dz.new_tensor(.036))
                step = 1e-5
                fd = (contact(v + (.020 + step)*normal, mask, floor=floor)["pull_m2"]
                      - contact(v + (.020 - step)*normal, mask, floor=floor)["pull_m2"]) / (2*step)
                torch.testing.assert_close(fd.squeeze(), derivative)

    def test_finite_geometry_uses_euclidean_distance_at_edges_and_corners(self):
        v = torch.tensor([[.109, 0., .003], [.108, .108, .001],
                          [.000, .000, -.001]], dtype=DTYPE, requires_grad=True)
        result = contact(v, torch.ones((1, 3), dtype=torch.bool), support=False)
        self.assertEqual(result["close_count"].item(), 1)
        self.assertEqual(result["pull_m2"].item(), 0.)
        expected = v.new_tensor([[.009**2+.003**2, 2*.008**2+.001**2, .001**2]]).sqrt()
        torch.testing.assert_close(result["distance_m"], expected)

    def test_zero_cell_returns_the_frozen_builder_result_directly(self):
        token = object()
        args = (object(), object(), object(), object(), "test")
        with patch.object(v3, "_build_v2_energy", return_value=token) as frozen:
            self.assertIs(v3.build_energy(*args, (0, 0)), token)
            frozen.assert_called_once_with(*args)

    def test_factorial_cells_only_replace_their_loss_slots(self):
        frozen_losses = torch.arange(len(v3.LOSS), dtype=DTYPE) + 10
        frozen_reads = torch.arange(len(v3.METRICS), dtype=DTYPE)
        frozen_sites = torch.arange(len(v3.SITE_METRICS), dtype=DTYPE)[None]
        proxy_reads = object()

        class Baseline:
            geo = {"distance_scale_m": .01, "collision_peak_multiplier": 1}
            ground = torch.tensor([False])
            declared = torch.tensor([True])
            group_count = torch.tensor([3])

            def __call__(self, *args):
                return frozen_losses, frozen_reads, frozen_sites, proxy_reads

        vertices = torch.zeros((3, 3), dtype=DTYPE)
        for cell in ((0, 0), (1, 0), (0, 1), (1, 1)):
            with self.subTest(cell=cell), patch.object(v3, "_build_v2_energy", return_value=Baseline()):
                class Energy(v3._FactorialEnergy):
                    def __init__(self, baseline, body, flags):
                        self.baseline, self.cell = baseline, flags

                    def cad_terms(self, verts):
                        return dict(total_m2=verts.new_full((3,), .0002),
                                    effective_penetration_m=verts.new_tensor(.001),
                                    plane_penetration_m=verts.new_tensor(.0005))

                    def contact_terms(self, verts):
                        return dict(total_m2=verts.new_tensor([.0003]),
                                    pull_m2=verts.new_tensor([.0002]), close_count=torch.tensor([1]))

                with patch.object(v3, "_FactorialEnergy", Energy):
                    actual = v3.build_energy(object(), object(), object(), object(), "test", cell)
                losses, metrics, sites, proxy = actual(None, vertices, None, None)
                expected = frozen_losses.clone()
                if cell[0]:
                    expected[v3.LOSS.index("cad")] = 4.
                if cell[1]:
                    expected[v3.LOSS.index("contact")] = 3.
                    expected[v3.LOSS.index("sole")] = 0.
                torch.testing.assert_close(losses, expected)
                self.assertEqual(metrics.shape, frozen_reads.shape)
                self.assertEqual(sites.shape, frozen_sites.shape)
                self.assertIs(proxy, proxy_reads)


if __name__ == "__main__":
    unittest.main()
