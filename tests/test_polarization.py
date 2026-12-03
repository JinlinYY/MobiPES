import unittest

import torch

from mobipes.polarization import Polarization, envelope, fit_coefficients, mobius


class PolarizationTests(unittest.TestCase):
    def setUp(self):
        water = torch.tensor([[0., 0., 0.], [.95, 0., 0.], [-.25, .92, 0.]], dtype=torch.float64)
        offsets = torch.tensor([[0., 0., 0.], [2.8, 0., 0.], [1., 2.7, 0.]], dtype=water.dtype)
        self.x = (water + offsets[:, None]).unsqueeze(0)
        self.model = Polarization().double()

    def test_mobius_pair_cancellation(self):
        value = mobius(lambda s: sum(i + j for i in s for j in s if i < j), 3)
        self.assertEqual(value, 0)

    def test_symmetry_and_force(self):
        x = self.x.clone().requires_grad_()
        energy = mobius(lambda s: self.model(x[:, s]), 3)
        other = x[:, [2, 0, 1]][..., [1, 2, 0]] + 5
        torch.testing.assert_close(energy, mobius(lambda s: self.model(other[:, s]), 3))
        force = -torch.autograd.grad(energy.sum(), x)[0]
        torch.testing.assert_close(force.sum((1, 2)), torch.zeros_like(force[:, 0, 0]))

    def test_dissociation(self):
        x = self.x.clone()
        x[:, 2] += 10000
        x.requires_grad_()
        gate = envelope(x)
        torch.testing.assert_close(gate, torch.zeros_like(gate))
        torch.testing.assert_close(torch.autograd.grad(gate.sum(), x)[0], torch.zeros_like(x))
        increment = mobius(lambda s: self.model(x[:, s]), 3)
        self.assertLess(increment.abs().max(), 1e-10)

    def test_ridge_gradient(self):
        design = torch.tensor([[1., 2.], [2., 4.]])
        target = torch.tensor([3., 6.])
        coef = fit_coefficients(design, target, .1)
        torch.testing.assert_close(design.T @ (design @ coef-target) + .1*coef,
                                   torch.zeros_like(coef), atol=1e-5, rtol=0)

    def test_force_design_and_joint_fit(self):
        from mobipes.polarization import energy_force_design, fit_energy_force
        positions = torch.tensor([[1., 2.], [2., 3.]], requires_grad=True)
        energy, force = energy_force_design(lambda x: x.square(), positions)
        expected = torch.tensor([2., -3.])
        actual = fit_energy_force(energy, energy @ expected, force, force @ expected,
                                  ridge=1e-6, force_weight=1.)
        torch.testing.assert_close(actual, expected)

    def test_polarization_state_equivariance(self):
        rotation = self.x.new_tensor([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
        order = [2, 0, 1]
        transformed = self.x[:, order][:, :, [0, 2, 1]] @ rotation + 2
        original_state = self.model.state(self.x)
        for original, observed in zip(original_state, self.model.state(transformed)):
            torch.testing.assert_close(observed, original[:, order] @ rotation)
        field, induced = original_state
        torch.testing.assert_close(self.model(self.x), -.5*(field*induced).sum((1,2)))
