"""Small synthetic camera, renderer adjoint and instance-gradient checks."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vggt_geometry import centers, lift as unproject


W, H = 32, 24
# Integer pixel indices in scanline order. Each pair on one side forms a region.
XY = np.array([[9, 10], [23, 10], [11, 13], [21, 13]])
Z = np.array([1.8, 2.1, 2.4, 2.5])


def scene():
    rx = np.array([[1., 0, 0], [0, 12/13, -5/13], [0, 5/13, 12/13]])
    ry = np.array([[.8, 0, .6], [0, 1., 0], [-.6, 0, .8]])
    center = np.array([.45, -.7, 1.2])
    pose = np.eye(4)
    pose[:3, :3] = rotation = ry @ rx
    pose[:3, 3] = -rotation @ center
    k = np.array([[42., 0, 15.25], [0, 39., 11.75], [0, 0, 1.]])
    depth = np.zeros((1, H, W))
    depth[0, XY[:, 1], XY[:, 0]] = Z
    points = unproject(np.zeros((1, H, W, 3), np.uint8), [7], k[None], pose[None], depth,
                       (depth > 0).astype(float), 0., len(XY), 0)
    return points["xyz"], center, pose, k


class CameraConvention(unittest.TestCase):
    def test_rotated_camera_and_half_pixels(self):
        xyz, center, pose, k = scene()
        np.testing.assert_allclose(centers(pose[None])[0], center, atol=1e-10)
        camera = xyz @ pose[:3, :3].T + pose[:3, 3]
        np.testing.assert_allclose(camera[:, 2], Z, atol=1e-6)
        proj = camera @ k.T
        np.testing.assert_allclose(proj[:, :2] / proj[:, 2:], XY + .5, atol=1e-5)


@unittest.skipUnless(torch.cuda.is_available(), "gsplat rendering requires CUDA")
class GaussianGradient(unittest.TestCase):
    def setUp(self):
        xyz, center, pose, k = scene()
        # An additional Gaussian behind the camera should receive no gradient.
        xyz = np.vstack((xyz, center - pose[2, :3]))
        n = len(xyz)
        self.pose, self.k, xyz = (torch.as_tensor(x, dtype=torch.float32, device="cuda")
                                  for x in (pose, k, xyz))
        self.g = (xyz, xyz.new_tensor([1., 0., 0., 0.]).repeat(n, 1),
                  xyz.new_tensor([.083, .077, .070]).repeat(n, 1),
                  xyz.new_full((n,), .8), xyz.new_full((n, 3), .5))

    def render(self, features):
        from fit import render
        return render(self.g, self.pose, self.k, W, H, features=features)[0]

    def test_lift_is_adjoint_and_matches_finite_difference(self):
        from evaluate import lift
        n = len(self.g[0])
        y, x = torch.meshgrid(torch.arange(H, device="cuda"), torch.arange(W, device="cuda"), indexing="ij")
        mask = torch.stack((x < W//2, y >= H//2, (x + y) % 3 == 1), dim=-1).float()
        numerator, denominator = lift(self.g, self.pose, self.k, mask)
        # Independent forward-only construction of the full pixel-by-Gaussian matrix.
        matrix = self.render(torch.eye(n, device="cuda"))
        for j, (px, py) in enumerate(XY):
            self.assertEqual(matrix[..., j].argmax().item(), int(py * W + px))
        self.assertEqual(denominator[-1].item(), 0.)
        self.assertGreater(float(denominator[:-1].min()), 0.)
        matrix = matrix.reshape(-1, n).double()
        expected = matrix.T @ mask.reshape(-1, 3).double()
        torch.testing.assert_close(numerator.double(), expected, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(denominator[:, 0].double(), matrix.sum(0), atol=2e-5, rtol=2e-5)

        direction = torch.linspace(.1, .9, n*3, device="cuda").view(n, 3)
        def pairing(color):
            return (self.render(color).double() * mask).sum()
        adjoint = (direction.double() * numerator).sum()
        self.assertGreater(adjoint.item(), 1.)
        torch.testing.assert_close(pairing(direction), adjoint, atol=2e-5, rtol=2e-5)
        color, eps = self.g[-1], .01
        derivative = (pairing(color + eps * direction) - pairing(color - eps * direction)) / (2 * eps)
        torch.testing.assert_close(derivative, adjoint, atol=1e-4, rtol=1e-4)

    def test_contrast_updates_identity_only(self):
        from instance import objective
        rng = torch.Generator(device="cuda").manual_seed(203)
        codes = torch.nn.Parameter(torch.randn(len(self.g[0]), 16, device="cuda", generator=rng))
        before = [v.clone() for v in self.g]
        image = self.render(F.normalize(codes, dim=1))
        indices = torch.as_tensor(XY[:, 1] * W + XY[:, 0], device="cuda").reshape(2, 2).T
        samples = image.reshape(-1, 16)[indices]
        loss, pull, nce = objective(samples, contrast=True)
        self.assertTrue(torch.isfinite(torch.stack((loss, pull, nce))).all().item())
        loss.backward()
        self.assertIsNotNone(codes.grad)
        self.assertTrue(torch.isfinite(codes.grad).all().item())
        self.assertGreater(codes.grad[:-1].norm().item(), 1e-6)
        self.assertEqual(codes.grad[-1].norm().item(), 0.)
        for current, original in zip(self.g, before):
            self.assertFalse(current.requires_grad)
            self.assertIsNone(current.grad)
            torch.testing.assert_close(current, original, atol=0, rtol=0)
        self.assertIsNone(self.pose.grad)
        self.assertIsNone(self.k.grad)


if __name__ == "__main__":
    unittest.main()
