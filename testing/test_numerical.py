"""Numerical kernels: selective scan, SSIM, gradient / motion losses and the composite objectives."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from gpu_accelerator.ops import per_sample_mse, psnr_tensor, ssim_tensor
from model.loss_func import Difference_loss, FlowReconstructionLoss, FramePredictionLoss, Gradient_Loss
from model.selective_scan import HAS_MAMBA_KERNEL, selective_scan_chunked, selective_scan_fn, selective_scan_ref


def mamba_reference_scan(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False):
    """Step-by-step transcription of ``mamba_ssm``'s ``selective_scan_ref`` (real A)."""
    dtype_in = u.dtype
    u, delta = u.float(), delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    B, C = B.float(), C.float()
    x = A.new_zeros((batch, dim, dstate))
    delta_a = torch.exp(torch.einsum("bdl,dn->bdln", delta, A))
    if B.dim() == 2:
        delta_b_u = torch.einsum("bdl,dn,bdl->bdln", delta, B, u)
    elif B.dim() == 3:
        delta_b_u = torch.einsum("bdl,bnl,bdl->bdln", delta, B, u)
    else:
        B = repeat(B, "B G N L -> B (G H) N L", H=dim // B.shape[1])
        delta_b_u = torch.einsum("bdl,bdnl,bdl->bdln", delta, B, u)
    if C.dim() == 4:
        C = repeat(C, "B G N L -> B (G H) N L", H=dim // C.shape[1])
    ys = []
    for i in range(u.shape[2]):
        x = delta_a[:, :, i] * x + delta_b_u[:, :, i]
        if C.dim() == 2:
            ys.append(torch.einsum("bdn,dn->bd", x, C))
        elif C.dim() == 3:
            ys.append(torch.einsum("bdn,bn->bd", x, C[:, :, i]))
        else:
            ys.append(torch.einsum("bdn,bdn->bd", x, C[:, :, :, i]))
    y = torch.stack(ys, dim=2)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")
    if z is not None:
        out = out * F.silu(z)
    return out.to(dtype=dtype_in), x


def reference_ssim_numpy(image1, image2):
    """SSIM of the released code (``model/loss_func.py::calculate_ssim``), border 0, C <= 3."""

    def ssim(img1, img2):
        c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
        img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
        kernel = cv2.getGaussianKernel(11, 1.5)
        window = np.outer(kernel, kernel.transpose())
        mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
        mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
        mu1_sq, mu2_sq, mu1_mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2
        sigma1_sq = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mu1_sq
        sigma2_sq = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mu2_sq
        sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2
        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
        return ssim_map.mean()

    per_sample = []
    for i in range(image1.shape[0]):
        a, b = np.transpose(image1[i], (1, 2, 0)), np.transpose(image2[i], (1, 2, 0))
        per_sample.append(np.mean([ssim(a[:, :, j], b[:, :, j]) for j in range(a.shape[2])]))
    return float(np.mean(per_sample))


class TestSelectiveScan(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        b, self.K, d, n, L = 2, 4, 6, 16, 33
        self.u = torch.randn(b, self.K * d, L)
        self.delta = torch.randn(b, self.K * d, L)
        self.A = -torch.rand(self.K * d, n) * 4
        self.B4 = torch.randn(b, self.K, n, L)
        self.C4 = torch.randn(b, self.K, n, L)
        self.D = torch.randn(self.K * d)
        self.bias = torch.randn(self.K * d)

    def test_matches_mamba_reference_grouped(self):
        """The configuration SS2D uses: grouped B/C, D skip, delta bias and softplus."""
        ours, last = selective_scan_ref(self.u, self.delta, self.A, self.B4, self.C4, self.D, delta_bias=self.bias,
                                        delta_softplus=True, return_last_state=True)
        ref, ref_last = mamba_reference_scan(self.u, self.delta, self.A, self.B4, self.C4, self.D,
                                             delta_bias=self.bias, delta_softplus=True)
        torch.testing.assert_close(ours, ref, rtol=0, atol=0)
        torch.testing.assert_close(last, ref_last, rtol=0, atol=0)

    def test_matches_mamba_reference_other_layouts(self):
        b, dim, n, L = 2, 8, 4, 9
        u, delta, A = torch.randn(b, dim, L), torch.rand(b, dim, L), -torch.rand(dim, n)
        z = torch.randn(b, dim, L)
        for B, C in ((torch.randn(dim, n), torch.randn(dim, n)), (torch.randn(b, n, L), torch.randn(b, n, L))):
            ours = selective_scan_ref(u, delta, A, B, C, z=z)
            ref, _ = mamba_reference_scan(u, delta, A, B, C, z=z)
            torch.testing.assert_close(ours, ref, rtol=1e-6, atol=1e-6)

    def test_chunked_scan_matches_reference_values_and_gradients(self):
        def run(fn, **kw):
            leaves = [t.clone().requires_grad_(True) for t in (self.u, self.delta, self.A, self.B4, self.C4)]
            out, last = fn(*leaves, self.D, delta_bias=self.bias, delta_softplus=True, return_last_state=True, **kw)
            (out.square().sum() + last.sum()).backward()
            return out.detach(), last.detach(), [t.grad for t in leaves]

        ref_out, ref_last, ref_grads = run(selective_scan_ref)
        for chunk in (1, 7, 32, 33, 256):  # boundaries inside, at and beyond the sequence length
            out, last, grads = run(selective_scan_chunked, chunk_size=chunk)
            torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(last, ref_last, rtol=1e-5, atol=1e-5)
            for g, rg in zip(grads, ref_grads, strict=True):  # float32: exponents summed in a different order
                torch.testing.assert_close(g, rg, rtol=1e-3, atol=1e-3)
        with torch.no_grad():  # inference path (no checkpointing), delta made positive as in SS2D
            torch.testing.assert_close(
                selective_scan_chunked(self.u, self.delta, self.A, self.B4, self.C4, delta_softplus=True, chunk_size=5),
                selective_scan_ref(self.u, self.delta, self.A, self.B4, self.C4, delta_softplus=True),
                rtol=1e-5, atol=1e-5)

    def test_gradients_flow(self):
        u = self.u.clone().requires_grad_(True)
        out = selective_scan_ref(u, self.delta, self.A, self.B4, self.C4, self.D, delta_bias=self.bias,
                                 delta_softplus=True)
        out.sum().backward()
        self.assertTrue(torch.isfinite(u.grad).all() and u.grad.abs().sum() > 0)

    @unittest.skipUnless(HAS_MAMBA_KERNEL and torch.cuda.is_available(), "mamba_ssm CUDA kernel not installed")
    def test_fused_kernel_matches_reference(self):
        args = [t.cuda() for t in (self.u, self.delta, self.A, self.B4, self.C4, self.D)]
        fused = selective_scan_fn(*args, delta_bias=self.bias.cuda(), delta_softplus=True)
        ref = selective_scan_ref(*args, delta_bias=self.bias.cuda(), delta_softplus=True)
        torch.testing.assert_close(fused, ref, rtol=1e-3, atol=1e-3)


class TestLossesAndOps(unittest.TestCase):
    def test_ssim_matches_released_numpy_implementation(self):
        rng = np.random.default_rng(1)
        for scale in (255.0, 0.05):  # image-like values and flow-like values
            a = (rng.random((2, 2, 40, 48)) * scale).astype(np.float32)
            b = (a + rng.normal(0, 0.1 * scale, a.shape)).astype(np.float32)
            ours = ssim_tensor(torch.from_numpy(a).double(), torch.from_numpy(b).double()).item()
            self.assertAlmostEqual(ours, reference_ssim_numpy(a, b), places=10)

    def test_ssim_identity_and_gradient(self):
        x = torch.rand(1, 2, 32, 32, requires_grad=True)
        self.assertAlmostEqual(ssim_tensor(x, x).item(), 1.0, places=6)
        y = torch.rand(1, 2, 32, 32) * 255
        (1 - ssim_tensor(x * 255, y)).backward()
        self.assertTrue(x.grad.abs().sum() > 0)
        with self.assertRaises(ValueError):
            ssim_tensor(torch.zeros(1, 1, 16, 16), torch.zeros(1, 2, 16, 16))

    def test_gradient_loss(self):
        loss = Gradient_Loss(3)
        x = torch.rand(2, 3, 8, 8)
        self.assertEqual(torch.count_nonzero(loss(x, x)).item(), 0)
        ramp = torch.arange(8.0).view(1, 1, 1, 8).expand(1, 3, 8, 8)
        out = loss(ramp, torch.zeros_like(ramp))  # interior: |d/dx| = 1 per channel, summed over 3 channels
        self.assertEqual(out.shape, (1, 1, 8, 8))
        self.assertTrue(torch.allclose(out[..., 1:, 1:], torch.full_like(out[..., 1:, 1:], 3.0)))
        self.assertEqual(loss.to(torch.float64).filter_x.dtype, torch.float64)

    def test_motion_difference_loss(self):
        a = torch.rand(2, 2, 8, 8)
        self.assertAlmostEqual(Difference_loss(a, a).item(), 1e-3, places=7)
        b = torch.zeros_like(a)
        expected = torch.sqrt(torch.norm(a, p=2, dim=(1, 2, 3)) ** 2 + 1e-6).mean()
        self.assertAlmostEqual(Difference_loss(a, b).item(), expected.item(), places=5)

    def test_composite_objectives(self):
        torch.manual_seed(0)
        pred, target, vq = torch.rand(2, 3, 16, 16), torch.rand(2, 3, 16, 16), torch.tensor(0.3)
        total, parts = FramePredictionLoss(3)(pred, target, vq)
        self.assertAlmostEqual(total.item(), (parts["pred"] + parts["vq"] + parts["grad"]).item(), places=6)
        self.assertAlmostEqual(parts["pred"].item(), F.mse_loss(pred, target).item(), places=6)

        restored, flow, prev = (torch.rand(2, 2, 32, 32) * 0.1 for _ in range(3))
        total, parts = FlowReconstructionLoss(0.01)(restored, flow, prev, vq)
        expected = parts["recon"] + parts["vq"] + parts["ssim"] + 0.01 * parts["motion"]
        self.assertAlmostEqual(total.item(), expected.item(), places=6)

    def test_psnr_and_mse(self):
        a, b = torch.zeros(2, 3, 4, 4), torch.full((2, 3, 4, 4), 0.1)
        torch.testing.assert_close(per_sample_mse(a, b), torch.full((2,), 0.01))
        torch.testing.assert_close(psnr_tensor(torch.tensor([0.01, 1.0])), torch.tensor([20.0, 0.0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
