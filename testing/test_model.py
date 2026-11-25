"""VADMamba networks: paper parameter counts, shapes, gradient paths, weight layout and checkpoints."""

import io
import os
import pickle
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root

import torch

from model.checkpoint import _LegacyUnpickler, build_flow_net, load_model_weights, save_checkpoint
from model.flow import consecutive_flows
from model.vadmamba import VADMamba, build_pred_model, build_recon_model, count_parameters
from testing.helpers import tiny_cfg


class TestArchitecture(unittest.TestCase):
    def test_parameter_counts_match_paper_table_iii(self):
        """Table III: {1,1,1,1} -> FP 14.84M / FR 14.77M; {2,2,2,2} -> FP 28.21M / FR 28.14M (t = 16)."""
        expected = {(1, 1, 1, 1): (14.84, 14.77), (2, 2, 2, 2): (28.21, 28.14)}
        for depths, (fp, fr) in expected.items():
            cfg = tiny_cfg(t_length=16, depths=list(depths))
            self.assertAlmostEqual(count_parameters(build_pred_model(cfg)) / 1e6, fp, places=2)
            self.assertAlmostEqual(count_parameters(build_recon_model(cfg)) / 1e6, fr, places=2)

    def test_forward_shapes(self):
        torch.manual_seed(0)
        cfg = tiny_cfg()
        pred, recon = build_pred_model(cfg).eval(), build_recon_model(cfg).eval()
        with torch.no_grad():
            out, z = pred(torch.randn(2, 3 * cfg.t_length, 64, 64))
            self.assertEqual(tuple(out.shape), (2, 3, 64, 64))
            self.assertEqual(z.dim(), 0)
            flow_out, z2 = recon(torch.randn(2, 2, 64, 64))
            self.assertEqual(tuple(flow_out.shape), (2, 2, 64, 64))
        self.assertTrue(torch.isfinite(out).all() and torch.isfinite(z) and torch.isfinite(z2))

    def test_gradient_paths(self):
        """Decoder loss reaches the codebook and (via skips) the encoder; no straight-through estimator."""
        torch.manual_seed(0)
        model = VADMamba(3, 3)
        out, z_loss = model(torch.randn(1, 9, 64, 64))
        out.mean().backward()
        vssm = model.model.vqmau
        self.assertGreater(vssm.vq_layer.embedding.weight.grad.abs().sum().item(), 0)
        self.assertGreater(vssm.patch_embed.proj.weight.grad.abs().sum().item(), 0)
        last_encoder = vssm.layers[-1].blocks[0].self_attention.out_proj.weight
        self.assertTrue(last_encoder.grad is None or last_encoder.grad.abs().sum().item() == 0)
        model.zero_grad()
        _, z_loss = model(torch.randn(1, 9, 64, 64))
        z_loss.backward()  # the commitment term trains the last encoder stage
        self.assertGreater(last_encoder.grad.abs().sum().item(), 0)

    def test_weight_names_match_released_checkpoints(self):
        keys = list(VADMamba(16, 3).state_dict())
        self.assertEqual(len(keys), 268)
        for key in ("model.vqmau.patch_embed.proj.weight",
                    "model.vqmau.layers.0.blocks.0.self_attention.x_proj_weight",
                    "model.vqmau.layers.0.blocks.0.self_attention.A_logs",
                    "model.vqmau.layers.0.blocks.0.res_conv1.conv_offset.0.convs.1.weight",
                    "model.vqmau.vq_layer.embedding.weight",
                    "model.vqmau.layers_up.3.upsample.expand.weight",
                    "model.vqmau.final_conv.weight"):
            self.assertIn(key, keys)

    def test_invalid_depths(self):
        with self.assertRaises(ValueError):
            VADMamba(3, 3, depths=[1, 1, 1, 1, 1], depths_decoder=[1, 1, 1, 1, 1])
        with self.assertRaises(ValueError):
            VADMamba(3, 3, depths=[1, 1, 1, 1], depths_decoder=[1, 1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_matches_cpu(self):
        """With TF32 disabled (the default config, ``tf32: false``) GPU and CPU agree to float32 precision."""
        flags = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
        torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.manual_seed(0)
            model = VADMamba(3, 3).eval()
            x = torch.randn(1, 9, 64, 64)
            with torch.no_grad():
                cpu_out, cpu_z = model(x)
                gpu_out, gpu_z = model.cuda()(x.cuda())
            torch.testing.assert_close(gpu_out.cpu(), cpu_out, rtol=1e-4, atol=2e-5)
            torch.testing.assert_close(gpu_z.cpu(), cpu_z, rtol=1e-4, atol=1e-6)
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags


class TestCheckpoints(unittest.TestCase):
    def test_round_trip_is_strict(self):
        torch.manual_seed(0)
        model, other = VADMamba(3, 3), VADMamba(3, 3)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.pth")
            save_checkpoint({"model_state_dict": model.state_dict(), "epoch": 1, "config": {"a": [1, None]}}, path)
            self.assertFalse(os.path.exists(path + ".tmp"))
            load_model_weights(other, path, torch.device("cpu"))
            for (k, a), b in zip(model.state_dict().items(), other.state_dict().values(), strict=True):
                self.assertTrue(torch.equal(a, b), k)
            save_checkpoint({"model_state_dict": VADMamba(3, 3, num_embeddings=10).state_dict()}, path)
            with self.assertRaises(RuntimeError):  # wrong architecture never loads silently
                load_model_weights(other, path, torch.device("cpu"))

    def test_pickled_models_need_explicit_trust(self):
        model = VADMamba(1, 2, num_embeddings=10)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "whole_model.pth")
            torch.save(model, path)  # the released checkpoints are whole pickled models
            with self.assertRaises(pickle.UnpicklingError):
                load_model_weights(VADMamba(1, 2, num_embeddings=10), path, torch.device("cpu"))
            loaded = load_model_weights(VADMamba(1, 2, num_embeddings=10), path, torch.device("cpu"),
                                        allow_pickle=True)
            self.assertTrue(torch.equal(loaded.state_dict()["model.vqmau.final_conv.weight"],
                                        model.state_dict()["model.vqmau.final_conv.weight"]))

    def test_legacy_module_mapping(self):
        unpickler = _LegacyUnpickler(io.BytesIO(b""))
        import model.blocks
        import model.quantizer
        import model.selective_scan
        import model.ss2d
        import model.vadmamba
        import model.vq_mau
        cases = {
            ("model.vadm2", "vadm2"): model.vadmamba.VADMamba,
            ("model.VQMaUnet.VQMaU", "VQMaUet"): model.vq_mau.VQMaU,
            ("model.VQMaUnet.vmamba", "VSSM"): model.vq_mau.VSSM,
            ("model.VQMaUnet.vmamba", "SS2D"): model.ss2d.SS2D,
            ("model.VQMaUnet.vmamba", "RC"): model.blocks.RC,
            ("model.VQMaUnet.vmamba", "VectorQuantizer"): model.quantizer.VectorQuantizer,
            ("mamba_ssm.ops.selective_scan_interface", "selective_scan_fn"): model.selective_scan.selective_scan_fn,
        }
        for (module, name), target in cases.items():
            self.assertIs(unpickler.find_class(module, name), target, f"{module}.{name}")


class TestFlow(unittest.TestCase):
    def test_flownet_is_frozen_and_shapes_match(self):
        torch.manual_seed(0)
        net = build_flow_net(None, torch.device("cpu"))
        self.assertFalse(net.training)
        self.assertFalse(any(p.requires_grad for p in net.parameters()))
        t = 3
        imgs = torch.rand(1, 3 * (t + 1), 64, 64) * 2 - 1
        prev_flow, true_flow = consecutive_flows(net, imgs, t)
        self.assertEqual(tuple(prev_flow.shape), (1, 2, 64, 64))
        self.assertEqual(tuple(true_flow.shape), (1, 2, 64, 64))

    def test_flow_pairs_the_last_three_frames(self):
        t = 4
        imgs = torch.rand(2, 3 * (t + 1), 8, 8)
        seen = []

        def flow_net(pair):
            seen.append(pair.clone())
            return pair[:, :2, 1] * 0 + len(seen)

        prev_flow, true_flow = consecutive_flows(flow_net, imgs, t)
        torch.testing.assert_close(prev_flow, torch.full_like(prev_flow, 1 / 255))
        torch.testing.assert_close(true_flow, torch.full_like(true_flow, 2 / 255))
        torch.testing.assert_close(seen[0][:, :, 0], imgs[:, 3 * (t - 2):3 * (t - 1)] * 255)  # frame t-2
        torch.testing.assert_close(seen[1][:, :, 0], imgs[:, 3 * (t - 1):3 * t] * 255)  # frame t-1
        torch.testing.assert_close(seen[1][:, :, 1], imgs[:, 3 * t:3 * (t + 1)] * 255)  # predicted frame t


if __name__ == "__main__":
    unittest.main(verbosity=2)
