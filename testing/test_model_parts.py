import torch

from model.flow import consecutive_flows
from model.loss_func import Difference_loss, Gradient_Loss, calculate_ssim


def test_gradient_loss_zero_for_identical_inputs_and_moves_with_module():
    loss = Gradient_Loss(3)
    x = torch.rand(2, 3, 8, 8)
    assert torch.count_nonzero(loss(x, x)) == 0
    assert loss.to("cpu").filter_x.device.type == "cpu"


def test_difference_loss_at_epsilon_floor_when_equal():
    a = torch.rand(2, 2, 8, 8)
    assert Difference_loss(a, a).item() < 2e-3


def test_ssim_identical_is_one():
    x = torch.rand(1, 2, 256, 256).numpy()
    assert abs(calculate_ssim(x, x).item() - 1.0) < 1e-6


def test_consecutive_flows_shapes_and_frame_pairing():
    t = 4
    imgs = torch.rand(2, 3 * (t + 1), 8, 8)
    seen = []

    def flow_net(pair):
        seen.append(pair.clone())
        return pair[:, :2, 1] * 0 + len(seen)  # tag each call by its order

    diff, true = consecutive_flows(flow_net, imgs, t)
    assert diff.shape == true.shape == (2, 2, 8, 8)
    assert torch.allclose(diff, torch.full_like(diff, 1 / 255.0))
    assert torch.allclose(true, torch.full_like(true, 2 / 255.0))
    # second call pairs frame t-1 (fore) with frame t (back)
    assert torch.allclose(seen[1][:, :, 0], imgs[:, 3 * (t - 1): 3 * t] * 255.0)
    assert torch.allclose(seen[1][:, :, 1], imgs[:, 3 * t: 3 * (t + 1)] * 255.0)
