import os

import torch

from tools.device import configure_gpus
from tools.paths import list_frames, natural_key
from tools.reproducibility import set_seed


def test_natural_key_orders_numbers():
    assert sorted(["f10", "f2", "f1"], key=natural_key) == ["f1", "f2", "f10"]


def test_list_frames_filters_non_images(tmp_path):
    for n in ("2.jpg", "10.jpg", "notes.txt"):
        (tmp_path / n).write_bytes(b"")
    assert [os.path.basename(p) for p in list_frames(str(tmp_path))] == ["2.jpg", "10.jpg"]


def test_set_seed_is_reproducible():
    set_seed(7)
    a = torch.rand(3)
    set_seed(7)
    b = torch.rand(3)
    assert torch.equal(a, b)


def test_configure_gpus(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    configure_gpus(["1", "2"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1,2"
    configure_gpus(None)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
