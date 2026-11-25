import os

import pytest

from preprocess.dataset import VideoClipDataset
from preprocess.resolver import resolve_split_folders
from testing.helpers import make_videos


def test_windows_shape_and_range(tmp_path):
    make_videos(str(tmp_path), {"v1": 8, "v2": 6}, size=16)
    ds = VideoClipDataset(str(tmp_path), 32, 32, time_step=3)
    assert len(ds) == (8 - 3) + (6 - 3)
    assert dict(ds.windows_per_video()) == {"v1": 5, "v2": 3}
    clip = ds[0]
    assert tuple(clip.shape) == (3 * 4, 32, 32)
    assert -1.0 <= clip.min() and clip.max() <= 1.0


def test_natural_frame_order(tmp_path):
    make_videos(str(tmp_path), {"v": 12}, name_fmt="frame_{}.jpg")  # frame_10 must follow frame_9
    frames = VideoClipDataset(str(tmp_path), 16, 16, 2).videos["v"]["frame"]
    assert [os.path.basename(p) for p in frames] == [f"frame_{i}.jpg" for i in range(1, 13)]


def test_video_order_is_natural(tmp_path):
    make_videos(str(tmp_path), {"v10": 4, "v2": 4})
    assert list(VideoClipDataset(str(tmp_path), 16, 16, 1).videos) == ["v2", "v10"]


def test_empty_folder_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoClipDataset(str(tmp_path), 16, 16, 2)


@pytest.mark.parametrize(
    "train,test",
    [("train", "test"), (os.path.join("training", "frames"), os.path.join("testing", "frames")),
     ("training", "testing")],
)
def test_split_resolution(tmp_path, train, test):
    for d in (train, test):
        (tmp_path / d).mkdir(parents=True)
    tr, te = resolve_split_folders(str(tmp_path))
    assert tr == str(tmp_path / train) and te == str(tmp_path / test)
