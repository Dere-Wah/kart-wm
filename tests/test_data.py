import json

import numpy as np
import pytest
import torch

from game_wms.data import ClipDataset


def make_split(root, lengths, channels=4, size=2):
    """Fake encoded split where every latent value equals its flat frame index and
    actions[t] is t written in binary, so alignment is easy to check."""
    d = root / "train"
    d.mkdir(parents=True)
    n = sum(lengths)
    t = np.arange(n)
    np.save(d / "latents.npy", np.broadcast_to(t[:, None, None, None], (n, channels, size, size)).astype(np.float16))
    np.save(d / "actions.npy", ((t[:, None] >> np.arange(8)) & 1).astype(np.uint8))
    np.save(d / "mode.npy", (t % 5).astype(np.uint8))
    np.save(d / "episode_start.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    (root / "stats.json").write_text(json.dumps({"mean": [0.0] * channels, "std": [1.0] * channels}))
    return np.concatenate([[0], np.cumsum(lengths)])


def frame_ids(item):
    return item["latents"][:, 0, 0, 0].round().long()


def bits_to_int(actions):
    return (actions.long() * (1 << torch.arange(8))).sum(-1)


@pytest.fixture
def data(tmp_path):
    starts = make_split(tmp_path, [20, 5, 30])
    return ClipDataset(tmp_path, "train", clip_len=8), starts


def test_clips_stay_inside_one_episode(data):
    ds, starts = data
    for i in range(len(ds)):
        ids = frame_ids(ds[i])
        ep = np.searchsorted(starts, ids[0].item(), side="right") - 1
        assert ids[0] > starts[ep], "clip starts on an episode's first frame"
        assert ids[-1] < starts[ep + 1], "clip crosses into the next episode"
        assert torch.equal(ids, torch.arange(ids[0], ids[0] + 8)), "frames not consecutive"


def test_actions_are_the_keys_that_produced_each_frame(data):
    ds, _ = data
    for i in range(len(ds)):
        item = ds[i]
        assert torch.equal(bits_to_int(item["actions"]), frame_ids(item) - 1)


def test_counts_and_short_episodes(data):
    ds, _ = data
    # Valid starts per episode: from start+1 up to end-clip_len. The 5-frame episode has none.
    assert len(ds) == (20 - 8) + 0 + (30 - 8)


def test_normalization(tmp_path):
    make_split(tmp_path, [12])
    (tmp_path / "stats.json").write_text(json.dumps({"mean": [1.0, 2.0, 3.0, 4.0], "std": [2.0] * 4}))
    ds = ClipDataset(tmp_path, "train", clip_len=4)
    item = ds[0]
    raw = torch.arange(item["index"], item["index"] + 4, dtype=torch.float32)  # stored values = frame index
    assert torch.allclose(item["latents"][:, 0, 0, 0], (raw - 1) / 2)
    assert torch.allclose(item["latents"][:, 3, 0, 0], (raw - 4) / 2)
    assert torch.allclose(ds.stats.denormalize(item["latents"])[:, :, 0, 0], raw[:, None].expand(4, 4))


def test_mode_weights(data):
    ds, _ = data
    w = ds.mode_weights({0: 3.0})
    first_mode = np.array([ds[i]["mode"][0].item() for i in range(len(ds))])
    assert torch.all(w[first_mode == 0] == 3.0) and torch.all(w[first_mode != 0] == 1.0)
