"""Clip loader over the encoded latents written by game_wms.encode.

Each item is a window of K consecutive frames from inside one episode:
    latents  (K, C, H, W) float32, normalized per channel with stats.json
    actions  (K, 8) float32, actions[k] = keys held between frame k-1 and frame k,
             i.e. the keys that produced frame k (what the model conditions on)
    mode     (K,) int64 driving mode of each frame, for analysis and reweighting
    index    int, flat index of the clip's first frame within the split
    kart     int, which kart drives (only if the split has kart.npy: game_wms.mkds.karts)

Clips never start on an episode's first frame, so the keys that produced frame 0
of the clip are always recorded.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class LatentStats:
    """Per-channel normalization for VAE latents. `path` is a dataset folder or a stats .json
    (e.g. stats pooled over several datasets, so they all share one normalization)."""

    def __init__(self, path):
        path = Path(path)
        stats = json.loads((path if path.suffix == ".json" else path / "stats.json").read_text())
        self.mean = torch.tensor(stats["mean"], dtype=torch.float32)[:, None, None]
        self.std = torch.tensor(stats["std"], dtype=torch.float32)[:, None, None]

    def normalize(self, z):
        return (z - self.mean.to(z.device)) / self.std.to(z.device)

    def denormalize(self, z):
        return z * self.std.to(z.device) + self.mean.to(z.device)


class ClipDataset(Dataset):
    def __init__(self, root, split, clip_len=16, stride=1, episodes=None, stats=None):
        """`episodes`: optional list of episode numbers (within the split) to restrict to.
        `stats`: normalize with these LatentStats instead of the dataset's own."""
        d = Path(root) / split
        self.clip_len = clip_len
        self.latents = np.load(d / "latents.npy", mmap_mode="r")
        self.actions = np.load(d / "actions.npy", mmap_mode="r")
        self.mode = np.load(d / "mode.npy", mmap_mode="r")
        self.episode_start = np.load(d / "episode_start.npy")
        self.kart = np.load(d / "kart.npy") if (d / "kart.npy").exists() else None
        self.stats = stats or LatentStats(root)
        bounds = list(zip(self.episode_start[:-1], self.episode_start[1:]))
        if episodes is not None:
            bounds = [bounds[e] for e in episodes]
        self.bounds = bounds
        starts = [np.arange(a + 1, b - clip_len + 1, stride) for a, b in bounds]
        self.index = np.concatenate(starts).astype(np.int64)
        if len(self.index) == 0:
            raise ValueError(f"no episode in {d} is longer than clip_len={clip_len}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        s = int(self.index[i])
        K = self.clip_len
        z = torch.from_numpy(self.latents[s:s + K].astype(np.float32))
        item = {
            "latents": self.stats.normalize(z),
            "actions": torch.from_numpy(self.actions[s - 1:s + K - 1].astype(np.float32)),
            "mode": torch.from_numpy(self.mode[s:s + K].astype(np.int64)),
            "index": s,
        }
        if self.kart is not None:
            item["kart"] = int(self.kart[s])
        return item

    @property
    def n_episodes(self):
        return len(self.bounds)

    def get_long_clip(self, episode, length, position=0.5):
        """A clip of any length from one episode, for evaluation rollouts (training clips
        are limited to clip_len). `position` in [0, 1] picks where in the episode it
        starts. Returns (latents, actions) like __getitem__."""
        a, b = self.bounds[episode]
        if length > b - a - 1:
            raise ValueError(f"episode {episode} has only {b - a} frames")
        s = a + 1 + int((b - a - 1 - length) * position)
        z = torch.from_numpy(self.latents[s:s + length].astype(np.float32))
        return self.stats.normalize(z), torch.from_numpy(self.actions[s - 1:s + length - 1].astype(np.float32))

    def episode_kart(self, episode):
        """The kart index of an episode, or None without kart labels."""
        return None if self.kart is None else int(self.kart[self.bounds[episode][0]])

    def mode_weights(self, weights):
        """Per-clip sampling weights for WeightedRandomSampler, from a weight per mode
        applied to each clip's first frame. E.g. {0: 2.0} doubles race clips."""
        w = np.ones(len(self.index))
        first = np.asarray(self.mode)[self.index]
        for m, v in weights.items():
            w[first == m] = v
        return torch.from_numpy(w)
