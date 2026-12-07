"""The playable world model: everything except the screen and keyboard.

Used by play.py (a desktop window) and web.py (a browser page). Nothing here runs the
real game. Every frame is drawn by the model from the last second of its own frames plus
the keys being held. A session starts from one second of real frames from a held-out
episode, picked where the recorded driver was racing normally (on the track,
accelerating), the situation the model has seen most.
"""
from pathlib import Path

import numpy as np
import torch

from game_wms.data import ClipDataset, LatentStats
from game_wms.tuxkart.driver import RACE
from game_wms.encode import from_vae_output, load_vae
from game_wms.model import build_model
from game_wms.sample import generate

N_CONTEXT = 15  # real frames to start from: a full second, as in training
LINE_METERS = 30  # --start line: the newest real frame is at most this far past the start line


def newest_checkpoint(run_dir="runs/base-100k"):
    """The most recently written checkpoint: train.py keeps overwriting ckpt.pt and may also
    keep numbered ones (ckpt_<step>.pt), so compare write times, not names (as text,
    ckpt_5000 sorts after ckpt_10000)."""
    found = [p for p in Path(run_dir).glob("ckpt*.pt") if p.name == "ckpt.pt" or p.stem[5:].isdigit()]
    return max(found, key=lambda p: p.stat().st_mtime) if found else Path(run_dir) / "ckpt.pt"


def race_starts(ds, offset, n_context):
    """Frame indices where a start looks like typical training data: the driver was in
    race mode, near the middle of the track and holding up for the whole context plus
    one second before it, all inside one episode."""
    mode = np.asarray(ds.mode)
    up = np.asarray(ds.actions[:, 0])
    good = (mode == RACE) & (np.abs(offset) < 0.8) & (up == 1)
    span = n_context + 15
    # run[i] = True if frames i .. i+span-1 are all good
    run = np.convolve(good.astype(np.int32), np.ones(span, dtype=np.int32), mode="valid") == span
    starts = []
    for a, b in ds.bounds:
        idx = np.arange(a + 16, b - n_context)
        idx = idx[run[idx - 15]]  # the second before the context must be good too
        starts.extend(idx.tolist())
    return np.array(starts)


class Game:
    """One driving session. Call step(keys) once per frame to get the next image."""

    RUN_DIR = "runs/base-100k"  # where to look for the newest checkpoint

    def __init__(self, ckpt=None, data="data/lighthouse_latents", steps=10, guidance=1.0, start="anywhere", window=None):
        """start: "anywhere" on the lap, or "line" = just after crossing the start/finish line.
        window: frames the model sees at once, new frame included (default: its training clip length)."""
        ckpt = Path(ckpt) if ckpt else newest_checkpoint(self.RUN_DIR)
        ck = torch.load(ckpt, map_location="cuda", weights_only=True)
        self.model = build_model(ck["args"]["preset"], max_frames=int(ck["args"]["clip_len"]),
                                 latent_size=int(ck["args"].get("latent_size", 16)),
                                 n_actions=int(ck["args"].get("n_actions", 8)),
                                 n_karts=int(ck["args"].get("n_karts", 0))).cuda().eval()
        self.model.load_state_dict(ck["ema"])
        self.ckpt_step = ck["step"]
        self.kart_index = None  # (1,) kart index for kart-conditioned models (MKDS sets it)
        self.window = window or self.model.max_frames
        stats = ck["args"].get("stats")  # the normalization it was trained with, if not --data's own
        del ck
        self.vae = load_vae()
        self.val = ClipDataset(data, "val", clip_len=16, stats=LatentStats(stats) if stats else None)
        self.stats = self.val.stats
        self.n_keys = int(self.val.actions.shape[-1])
        self.starts = self.find_starts(data, start)
        self.rng = np.random.default_rng()
        self.steps, self.guidance = steps, guidance
        self.restart()

    def find_starts(self, data, start):
        starts = race_starts(self.val, np.load(Path(data) / "val" / "track_offset.npy"), N_CONTEXT)
        if start == "line":
            lap_distance = np.load(Path(data) / "val" / "lap_distance.npy")
            starts = starts[lap_distance[starts + N_CONTEXT - 1] < LINE_METERS]
        return starts

    def decode(self, latent):
        """(1, 16, S, S) normalized latent -> (8S, 8S, 3) uint8 frame (128 or 256 px)."""
        z = self.stats.denormalize(latent.float()).to(torch.bfloat16)
        return from_vae_output(self.vae.decode(z).sample)[0]

    @torch.no_grad()
    def restart(self):
        """Start again from one second of real, normal racing from a held-out episode.
        Returns the last real frame as an image."""
        if not len(self.starts):
            raise ValueError("no held-out second of normal racing to start from in the val split")
        s = self.start_frame = int(self.rng.choice(self.starts))
        lat = self.stats.normalize(torch.from_numpy(self.val.latents[s:s + N_CONTEXT].astype(np.float32)))
        act = torch.from_numpy(self.val.actions[s - 1:s + N_CONTEXT - 1].astype(np.float32))
        self.frames, self.keys = list(lat.cuda().unbind(0)), list(act.cuda().unbind(0))
        return self.decode(self.frames[-1][None])

    @torch.no_grad()
    def step(self, held):
        """held: the 8 keys (up down left right drift nitro fire rescue) as 0/1.
        Generates and returns the next frame as a (128, 128, 3) uint8 image."""
        self.keys.append(torch.tensor(held, dtype=torch.float32, device="cuda"))
        context = torch.stack(self.frames[-(self.window - 1):])[None]  # (1, <=15, C, H, W)
        acts = torch.stack(self.keys[-(context.shape[1] + 1):])[None]           # keys for context + new frame
        with torch.autocast("cuda", dtype=torch.bfloat16):
            new = generate(self.model, context, acts, 1, steps=self.steps, guidance=self.guidance,
                           kart=self.kart_index)[:, -1].float()
            image = self.decode(new)
        self.frames.append(new[0])
        # Only the last `window` frames matter to the model.
        self.frames, self.keys = self.frames[-self.window:], self.keys[-self.window:]
        return image
