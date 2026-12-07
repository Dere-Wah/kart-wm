"""Run the pinned kart-wm source on the GPU: one race, one frame at a time.

Each frame is one prefill over the past second of frames and a few denoising
steps of the new frame, replayed as a CUDA graph (upstream ``game_wms.fast``),
then one VAE decode, also a CUDA graph. Graphs need fixed shapes: every race
starts from one second of real frames and keeps exactly that many past frames.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from kart_wm_assets import KartWmWeights
from kart_wm_model import KEYS, START_POSITIONS

# Frames generated at load so the first race does not pay for kernel selection.
_WARMUP_FRAMES = 3


class KartWmBackend:
    """Hold the network, the VAE, the held-out drives and the race in progress."""

    def __init__(self, source: Path, weights: KartWmWeights, steps: int) -> None:
        if str(source) not in sys.path:
            sys.path.insert(0, str(source))
        import torch
        from diffusers import AutoencoderKL
        from game_wms.data import ClipDataset, LatentStats
        from game_wms.encode import from_vae_output
        from game_wms.fast import DecodeGraph, FrameGraph
        from game_wms.model import build_model
        from game_wms.tuxkart.driver import ACTION_KEYS
        from game_wms.tuxkart.game import LINE_METERS, N_CONTEXT, race_starts

        if tuple(ACTION_KEYS) != KEYS:
            raise RuntimeError(f"upstream key layout {ACTION_KEYS} differs from {KEYS}")
        if not torch.cuda.is_available():
            raise RuntimeError("kart-wm needs a CUDA GPU")
        self._torch: Any = torch
        self._from_vae_output = from_vae_output

        ck = torch.load(weights.checkpoint, map_location="cuda", weights_only=True)
        args = ck["args"]
        self._net = (
            build_model(
                args["preset"],
                max_frames=int(args["clip_len"]),
                latent_size=int(args.get("latent_size", 16)),
                n_actions=int(args.get("n_actions", 8)),
                # The released checkpoint stores None: it is not kart-conditioned.
                n_karts=int(args.get("n_karts") or 0),
            )
            .cuda()
            .eval()
        )
        self._net.load_state_dict(ck["ema"])
        self.checkpoint_step = int(ck["step"])
        del ck
        self._window = int(self._net.max_frames)
        self._n_past = N_CONTEXT
        if self._window != self._n_past + 1:
            raise RuntimeError(
                f"checkpoint window {self._window} does not fit {N_CONTEXT} past frames"
            )

        # The checkpoint's normalization ships with the held-out drives.
        self._stats = LatentStats(weights.data)
        self._val = ClipDataset(
            weights.data, "val", clip_len=self._window, stats=self._stats
        )
        if int(self._val.actions.shape[-1]) != len(KEYS):
            raise RuntimeError(
                f"held-out drives carry {self._val.actions.shape[-1]} keys"
            )
        anywhere = race_starts(
            self._val, np.load(weights.data / "val" / "track_offset.npy"), N_CONTEXT
        )
        lap_distance = np.load(weights.data / "val" / "lap_distance.npy")
        line = anywhere[lap_distance[anywhere + N_CONTEXT - 1] < LINE_METERS]
        self._starts = {"anywhere": anywhere, "line": line}
        if not len(anywhere):
            raise RuntimeError("the held-out drives hold no second of normal racing")
        self.starts = {
            position: len(self._starts[position]) for position in START_POSITIONS
        }

        self._vae = (
            AutoencoderKL.from_pretrained(weights.vae, torch_dtype=torch.bfloat16)
            .cuda()
            .eval()
        )
        size = int(self._net.grid * self._net.patch)
        self._frame_graph = FrameGraph(self._net, self._n_past, len(KEYS), steps)
        self._decode_graph = DecodeGraph(
            self._vae, latent_shape=(1, int(self._net.latent_channels), size, size)
        )
        self._generator = torch.Generator(device="cuda")
        self._frames: list[Any] = []
        self._keys: list[Any] = []

        self.start("anywhere", 0, 0)
        gas = np.zeros(len(KEYS), dtype=np.float32)
        gas[KEYS.index("up")] = 1.0
        for _ in range(_WARMUP_FRAMES):
            self.step(gas)
        self.clear()

    def start(self, position: str, index: int, seed: int) -> np.ndarray:
        """Begin a race from held-out drive ``index`` and return its last real frame."""
        torch = self._torch
        s = int(self._starts[position][index])
        n = self._n_past
        latents = torch.from_numpy(self._val.latents[s : s + n].astype(np.float32))
        actions = torch.from_numpy(
            self._val.actions[s - 1 : s + n - 1].astype(np.float32)
        )
        self._frames = list(self._stats.normalize(latents).cuda().unbind(0))
        self._keys = list(actions.cuda().unbind(0))
        self._generator.manual_seed(seed)
        with torch.no_grad():
            return self._decode(self._frames[-1][None])

    def step(self, keys: np.ndarray) -> np.ndarray:
        """Generate the next frame of the race for ``keys``, in the ``KEYS`` order."""
        if not self._frames:
            raise RuntimeError("no race in progress")
        torch = self._torch
        self._keys.append(torch.from_numpy(keys).cuda())
        context = torch.stack(self._frames[-self._n_past :])[None]
        actions = torch.stack(self._keys[-(self._n_past + 1) :])[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            new = self._frame_graph(context, actions, generator=self._generator)
            frame = self._decode(new)
        self._frames = (self._frames + [new[0]])[-self._window :]
        self._keys = self._keys[-self._window :]
        return frame

    def clear(self) -> None:
        """Drop the race in progress."""
        self._frames = []
        self._keys = []

    def _decode(self, latent: Any) -> np.ndarray:
        """Decode one normalized latent frame into a contiguous HWC uint8 image."""
        z = self._stats.denormalize(latent.float()).to(self._torch.bfloat16)
        return np.ascontiguousarray(self._from_vae_output(self._decode_graph(z))[0])
