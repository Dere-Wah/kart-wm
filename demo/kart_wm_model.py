"""The model half of kart-wm: the weights, the race in progress, one frame per step.

Plain Python. This module imports nothing from ``reactor_runtime`` and knows
nothing about clients, tracks, or commands. It owns the world model, the
second of frames and keys it conditions on, and its own frame count, and it
raises its own exception when it cannot step from the state it holds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from kart_wm_assets import check_source, read_config, resolve_weights

# The dataset's key layout: one 0/1 entry per key, in this order.
KEYS = ("up", "down", "left", "right", "drift", "nitro", "fire", "rescue")
# Where a race can start: anywhere on the lap, or just past the start/finish line.
START_POSITIONS = ("anywhere", "line")


@dataclass(frozen=True)
class KartWmSetup:
    """Report how many held-out starting points each start position offers."""

    starts: dict[str, int]
    checkpoint_step: int


@dataclass(frozen=True)
class KartWmStart:
    """Choose the held-out second of real driving that a new race begins from."""

    position: str
    index: int
    seed: int


@dataclass(frozen=True)
class KartWmInput:
    """Carry one step: the race it belongs to and the keys held for its frame.

    ``start`` is set only on the step that applies a new ``world_id``.
    """

    world_id: int
    start: KartWmStart | None
    keys: frozenset[str]


@dataclass(frozen=True)
class KartWmResult:
    """Report one frame and the race it belongs to.

    ``index`` is 0 for the last real frame a race starts from and counts the
    generated frames after it.
    """

    frame: np.ndarray
    world_id: int
    index: int


class NoStart(Exception):
    """A step asked for a new race and carried no starting point."""


class Backend(Protocol):
    """The GPU work the model half drives; ``kart_wm_backend`` implements it."""

    starts: dict[str, int]
    checkpoint_step: int

    def start(self, position: str, index: int, seed: int) -> np.ndarray: ...

    def step(self, keys: np.ndarray) -> np.ndarray: ...

    def clear(self) -> None: ...


class KartWmModel:
    """Load the world model once and generate one race a frame at a time."""

    def __init__(self) -> None:
        self._backend: Backend | None = None
        self._world_id: int | None = None
        self._index = 0

    def load(self, config_path: Path | None, weights_root: Path) -> KartWmSetup:
        """Load the checkpoint, the VAE and the starting points; nothing downloads."""
        from kart_wm_backend import KartWmBackend

        config = read_config(config_path)
        source = check_source(config)
        weights = resolve_weights(weights_root)
        self._backend = KartWmBackend(source, weights, config.denoising_steps)
        return KartWmSetup(
            starts=dict(self._backend.starts),
            checkpoint_step=self._backend.checkpoint_step,
        )

    def generate(self, input: KartWmInput) -> KartWmResult:
        """Start the race the input names, or generate its next frame."""
        if self._backend is None:
            raise RuntimeError("kart-wm model was not loaded")
        if input.world_id != self._world_id:
            if input.start is None:
                raise NoStart(f"race {input.world_id} has no starting point")
            frame = self._backend.start(
                input.start.position, input.start.index, input.start.seed
            )
            self._world_id = input.world_id
            self._index = 0
            return KartWmResult(frame=frame, world_id=input.world_id, index=0)
        held = np.array([key in input.keys for key in KEYS], dtype=np.float32)
        frame = self._backend.step(held)
        self._index += 1
        return KartWmResult(frame=frame, world_id=input.world_id, index=self._index)

    def reset(self) -> None:
        """Drop the race in progress; the loaded weights stay."""
        if self._backend is not None:
            self._backend.clear()
        self._world_id = None
        self._index = 0
