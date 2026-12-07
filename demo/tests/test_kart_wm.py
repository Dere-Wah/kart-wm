"""Test the kart-wm application half with a fake model, and the model half with a fake GPU."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from reactor_runtime import ApplicationError, CommandError, StepOutcome
from reactor_runtime.interface.model.contract import ModelContract

import kart_wm_assets
import kart_wm_backend
import kart_wm_model
from kart_wm import KartWm
from kart_wm_model import (
    KartWmInput,
    KartWmModel,
    KartWmResult,
    KartWmStart,
    NoStart,
)
from kart_wm_types import (
    KartWmOutput,
    KartWmState,
    KeysChanged,
    RaceRestarted,
    StateUpdate,
)

FRAME = np.zeros((128, 128, 3), dtype=np.uint8)


class _FakeEngine:
    """Record the steps the application hands over and answer like the model half."""

    def __init__(self) -> None:
        self.inputs: list[KartWmInput] = []
        self.resets = 0
        self.error: Exception | None = None
        self._world_id: int | None = None
        self._index = 0

    def generate(self, input: KartWmInput) -> KartWmResult:
        self.inputs.append(input)
        if self.error is not None:
            raise self.error
        if input.world_id != self._world_id:
            self._world_id, self._index = input.world_id, 0
        else:
            self._index += 1
        return KartWmResult(frame=FRAME, world_id=input.world_id, index=self._index)

    def reset(self) -> None:
        self.resets += 1
        self._world_id = None


class _Client:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    async def send(self, message: Any) -> None:
        self.messages.append(message)


def _app(starts: dict[str, int] | None = None) -> tuple[KartWm, _FakeEngine, list[Any]]:
    app = KartWm()
    engine = _FakeEngine()
    app._engine = engine  # type: ignore[assignment]
    app._starts = starts or {"anywhere": 40, "line": 3}
    app.state = KartWmState()
    messages: list[Any] = []

    async def record(message: Any) -> None:
        messages.append(message)

    app.send = record  # type: ignore[method-assign]
    app._start_session()
    return app, engine, messages


def _step(app: KartWm) -> KartWmOutput:
    async def run() -> KartWmOutput:
        input = await app.process_input()
        try:
            result = app.generate(input)
        except (
            Exception
        ) as error:  # the runtime hands a model error to process_output()
            return await app.process_output(StepOutcome(error=error, elapsed=0.01))
        return await app.process_output(StepOutcome(result=result, elapsed=0.01))

    return asyncio.run(run())


def test_contract_publishes_the_commands_and_messages() -> None:
    contract = ModelContract.of(KartWm)
    assert set(contract.commands) == {"set_key_state", "reset", "set_paused"}
    document = contract.render_schema().to_openapi()
    assert set(document["webhooks"]) == {
        "keys_changed",
        "race_restarted",
        "state_update",
    }
    assert all(
        "Emits" in contract.commands[name].description
        for name in ("set_key_state", "reset")
    )
    assert all(
        field.info.description
        for command in contract.commands.values()
        for field in command.command.__command_fields__.values()
    )


def test_playout_is_pinned_to_the_training_rate() -> None:
    assert KartWm.fps == 15
    assert KartWm.buffer_size == 2


def test_a_new_race_carries_its_start_once() -> None:
    app, engine, _ = _app()
    first = _step(app)
    _step(app)

    assert isinstance(first, KartWmOutput)
    assert engine.inputs[0].start is not None
    assert engine.inputs[0].start.position == "anywhere"
    assert 0 <= engine.inputs[0].start.index < 40
    assert engine.inputs[1].start is None
    assert engine.inputs[1].world_id == engine.inputs[0].world_id


def test_a_paused_step_never_reaches_the_model() -> None:
    app, engine, _ = _app()
    app.state.paused = True

    with pytest.raises(ApplicationError, match="paused"):
        asyncio.run(app.process_input())
    assert engine.inputs == []


def test_held_keys_reach_the_next_step_and_are_broadcast() -> None:
    app, engine, messages = _app()
    _step(app)

    reply = asyncio.run(app.set_key_state("left", True))
    asyncio.run(app.set_key_state("up", True))
    _step(app)
    asyncio.run(app.set_key_state("left", False))
    _step(app)

    assert reply == KeysChanged(pressed_keys=["left"])
    assert messages == [
        StateUpdate(pressed_keys=["left"]),
        StateUpdate(pressed_keys=["up", "left"]),
        StateUpdate(pressed_keys=["up"]),
    ]
    assert engine.inputs[1].keys == frozenset({"up", "left"})
    assert engine.inputs[2].keys == frozenset({"up"})


def test_reset_starts_a_new_race_at_the_requested_position() -> None:
    app, engine, messages = _app()
    _step(app)
    asyncio.run(app.set_key_state("up", True))
    messages.clear()

    reply = asyncio.run(app.reset("line"))
    _step(app)

    assert reply == RaceRestarted(start="line")
    assert messages == [StateUpdate(pressed_keys=[])]
    fresh = engine.inputs[-1]
    assert fresh.world_id == engine.inputs[0].world_id + 1
    assert fresh.start is not None and fresh.start.position == "line"
    assert 0 <= fresh.start.index < 3
    assert fresh.keys == frozenset()


def test_reset_refuses_a_position_without_starts_and_sends_nothing() -> None:
    app, engine, messages = _app({"anywhere": 40, "line": 0})
    _step(app)
    world_id = app.state._world_id

    with pytest.raises(CommandError) as refused:
        asyncio.run(app.reset("line"))

    assert refused.value.code == "no_start"
    assert messages == []
    assert app.state._world_id == world_id


def test_a_model_error_is_raised_and_the_race_start_is_kept() -> None:
    app, engine, _ = _app()
    engine.error = RuntimeError("GPU fault")

    with pytest.raises(RuntimeError, match="GPU fault"):
        _step(app)

    engine.error = None
    _step(app)
    assert engine.inputs[0].start is not None
    assert engine.inputs[1].start == engine.inputs[0].start


def test_a_joining_viewer_gets_the_held_keys() -> None:
    app, _, _ = _app()
    app.state._pressed_keys = frozenset({"drift", "up"})
    client = _Client()

    asyncio.run(app._connected(client))  # type: ignore[arg-type]

    assert client.messages == [StateUpdate(pressed_keys=["up", "drift"])]


def test_a_leaving_viewer_releases_the_keys() -> None:
    app, _, messages = _app()
    app.state._pressed_keys = frozenset({"up"})

    asyncio.run(app._disconnected())

    assert app.state._pressed_keys == frozenset()
    assert messages == [StateUpdate(pressed_keys=[])]


def test_session_end_resets_the_model() -> None:
    app, engine, _ = _app()
    _step(app)

    app._end_session()

    assert engine.resets == 1


class _FakeBackend:
    """Stand in for the GPU work and record what the model half asks of it."""

    starts = {"anywhere": 10, "line": 2}
    checkpoint_step = 100_000

    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []

    def start(self, position: str, index: int, seed: int) -> np.ndarray:
        self.calls.append(("start", position, index, seed))
        return FRAME

    def step(self, keys: np.ndarray) -> np.ndarray:
        self.calls.append(("step", keys.tolist()))
        return FRAME

    def clear(self) -> None:
        self.calls.append(("clear",))


def _model() -> tuple[KartWmModel, _FakeBackend]:
    model = KartWmModel()
    backend = _FakeBackend()
    model._backend = backend
    return model, backend


def test_model_starts_a_race_then_steps_it_with_the_keys_in_dataset_order() -> None:
    model, backend = _model()
    start = KartWmStart(position="line", index=1, seed=7)

    first = model.generate(KartWmInput(world_id=1, start=start, keys=frozenset({"up"})))
    second = model.generate(
        KartWmInput(world_id=1, start=None, keys=frozenset({"up", "right", "drift"}))
    )

    assert (first.world_id, first.index) == (1, 0)
    assert (second.world_id, second.index) == (1, 1)
    assert backend.calls == [
        ("start", "line", 1, 7),
        ("step", [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
    ]


def test_model_refuses_a_new_race_without_a_start() -> None:
    model, backend = _model()

    with pytest.raises(NoStart):
        model.generate(KartWmInput(world_id=1, start=None, keys=frozenset()))
    assert backend.calls == []


def test_model_reset_drops_the_race() -> None:
    model, backend = _model()
    start = KartWmStart(position="anywhere", index=0, seed=0)
    model.generate(KartWmInput(world_id=1, start=start, keys=frozenset()))

    model.reset()

    assert backend.calls[-1] == ("clear",)
    with pytest.raises(NoStart):
        model.generate(KartWmInput(world_id=1, start=None, keys=frozenset()))


@pytest.mark.parametrize("module", [kart_wm_model, kart_wm_backend, kart_wm_assets])
def test_model_half_imports_nothing_from_the_runtime(module: Any) -> None:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    imported |= {
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    }
    assert not any(name.split(".")[0] == "reactor_runtime" for name in imported)
