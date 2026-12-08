# Agent instructions for `demo/`

This folder serves the SuperTuxKart model on Reactor and holds a browser client
for it (`client/`). Read [README.md](./README.md) for what it does and
[MAINTAINING.md](./MAINTAINING.md) for every pin and check; this file is the
short list of rules that a change must not break.

## The two halves stay apart

- `kart_wm.py` is the application half, one per session runtime. It owns the
  commands, the lifecycle hooks and the three step hooks, and reaches the
  model through a `ModelClient` held as `self._engine`. `process_input()`
  refuses a step with `ApplicationError`; `generate()` is one line that
  forwards to the model server; `process_output()` maps the result to `main_video` and re-raises a model
  error. A command refuses with `CommandError(code, message)` and names every
  code in its description.
- `kart_wm_model.py`, `kart_wm_backend.py` and `kart_wm_assets.py` are the
  model half. They import nothing from `reactor_runtime`; a test checks it.
  New information reaches the model only through `KartWmInput`, and the
  application reads the model only through `KartWmResult`.
- `kart_wm_server.py` is the model server adapter, once per instance. It loads
  the model with `max_batch` rows, gives each slot its row, refuses a slot
  beyond the batch, and latches an engine failure into `health()`. It holds
  no client logic.
- The model half holds one race per row and steps every asking row in one
  call. A row that cannot step fails alone with `NoStart`; the others step.
  Rows never read each other's state, and each row draws its noise from its
  own generator.
- A new race is a new `world_id` on the input. Its `KartWmStart` rides on the
  input until a result reports that id applied. The model's `reset(row)`
  empties one row: the model server calls it when a slot opens or closes, and
  the application empties its own row with `ModelClient.reset()`, at session
  start and end and after `ResetRequired`.
- GPU tensors never live on `KartWmState`; it holds keys, ids and a start.

The runtime's
[`application-model-isolation`](https://github.com/reactor-team/reactor-runtime/blob/main/skills/application-model-isolation/SKILL.md)
skill states these rules in full.

## Weights and startup

- Nothing the container runs downloads: no `snapshot_download`,
  `from_pretrained` with a repository id, URL fetch or `git clone` outside
  `prepare_weights.py` and `reactor.yaml`'s `build.run`.
- `load()` reads the weights folder read-only and raises an error naming
  `prepare_weights.py` when a file is missing.
- Every source is pinned by full commit, and `reactor.yaml`, `kart_wm.yaml`
  and the README agree on each one.
- `build.runtime_env` keeps `HF_HUB_OFFLINE: "1"`, and `.dockerignore` keeps
  `weights/` and `client/`.

## The client contract

Commands, parameters, messages, descriptions and the track are what clients
are built against. Change them on purpose only, and in the same change: bump
`model.version`, diff the rendered schema, regenerate
`client/lib/kart_wm/client.ts` and `client.react.tsx` (never edit them by
hand), and update the README and the client's legend.
`tests/test_kart_wm_client.py` fails while the generated client is stale.

## Before you finish

```sh
PYTHONPATH=. python -m pytest tests/ -q
python -m reactor_runtime.schema --path . --out /tmp/kart-wm-schema.json
reactor validate
(cd client && pnpm typecheck && pnpm build)
```

Say in the PR whether the model was started with `serve_local.sh` and driven
from the browser client, and whether every session was loaded at once; a
change to the backend, a pin, the weights layout or `max_batch` needs that
run.
Never print or commit a Hugging Face token, a Reactor API key or a session
token.
