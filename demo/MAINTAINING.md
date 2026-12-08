# Maintaining the Reactor port

What this folder pins, how to move each pin, and how to check a change before
it ships. [AGENTS.md](./AGENTS.md) holds the same rules in the form a coding
agent follows; keep the two in step.

## What is pinned, and where

Every source is pinned by full commit. A pin that appears twice must say the
same thing in both places; `tests/test_kart_wm_weights.py` checks the ones a
test can read.

| Pin | Where | Moves when |
| --- | --- | --- |
| Model code (`game_wms/`) commit | `reactor.yaml` `build.run` and `kart_wm.yaml` `source.revision` | `game_wms/model.py`, `sample.py`, `fast.py`, `data.py`, `encode.py` or `tuxkart/` changes in a way the served model needs |
| Checkpoint repository and revision | `kart_wm.yaml` `checkpoint` | a new SuperTuxKart model is published on Hugging Face |
| VAE repository and revision | `kart_wm.yaml` `vae` | rarely; the checkpoint was trained on this VAE's latents |
| Reactor Runtime release | `reactor.yaml` `build.runtime_version`, and the install line in the README's Tests section | a new runtime release is wanted |
| Python dependencies | `requirements.txt` | the root `uv.lock` moves torch or diffusers, or the runtime needs newer ones |
| CUDA base image | `reactor.yaml` `build.cuda_version` | torch moves to another CUDA major |
| Sessions per instance | `reactor.yaml` `runtime.model_server.max_batch` and `batch_window` | the GPU changes, or the step time does; see [below](#changing-how-many-sessions-an-instance-serves) |
| JS SDK | `client/package.json` | a new `@reactor-team/js-sdk` release is wanted |

The image fetches `game_wms/` from GitHub at the pinned commit instead of
copying it from this checkout: the build context is this folder, and the
remote builder behind `reactor deploy` reads nothing outside it. A change to
`game_wms/` therefore reaches Reactor only once it is pushed and the pin moves
to its commit.

## Moving a pin

**Model code.** Push the change, then set the new commit in both
`reactor.yaml` and `kart_wm.yaml`. `kart_wm_backend.py` imports
`build_model`, `FrameGraph`, `DecodeGraph`, `ClipDataset`, `LatentStats`,
`from_vae_output`, `ACTION_KEYS`, `race_starts`, `N_CONTEXT` and
`LINE_METERS`; a change to any of their signatures or meanings needs the
backend changed with it. Load stops with an error if `ACTION_KEYS` stops
matching the eight keys the contract publishes.

**Checkpoint.** Set the new revision in `kart_wm.yaml`, rebuild the weights
folder with `prepare_weights.py`, and start the model once with
`serve_local.sh`. A checkpoint with a window other than 16 frames, or another key
count, stops `load()` with an error; the CUDA graphs are captured for exactly
15 past frames and 8 keys. A change to the files the folder holds, or to
where `load()` reads them, is at least a minor `model.version` bump, because a
deploy with the previous `--weights` folder fails on it.

**Runtime.** Set `build.runtime_version`, install the same release where the
tests run, and run the checks below. Read the runtime's release notes for
changes to `ReactorApp`, `InputField` or the schema.

**Python dependencies.** For CUDA 13 the build resolves a package from the
PyTorch index first whenever that index carries it, and takes no other
version of it. Pin such packages (`tqdm`, `numpy`, `pillow`) to a version
that index publishes, or the build fails with "no version of ... found".
torch from PyPI is a CUDA 13.0 build, which `build.cuda_version` matches.

**JS SDK.** Bump `client/package.json`, then `pnpm install`, `pnpm typecheck`
and `pnpm build`. Regenerate the client if the generator's template changed.

## Changing what a client sees

A command, a parameter, a message, a field description or the track is the
client contract. A change to it:

1. bumps `model.version` in `reactor.yaml`: a patch for a description, at
   least a minor for anything else;
2. renders the schema before and after and diffs the two, so only the
   intended surface moves:

   ```sh
   PYTHONPATH=. python -m reactor_runtime.schema --path . \
     --version "$(python -c 'import yaml; print(yaml.safe_load(open("reactor.yaml"))["model"]["version"])')" \
     --out /tmp/kart-wm-schema.json
   ```

3. regenerates the browser client's typed model client from that schema, as
   [client/lib/kart_wm/README.md](./client/lib/kart_wm/README.md) shows, and
   updates the client code that calls it;
4. updates the README's "Inputs and controls" and "Output and messages", and
   the client's legend and README.

`tests/test_kart_wm_client.py` fails while the client is out of date.

## Checking a change

Without a GPU, from this folder:

```sh
PYTHONPATH=. python -m pytest tests/ -q
python -m reactor_runtime.schema --path . --out /tmp/kart-wm-schema.json
reactor validate
(cd client && pnpm install && pnpm typecheck && pnpm build)
```

With a GPU, once per change to the backend, a pin, or the weights layout:

```sh
reactor build
docker run --rm --gpus device=0 --network host --shm-size 4g \
  -v "$PWD/weights:/weights:ro" --entrypoint bash reactor-local/demo:dev \
  -c 'cd /app && ./serve_local.sh /weights'
(cd client && pnpm dev)   # connect, drive, reset from the line, pause, resume
```

A healthy run loads in about 10 seconds, shows the first frame within a
second of connecting, and holds 15 fps with no dropped frames. Connect a
second time to the same session runtime: the second session must behave like
the first. Then load every session at once, with one client per session
runtime holding a key, and check each still receives 15 fps; the model
server logs the sessions per step and the step time every 10 seconds.

## Changing how many sessions an instance serves

`runtime.model_server.max_batch` sets the rows the model holds, the batch
sizes the CUDA graphs are captured for, and, with no explicit
`model.resources.sessions.count`, the session count. A step that is longer
than a frame period (66.7 ms) slows every session below 15 fps, so time the
batch on the GPU it will run on before raising it:

```sh
python bench.py --weights /weights 1 8 16 20 24
```

Keep `batch_window` longer than a step. The runtime counts the window from a
batch's first request, and a shorter window lets the sessions settle into
groups that take turns, each step half full; at a window of 20 ms, 20
sessions on a B200 ran at 12.4 fps instead of 15.

## Things that look wrong but are not

- **`n_karts` is `None` in the checkpoint.** The SuperTuxKart model is not
  kart-conditioned; the backend reads it as 0.
- **The first frame of a race is not generated.** It is the last of the 15
  real frames the race starts from, as in the upstream player.
- **Steps and guidance are not client settings.** The frame step is a CUDA
  graph captured for one step count with guidance 1, as in the hosted Modal
  player. Change `inference.denoising_steps` in `kart_wm.yaml` to trade speed
  for quality.
- **`accelerate` warning at load.** diffusers suggests it for faster VAE
  loading; the VAE is 160 MB and loads in well under a second without it.
