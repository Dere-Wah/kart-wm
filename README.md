# kart-wm

Playable world models of kart racing games, trained on a single GPU. There is no game
engine underneath: a 130M-parameter diffusion transformer generates every frame in real
time from the keys you press, after learning the tracks, the controls, drifting and items
purely from recorded gameplay.

- **Mario Kart DS** (through the DeSmuME emulator): Yoshi Falls, Moo Moo Farm, Waluigi
  Pinball and Delfino Square. Play the hosted version at
  [alipanju.com/kart-wm](https://alipanju.com/kart-wm/), which also has the write-up.
- **SuperTuxKart** (open source, no ROM needed): the Lighthouse track.

This repository is code only. It contains no game ROMs, savestates, gameplay data, music or
model weights: to train your own, bring your own legally obtained copy of the game.
A fan project, not affiliated with or endorsed by Nintendo.

## How it works

1. **Collect.** A scripted bot drives the game in many emulator copies at once (32 on a
   16-core CPU), recording frames, keys and game state. It switches between racing,
   driving the wrong way, wandering off the road, hitting walls, drifting, using items and
   reversing out of trouble, so the model also sees mistakes and how to recover from them.
   Every episode starts from a random point on the lap.
2. **Encode.** Each frame is squeezed to 128x128 and encoded with the frozen FLUX.1 VAE
   into a 16x16x16 latent (64 tokens per frame after 2x2 patches).
3. **Train.** A block-causal latent DiT (each frame attends to itself and earlier frames),
   conditioned on the keys held at each frame, trained with flow matching and diffusion
   forcing (every frame gets its own noise level). Controls are dropped on 10% of clips, so
   the model also learns what happens with no input. 100k steps of 32 one-second clips
   took about 9 hours per track on an RTX 6000 Ada.
4. **Play.** From one second of real frames on the start line, the model generates each
   new frame from the last 15 frames and the keys held, with 5 denoising steps, a KV cache
   and CUDA graphs: 15 fps on an L4.

See [docs/PLAN.md](docs/PLAN.md) for the original design notes (written for SuperTuxKart;
the pipeline is the same for every game).

## Layout

```
game_wms/
  games.py          per-game settings for the shared pipeline: action keys, labels, eval probes, W&B project
  encode.py         episodes -> frozen FLUX VAE latents (train/val split, stats)
  data.py           clip loader over the latents
  model.py          causal latent DiT
  train.py          flow-matching training with diffusion forcing
  sample.py         generation, KV-cached
  fast.py           CUDA-graph per-frame generation and decoding, for real-time play
  mkds/             Mario Kart DS (DeSmuME): setup, track (from the ROM), driver, collect, web
  tuxkart/          SuperTuxKart: collect, driver, coverage, preview, and the playable model (play, web)
deploy/
  export.py         checkpoints -> deploy/bundle (weights, start frames, VAE) + page assets
  modal_app.py      the hosted player: a websocket per player on a Modal GPU (or run it locally)
  results.py        PSNR of generated vs real frames on held-out drives
  release.sh        export + deploy in one go
  site/index.html   the web page: course select, keyboard and touch controls
```

## Setup

```bash
uv sync   # first run downloads ~620 MB of SuperTuxKart assets
```

- **Python 3.10 is required.** PySuperTuxKart only ships wheels up to cp310.
- `third_party/pystk-data` is the upstream `PySuperTuxKartData` sdist with its asset
  URL switched to HTTPS, because the server now refuses plain HTTP.
- pystk `dlopen`s the unversioned `libEGL.so`, which only exists when `libegl-dev` is
  installed. `game_wms.tuxkart.egl.ensure_libegl()` works around this by symlinking the
  system `libEGL.so.1` and re-executing the process. Alternatively, run `sudo apt install libegl-dev`.
- Mario Kart DS: put your own dump of *Mario Kart DS (USA)* at `roms/mkds.nds`. `roms/` is
  gitignored: ROMs and anything made from them (savestates) stay local.
- Training logs to Weights & Biases if you are logged in (`wandb login`).

## Shared pipeline

```bash
uv run python -m game_wms.encode --data data/mkds_yoshi --out data/mkds_yoshi_latents
uv run python -m game_wms.train --data data/mkds_yoshi_latents --preset base --steps 100000 --compile --name mkds-base-100k
```

`encode.py` reads the game from the episodes' `meta["game"]` and writes it to
`stats.json`, where `train.py` picks up the game's action-probe keys and W&B project. The
number of action keys comes from the data. Every 1,000 steps, training generates a few
seconds of video from held-out drives with the keys that were really pressed and logs it
next to the real footage, with its PSNR.

## Mario Kart DS: data collection

Yoshi Falls in Time Trial, Mario in the B Dasher, through DeSmuME (`py-desmume`). Bring
your own ROM (USA, AMCE) as `roms/mkds.nds`.

```bash
uv run python -m game_wms.mkds.setup       # once: menus -> roms/yoshi_falls_tt.dst

# The dataset: 1500 episodes of 60 s (25 h)
uv run python -m game_wms.mkds.collect --out data/mkds_yoshi --episodes 1500 --workers 24

uv run python -m game_wms.encode --data data/mkds_yoshi --out data/mkds_yoshi_latents
uv run python -m game_wms.train --data data/mkds_yoshi_latents --preset base --steps 100000 --compile --name mkds-base-100k
uv run python -m game_wms.mkds.web         # port 8767

# Targeted data: a third of the time braked to a standstill with nothing pressed, which
# the base data almost never shows (0.2% of frames), for fine-tuning with --mix-data
uv run python -m game_wms.mkds.collect --out data/mkds_stop --episodes 300 --workers 16 --focus stop --seed 1

# Other characters and karts: one savestate each (8 characters x their own/Standard kart),
# then episodes that each start from a random one
for c in mario luigi peach toad yoshi dk wario bowser; do for k in 1 2; do
  uv run python -m game_wms.mkds.setup --character $c --kart $k --out roms/karts/${c}_$k.dst; done; done
uv run python -m game_wms.mkds.collect --out data/mkds_karts --episodes 960 --workers 20 --seed 3 \
  --state $(ls roms/karts/*.dst | grep -v mario_1)
```

Web controls: arrows drive (up = A, down = B), space drifts (R), X uses an item (L).
If `roms/yoshi_falls_music.m4a` exists (your own file; `--music` picks another), the local
page loops it; M toggles it. Nothing from `roms/` is ever bundled for hosting.

`mkds/emulator.py` steps the DS one 60 Hz frame at a time; a dataset step is 4 frames
(15 fps, real speed, like TuxKart). The observation is the top screen (256×192 with the
HUD) squeezed to 128×128. The kart's position, heading and speed come from RAM.
Time Trial would end after 3 laps and the game would take over the kart, so the
emulator winds the lap counters back whenever lap 2 starts (two at fixed addresses, two
in the race status, found through the pointer at 0x021755FC since it moves with the character): the race never ends and the
HUD always reads LAP 1/3.

`mkds/track.py` reads the course straight from the ROM (`bank_course.carc` ->
`course_map.nkm`): the CPU route (EPOI/EPAT, which forks into two lanes), checkpoints
(CPOI, whose lines across the road give its width), and the start position. The driver
(`mkds/driver.py`) uses the TuxKart driver's modes (race on one of the route's lanes,
wrong_way, wander, edge, idle, plus stop for `--focus` data), tuned for a narrow road that circles the waterfall pool.
The pool side drops into the water past about a third of a half-width from the line,
while the outside is a wall, so wander and edge offsets are asymmetric. Lakitu fishes the
kart out after a fall (about 1.25 falls a minute, 3-4% of frames in the water); the
driver doesn't count his few seconds of holding the kart as being stuck. Every episode
starts from the savestate and drives a random 0-30 s first, to spread starts around the
lap (about 29 s at full speed). 24 workers together run about 28× real time, so 25 h
takes about an hour.

| key | shape | notes |
|---|---|---|
| `frames` | (T, 128, 128, 3) uint8 | top screen |
| `actions` | (T, 6) uint8 | `up, down, left, right, drift, item` = A, B, ←, →, R, L |
| `location`, `forward` | (T, 3) | kart position and facing unit vector, game units, y-up |
| `speed` | (T,) | game units per frame (top speed about 7.5, mushroom 9.7) |
| `lap_distance` | (T,) | along the main route loop (10,827 units) |
| `track_angle`, `track_offset` | (T,) | heading vs the route; sideways offset in half-widths (+ = pool side) |
| `mode` | (T,) uint8 | index into `meta["modes"]` |
| `meta` | JSON string | game, track, fps, driving style and mode mix, seed |

## SuperTuxKart

The first game the pipeline was built on: open source, so no ROM is needed.

```bash
# The current dataset: lighthouse only, one kart, no opponents, 600 x 3 min (30 h)
uv run python -m game_wms.tuxkart.collect --tracks lighthouse --kart tux --max-opponents 0 \
    --skip-start 45 --random-start 700 --steps 2700 --episodes 600 --workers 24 --out data/lighthouse

# Check coverage (prints stats, writes data/lighthouse/coverage.png)
uv run python -m game_wms.tuxkart.coverage data/lighthouse

# Watch episodes as GIFs with the keys and driving mode overlaid
uv run python -m game_wms.tuxkart.preview data/lighthouse/ep_000000.npz

# Play the trained model
uv run python -m game_wms.tuxkart.play
uv run python -m game_wms.tuxkart.web
```

pystk's built-in AI does not expose its actions, so the player kart is driven by a
scripted driver (`game_wms/tuxkart/driver.py`) and opponents, if any, use the game's AI.

An autoregressive world model drifts into states a clean racing line never visits, so
the driver switches every few seconds between modes. Target share of time, varied per
episode:

| mode | share | behavior |
|---|---|---|
| `race` | 40% | follow the track centerline |
| `wrong_way` | 20% | turn around and drive the track backwards |
| `wander` | 20% | follow a randomly drifting heading: off-road, beaches, trees, cliffs |
| `edge` | 13% | aim past the track edge to hit walls, fences and barriers |
| `idle` | 7% | coast, brake or reverse for a moment |

On top of that, random key bursts happen, and when stuck the driver reverses out with
counter-steering, then rescues if that fails three times. Skill and noise also vary per
episode. Change the mix with `BASE_MODE_MIX` in `driver.py`.

Actions are keyboard keys, so a trained model can be played with a keyboard. The driver
computes analog steering and throttle targets and taps the arrow keys to match them on
average, the way a player feathers the keys through a gentle curve. It always holds ↑
below 8 m/s, because the kart can't launch from a standstill with ↑ feathered.

Each episode is saved as `ep_XXXXXX.npz`:

| key | shape | notes |
|---|---|---|
| `frames` | (T, H, W, 3) uint8 | observation at step t |
| `actions` | (T, 8) uint8 | keys held (0/1): `up, down, left, right, drift, nitro, fire, rescue`; pressed after `frames[t]`, produce `frames[t+1]`. Down is brake/reverse. |
| `location`, `velocity` | (T, 3) | world coordinates, y-up |
| `rotation` | (T, 4) | quaternion |
| `distance` | (T,) | overall distance raced (unreliable before the first start-line crossing) |
| `lap_distance` | (T,) | position along the lap |
| `mode` | (T,) uint8 | index into `meta["modes"]` |
| `track_angle` | (T,) | heading vs track direction: 0 forward, ±π backwards |
| `track_offset` | (T,) | distance from the centerline in half-widths; >1 is off the track |
| `meta` | JSON string | track, kart, opponents, fps, driving style and mode mix, seed |

Load with `json.loads(str(np.load(path)["meta"]))`. Each output directory also gets
`track_<name>.npz` with the track centerline and widths.

Defaults: 128×128 at 15 fps, `ld` render quality. A compressed frame is about 32 KB,
so 30 h of gameplay is about 52 GB.

## Hosting the player

`deploy/export.py` packs one or more checkpoints into `deploy/bundle/` (bf16 EMA weights,
one second of start-line latents per course and kart, and the VAE) plus the page's
assets (kart portraits and short generated previews). Nothing from the ROM is needed at
serve time.

```bash
uv run python -m deploy.export --model yoshi_falls=runs/mkds-base-100k/ckpt.pt --steps 5

# Run the player and the page together on your own GPU: http://127.0.0.1:8770
uv run --with fastapi --with "uvicorn[standard]" --with modal python -m deploy.modal_app

# Or host it: the player on Modal (one GPU container per player, L4 first)...
modal deploy deploy/modal_app.py
# ...and the page (deploy/site with assets/) on any static host, with MODAL_PLAY_URL in
# deploy/site/index.html set to the play endpoint the deploy printed.
```

Options, set at deploy time: `MKDS_ACCESS_CODE` (a code players must enter; empty = open),
`MKDS_WARM_SPARES` (loaded containers kept waiting, so a new player starts in about a
second instead of a ~25 s cold start; they bill while idle) and `POSTHOG_KEY` (optional
per-race analytics).

## License

MIT, see [LICENSE](LICENSE). That covers this code only, not any game or its assets.
