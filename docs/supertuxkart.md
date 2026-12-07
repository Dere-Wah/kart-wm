# SuperTuxKart

## Setup notes

- **Python 3.10 is required.** PySuperTuxKart only ships wheels up to cp310.
- `third_party/pystk-data` is the upstream `PySuperTuxKartData` sdist with its asset
  URL switched to HTTPS, because the server now refuses plain HTTP.
- pystk `dlopen`s the unversioned `libEGL.so`, which only exists when `libegl-dev` is
  installed. `game_wms.tuxkart.egl.ensure_libegl()` works around this by symlinking the
  system `libEGL.so.1` and re-executing the process. Alternatively, run `sudo apt install libegl-dev`.

## Data collection and play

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
