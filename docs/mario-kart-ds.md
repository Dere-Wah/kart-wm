# Mario Kart DS

## Training pipeline

```bash
uv run python -m game_wms.encode --data data/mkds_yoshi --out data/mkds_yoshi_latents
uv run python -m game_wms.train --data data/mkds_yoshi_latents --preset base --steps 100000 --compile --name mkds-base-100k
```

`encode.py` reads the game from the episodes' `meta["game"]` and writes it to
`stats.json`, where `train.py` picks up the game's action-probe keys and W&B project. The
number of action keys comes from the data. Every 1,000 steps, training generates a few
seconds of video from held-out drives with the keys that were really pressed and logs it
next to the real footage, with its PSNR.

## Data collection

Yoshi Falls in Time Trial, Mario in the B Dasher, through DeSmuME (`py-desmume`). Bring
your own ROM (USA, AMCE) as `roms/mkds.nds`. On Linux, `collect.py` compiles a tiny
`LD_PRELOAD` shim (`cores.c`) with `gcc` to cap DeSmuME's render threads per worker (pass
`--emu-threads 0` to skip it). Pass `--track` (`yoshi_falls`, `moo_moo_farm`,
`waluigi_pinball`, `delfino_square`) to `setup.py`, `collect.py`, and `web.py` for the other
courses.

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
