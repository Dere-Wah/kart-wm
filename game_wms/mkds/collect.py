"""Record (frame, action, state) episodes from Mario Kart DS on Yoshi Falls or Moo Moo Farm (--track).

Every episode starts from a Time Trial savestate made by setup.py (one of --state), races a random
distance first to spread starts around the lap, then records. Each episode is one
.npz with arrays aligned on step t:
    frames[t]   uint8 (H, W, 3)  top screen at step t
    actions[t]  uint8 (6,)        keys held after observing frames[t] (driver.ACTION_KEYS)
    location, forward (T, 3); speed (T,)  from RAM, game units
    lap_distance (T,)  position along the lap; track_angle, track_offset (T,), see track.py
    mode (T,)   uint8 index into driver.MODES
    meta        JSON string: game, track, fps, driving style, ...

A step is 4 game frames (15 steps/s), the same rate as the TuxKart data.

Usage:
    uv run python -m game_wms.mkds.collect --out data/mkds_yoshi --episodes 400 --workers 24
    uv run python -m game_wms.mkds.collect --track moo_moo_farm --out data/mkds_farm --random-start 520 ...
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from game_wms.mkds.driver import ACTION_KEYS, BASE_MODE_MIX, FOCUS_MODE_MIX, MODES, RACE, SHORTCUT_MODE_MIX, STOP, Driver, Style
from game_wms.mkds.emulator import GAME_HZ, limit_threads
from game_wms.mkds.karts import kart_of_state
from game_wms.mkds.track import TRACKS, Track

_args = _emu = _track = None


def _init_worker(args):
    global _args, _emu, _track
    from game_wms.mkds.emulator import Emulator

    _args = args
    _track = Track.from_rom(args.rom, args.track)
    _emu = Emulator(args.rom)


def _run_episode(idx):
    args = _args
    path = Path(args.out) / f"ep_{idx:06d}.npz"
    if path.exists():
        return idx, 0
    rng = np.random.default_rng([args.seed, idx])
    mix = {"stop": FOCUS_MODE_MIX, "shortcuts": SHORTCUT_MODE_MIX}.get(args.focus, BASE_MODE_MIX)
    style = Style.sample(rng, mix, items=args.focus == "items")
    if args.focus == "items":
        # From the start line with all three mushrooms, half the time sitting there first.
        driver = Driver(_track, style, rng, args.fps, start_mode=STOP if rng.random() < 0.5 else RACE)
        warmup = 0
    else:
        lanes = _track.shortcuts if args.focus == "shortcuts" else None
        driver = Driver(_track, style, rng, args.fps, lanes=lanes)
        warmup = args.skip_start + int(rng.integers(0, args.random_start + 1))
    driver.mode_left += warmup
    frames_per_step = GAME_HZ // args.fps

    state = args.state[int(rng.integers(len(args.state)))]
    _emu.load_state(state)
    T = args.steps
    ep = dict(frames=np.empty((T, args.res, args.res, 3), np.uint8),
              actions=np.empty((T, len(ACTION_KEYS)), np.uint8),
              location=np.empty((T, 3), np.float32), forward=np.empty((T, 3), np.float32),
              speed=np.empty(T, np.float32), lap_distance=np.empty(T, np.float32),
              track_angle=np.empty(T, np.float32), track_offset=np.empty(T, np.float32),
              mode=np.empty(T, np.uint8))
    for t in range(warmup + T):
        k = _emu.kart()
        a = driver.act(k, t)
        i = t - warmup
        if i >= 0:
            ep["frames"][i] = _emu.frame(args.res)
            ep["actions"][i], ep["mode"][i] = a, driver.mode
            ep["location"][i], ep["forward"][i], ep["speed"][i] = k["location"], k["forward"], k["speed"]
            ep["lap_distance"][i], ep["track_angle"][i], ep["track_offset"][i] = _track.relation(k["location"], k["forward"])
        _emu.advance(frames_per_step, [ACTION_KEYS[j] for j in np.flatnonzero(a)])

    meta = dict(game="mkds", track=args.track, mode="time_trial", state=state.name, kart=kart_of_state(state),
                fps=args.fps, res=args.res, render="256x192 top screen squeezed to square",
                seed=args.seed, episode=idx, focus=args.focus, warmup=warmup, track_length=_track.length,
                action_keys=ACTION_KEYS, modes=MODES, style=style.to_dict())
    tmp = path.with_name(f".{path.stem}.tmp.npz")  # hidden, so ep_*.npz never matches a half-written file
    np.savez_compressed(tmp, **ep, meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)
    return idx, T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/mkds_yoshi")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--emu-threads", type=int, default=1, help="3D render threads per emulator (0 = DeSmuME's default, one per CPU)")
    p.add_argument("--rom", type=Path, default=Path("roms/mkds.nds"))
    p.add_argument("--track", choices=TRACKS, default="yoshi_falls")
    p.add_argument("--state", type=Path, nargs="+",
                   help="savestate(s) from setup.py for --track; each episode starts from a random one "
                        "(e.g. roms/karts/*.dst for many characters and karts; default roms/<track>_tt.dst)")
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--steps", type=int, default=900, help="frames per episode (900 = 60s at 15fps)")
    p.add_argument("--skip-start", type=int, default=0, help="drive this many steps before recording")
    p.add_argument("--random-start", type=int, default=450,
                   help="plus a random 0..N extra steps of driving (a lap is ~440), to spread starts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--focus", choices=["stop", "items", "shortcuts"],
                   help="targeted fine-tuning data: stop = a third of the time braked to a standstill "
                        "(driver.FOCUS_MODE_MIX); items = from the start line with the mushrooms, using them "
                        "often (use with e.g. --steps 300); shortcuts = race mode only takes "
                        "track.SHORTCUTS loops")
    args = p.parse_args()
    args.state = args.state or [Path(f"roms/{args.track}_tt.dst")]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    Track.from_rom(args.rom, args.track).save(Path(args.out) / f"track_{args.track}.npz")

    if args.emu_threads:
        limit_threads(args.emu_threads)
    total, failed = 0, []
    t0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, _init_worker, (args,)) as pool:
        with tqdm(total=args.episodes, unit="ep") as bar:
            for r in pool.imap_unordered(_safe_episode, range(args.episodes)):
                if isinstance(r, str):
                    tqdm.write(r)
                    failed.append(r)
                else:
                    total += r[1]
                bar.update()
                bar.set_postfix(hours=f"{total / args.fps / 3600:.2f}")
    print(f"recorded {total} new frames ({total / args.fps / 3600:.2f} h) to {args.out} in {time.time() - t0:.0f}s")
    if failed:
        print(f"{len(failed)} episodes failed. Rerun the same command to retry them.")
        sys.exit(1)


def _safe_episode(idx):
    try:
        return _run_episode(idx)
    except Exception as e:  # keep the pool going; the episode is retried on rerun
        return f"episode {idx} failed: {e!r}"


if __name__ == "__main__":
    main()
