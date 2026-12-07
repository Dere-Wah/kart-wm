"""Record (frame, action, state) episodes from SuperTuxKart for world-model training.

Each episode is saved as one .npz with arrays aligned on time step t:
    frames[t]   uint8 (H, W, 3)  observation at step t
    actions[t]  uint8 (8,)        keys held after observing frames[t] (0/1, in
                                  driver.ACTION_KEYS order); they produce frames[t+1]
    location, velocity (T, 3), rotation (T, 4) quaternion
    distance (T,)  overall distance raced; lap_distance (T,)  position along the lap
    mode (T,)      uint8 index into driver.MODES (race, wrong_way, wander, edge, idle)
    track_angle (T,)   heading vs track direction (0 forward, +-pi backwards)
    track_offset (T,)  distance from the centerline in half-widths (>1 is off track)
    meta        JSON string: track, kart, opponents, fps, driving style, ...

The track centerline is saved once per output directory as track_<name>.npz.

Usage:
    uv run python -m game_wms.tuxkart.collect --episodes 200 --workers 16
    uv run python -m game_wms.tuxkart.collect --tracks all --episodes 5000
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

from game_wms.tuxkart.driver import ACTION_KEYS, MODES, Driver, Style
from game_wms.tuxkart.egl import ensure_libegl

# Excludes battle arenas, soccer fields and cutscene "tracks". "mines" is also
# excluded: it segfaults on load in PySuperTuxKart 1.1.2.
RACE_TRACKS = (
    "abyss", "black_forest", "candela_city", "cocoa_temple", "cornfield_crossing",
    "fortmagma", "gran_paradiso_island", "hacienda", "lighthouse", "minigolf",
    "olivermath", "ravenbridge_mansion", "sandtrack", "scotland", "snowmountain",
    "snowtuxpeak", "stk_enterprise", "volcano_island", "xr591", "zengarden",
)

_args = None


def _init_worker(args):
    global _args
    import pystk

    _args = args
    cfg = getattr(pystk.GraphicsConfig, args.quality)()
    cfg.screen_width = args.res
    cfg.screen_height = args.res
    pystk.init(cfg)


def _run_episode(idx):
    import pystk

    args = _args
    path = Path(args.out) / f"ep_{idx:06d}.npz"
    if path.exists():
        return idx, 0

    rng = np.random.default_rng([args.seed, idx])
    track = str(rng.choice(args.tracks))
    kart = args.kart or str(rng.choice(pystk.list_karts()))
    opponents = int(rng.integers(0, args.max_opponents + 1))
    style = Style.sample(rng)

    rc = pystk.RaceConfig(
        track=track, num_kart=1 + opponents, laps=100, step_size=1 / args.fps,
        difficulty=int(rng.integers(0, 3)), seed=int(rng.integers(2**31)),
    )
    rc.players[0].controller = pystk.PlayerConfig.Controller.PLAYER_CONTROL
    rc.players[0].kart = kart
    race = pystk.Race(rc)
    try:
        race.start()
        race.step()
        state = pystk.WorldState()
        state.update()
        trk = pystk.Track()
        trk.update()
        driver = Driver(trk, style, rng, args.fps)
        # Every race starts on the start line, so race a random distance first to spread
        # episode starts evenly around the lap. The driver starts in race mode; extend it.
        warmup = args.skip_start + int(rng.integers(0, args.random_start + 1))
        driver.mode_left += warmup
        _save_track(trk, track)

        T = args.steps
        frames = np.empty((T, args.res, args.res, 3), np.uint8)
        actions = np.empty((T, len(ACTION_KEYS)), np.uint8)
        location = np.empty((T, 3), np.float32)
        velocity = np.empty((T, 3), np.float32)
        rotation = np.empty((T, 4), np.float32)
        distance = np.empty((T,), np.float32)
        lap_distance = np.empty((T,), np.float32)
        mode = np.empty((T,), np.uint8)
        track_angle = np.empty((T,), np.float32)
        track_offset = np.empty((T,), np.float32)
        for t in range(warmup + T):
            k = state.players[0].kart
            a = driver.act(k, t)
            i = t - warmup
            if i >= 0:
                frames[i] = race.render_data[0].image
                location[i], velocity[i], rotation[i] = k.location, k.velocity, k.rotation
                distance[i], lap_distance[i] = k.overall_distance, driver.lap_distance(k)
                actions[i], mode[i] = a, driver.mode
                track_angle[i], track_offset[i] = driver.track_relation(k)
            race.step(_to_pystk(pystk, a))
            state.update()
    finally:
        race.stop()
        del race

    meta = dict(
        track=track, kart=kart, opponents=opponents, difficulty=rc.difficulty,
        fps=args.fps, res=args.res, quality=args.quality, seed=args.seed, episode=idx,
        warmup=warmup, track_length=trk.length,
        action_keys=ACTION_KEYS, modes=MODES, style=style.to_dict(),
    )
    tmp = path.with_name(f".{path.stem}.tmp.npz")  # hidden, so ep_*.npz never matches a half-written file
    np.savez_compressed(
        tmp, frames=frames, actions=actions, location=location, velocity=velocity,
        rotation=rotation, distance=distance, lap_distance=lap_distance,
        mode=mode, track_angle=track_angle, track_offset=track_offset, meta=np.array(json.dumps(meta)),
    )
    os.replace(tmp, path)
    return idx, T


def _save_track(trk, name):
    path = Path(_args.out) / f"track_{name}.npz"
    if path.exists():
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(
        tmp, path_nodes=np.asarray(trk.path_nodes), path_width=np.asarray(trk.path_width),
        path_distance=np.asarray(trk.path_distance), length=trk.length,
    )
    os.replace(tmp, path)


def _to_pystk(pystk, keys):
    up, down, left, right, drift, nitro, fire, rescue = (bool(k) for k in keys)
    # Down is STK's brake key, which also reverses once stopped.
    return pystk.Action(
        steer=float(right) - float(left), acceleration=float(up), brake=down, drift=drift,
        nitro=nitro, fire=fire, rescue=rescue,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/raw")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tracks", default="lighthouse", help="comma-separated, or 'all'")
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--steps", type=int, default=900, help="frames per episode (900 = 60s at 15fps)")
    p.add_argument("--skip-start", type=int, default=0, help="drive this many frames before recording")
    p.add_argument("--random-start", type=int, default=0,
                   help="plus a random 0..N extra frames of racing, to spread starts around the lap")
    p.add_argument("--kart", help="kart for the player (default: random per episode)")
    p.add_argument("--max-opponents", type=int, default=5)
    p.add_argument("--quality", choices=["ld", "sd", "hd"], default="ld")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stall-timeout", type=float, default=120, help="seconds without a finished episode before giving up")
    args = p.parse_args()

    args.tracks = list(RACE_TRACKS) if args.tracks == "all" else args.tracks.split(",")
    unknown = set(args.tracks) - set(RACE_TRACKS)
    if unknown:
        p.error(f"unknown tracks {sorted(unknown)}; choose from {', '.join(RACE_TRACKS)}")
    Path(args.out).mkdir(parents=True, exist_ok=True)

    # pystk allows one instance per process, so parallelism is one process per worker.
    # Recycle workers periodically since pystk leaks memory across races.
    ctx = mp.get_context("spawn")
    total = 0
    failed = []
    with ctx.Pool(args.workers, _init_worker, (args,), maxtasksperchild=50) as pool:
        pending = {i: pool.apply_async(_run_episode, (i,)) for i in range(args.episodes)}
        last_progress = time.monotonic()
        with tqdm(total=args.episodes, unit="ep") as bar:
            while pending:
                done = [i for i, r in pending.items() if r.ready()]
                for i in done:
                    try:
                        total += pending.pop(i).get()[1]
                    except Exception as e:
                        tqdm.write(f"episode {i} failed: {e!r}")
                        failed.append(i)
                    bar.update()
                    bar.set_postfix(hours=f"{total / args.fps / 3600:.2f}")
                if done:
                    last_progress = time.monotonic()
                elif time.monotonic() - last_progress > args.stall_timeout:
                    # A worker that segfaults takes its task with it and Pool never
                    # reports it, so treat a long silence as those episodes being lost.
                    tqdm.write(f"no progress for {args.stall_timeout}s; giving up on episodes {sorted(pending)}")
                    failed += sorted(pending)
                    pool.terminate()
                    break
                time.sleep(0.2)
    print(f"recorded {total} new frames ({total / args.fps / 3600:.2f} h) to {args.out}")
    if failed:
        print(f"{len(failed)} episodes failed: {failed}. Rerun the same command to retry them.")
        sys.exit(1)


if __name__ == "__main__":
    ensure_libegl()
    main()
