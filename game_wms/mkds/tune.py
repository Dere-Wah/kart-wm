"""Measure a new track's driver.TUNING: drive with the driver held in one mode at a fixed
sideways offset and report how it went, the way the existing entries were measured by hand.

    uv run python -m game_wms.mkds.tune --track waluigi_pinball

For each lane of the route (race mode), and each offset from the main route in
half-widths (edge mode; negative = left of the lap direction), it drives --steps steps from
the setup.py savestate and prints laps covered, mean speed, and where on the lap (fraction) it fell
(Lakitu teleports) or got stuck and reversed out. Reading the table:
    race_lanes    lanes that finish without falls
    road_offsets  the widest offsets that keep near full speed and never fall (wander)
    edge_offsets  per side, offsets that scrape a wall (speed drops) or fall now and then
    fallen_y      only needed when falls are common; -inf leaves it to teleport detection
One emulator per process (py-desmume), so runs go to a process pool.
"""
import argparse
import multiprocessing as mp
from pathlib import Path

import numpy as np

from game_wms.mkds import driver as drv
from game_wms.mkds.emulator import GAME_HZ
from game_wms.mkds.track import TRACKS, Track

FPS = 15
_emu = _track = None


def _init(rom, track):
    global _emu, _track
    from game_wms.mkds.emulator import Emulator

    _emu = Emulator(rom)
    _track = Track.from_rom(rom, track)
    drv.TUNING.setdefault(track, dict(race_lanes=tuple(range(len(_track.loops))), road_offsets=(-0.5, 0.5),
                                      edge_offsets={-1.0: (1.0, 1.0), 1.0: (1.0, 1.0)}, fallen_y=-np.inf))


def _run(job):
    kind, value, state, steps, lookahead, steer_gain = job
    style = drv.Style(lookahead=lookahead, steer_gain=steer_gain, throttle=1.0, steer_noise=0.0, random_prob=0.0,
                      drift_prob=0.0, item_prob=0.0, mode_mix=np.array([1.0, 0, 0, 0, 0, 0]))
    d = drv.Driver(_track, style, np.random.default_rng(0), FPS)
    d.mode_left = 10**9
    if kind == "lane":
        d.lane = _track.loops[value]
    else:
        d.mode = drv.EDGE
        d.edge_side, d.edge_offset = (1.0 if value >= 0 else -1.0), abs(value)
    _emu.load_state(state)
    L = _track.length
    prev, travelled = None, 0.0
    speeds, offsets, falls, stuck = [], [], [], []
    for t in range(steps):
        k = _emu.kart()
        was_reversing = d.reverse_left > 0
        a = d.act(k, t)
        lap_d, _, off = _track.relation(k["location"], k["forward"])
        if d.reverse_left > 0 and not was_reversing:
            stuck.append(round(lap_d / L, 2))
        if prev is not None:
            step = np.linalg.norm(k["location"] - prev[0])
            if step > drv.TELEPORT_DISTANCE:
                falls.append(round(prev[1] / L, 2))
            else:
                travelled += step
        prev = (k["location"], lap_d)
        speeds.append(k["speed"])
        offsets.append(off)
        _emu.advance(GAME_HZ // FPS, [drv.ACTION_KEYS[j] for j in np.flatnonzero(a)])
    # Laps by distance driven: lap_distance itself jumps where the course overlaps itself
    # (e.g. Waluigi Pinball's launch tube), so unwrapping it can't count laps.
    return dict(kind=kind, value=value, lookahead=lookahead, steer_gain=steer_gain, laps=travelled / L, speed=float(np.mean(speeds)),
                off=np.percentile(offsets, [10, 50, 90]).round(2).tolist(), falls=falls, stuck=stuck)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", choices=TRACKS, required=True)
    p.add_argument("--rom", default="roms/mkds.nds")
    p.add_argument("--state", type=Path, help="default roms/<track>_tt.dst")
    p.add_argument("--steps", type=int, default=1300)
    p.add_argument("--offsets", type=float, nargs="+",
                   default=[-1.6, -1.2, -0.9, -0.7, -0.5, -0.3, 0.3, 0.5, 0.7, 0.9, 1.2, 1.6])
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--lookahead", type=float, nargs="+", default=[375.0], help="driver lookaheads to try (Style samples 250-500)")
    p.add_argument("--steer-gain", type=float, nargs="+", default=[2.5], help="steering gains to try (Style samples 1.5-4)")
    p.add_argument("--lanes-only", action="store_true")
    args = p.parse_args()
    state = str(args.state or f"roms/{args.track}_tt.dst")
    n_lanes = len(Track.from_rom(args.rom, args.track).loops)
    runs = [("lane", i) for i in range(n_lanes)] + ([] if args.lanes_only else [("edge", o) for o in args.offsets])
    jobs = [(k, v, state, args.steps, la, g) for la in args.lookahead for g in args.steer_gain for k, v in runs]
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), _init, (args.rom, args.track)) as pool:
        results = pool.map(_run, jobs)
    print(f"{'lookahead':>9} {'gain':>4} {'run':>10} {'laps':>5} {'speed':>5} {'offset p10/50/90':>18}   falls / stuck reversals (at lap fraction)")
    for r in results:
        name = f"lane {r['value']}" if r["kind"] == "lane" else f"edge {r['value']:+.1f}"
        print(f"{r['lookahead']:9.0f} {r['steer_gain']:4.1f} {name:>10} {r['laps']:5.2f} {r['speed']:5.2f} {str(r['off']):>18}   falls {r['falls']}  stuck {r['stuck']}")


if __name__ == "__main__":
    main()
