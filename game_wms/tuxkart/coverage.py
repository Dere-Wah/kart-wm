"""Report how well a dataset covers the track: modes, directions, off-track time,
impacts, lap position, and a top-down map of where the kart went.

Usage:
    uv run python -m game_wms.tuxkart.coverage data/lighthouse            # writes data/lighthouse/coverage.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODE_COLORS = {
    "race": (70, 140, 255), "wrong_way": (255, 150, 40), "wander": (80, 210, 90),
    "edge": (240, 60, 60), "idle": (190, 110, 255),
}
MAP_SIZE = 1000
IMPACT_DROP = 6.0  # m/s lost within IMPACT_FRAMES counts as hitting something
IMPACT_FRAMES = 2


def load(paths):
    keys = ("location", "velocity", "actions", "lap_distance", "mode", "track_angle", "track_offset")
    eps = []
    for p in paths:
        d = np.load(p)
        if "mode" not in d:
            raise SystemExit(f"{p} predates mode labels; re-record it")
        eps.append({k: d[k] for k in keys} | {"meta": json.loads(str(d["meta"]))})
    return eps


def impacts(speed):
    drop = speed[:-IMPACT_FRAMES] - speed[IMPACT_FRAMES:]
    hit = drop > IMPACT_DROP
    return int(np.sum(hit[1:] & ~hit[:-1]))  # count onsets, not every frame of a crash


def stationary(e, frames=20, metres=1.5):
    """Frames where the kart moved less than `metres` over the last `frames` steps,
    outside idle mode: stuck against something rather than deliberately stopped."""
    loc = e["location"]
    moved = np.linalg.norm(loc[frames:] - loc[:-frames], axis=1)
    idle = e["meta"]["modes"].index("idle")
    return int(np.sum((moved < metres) & (e["mode"][frames:] != idle)))


def report(eps):
    meta = eps[0]["meta"]
    modes, keys, fps, length = meta["modes"], meta["action_keys"], meta["fps"], meta["track_length"]
    cat = {k: np.concatenate([e[k] for e in eps]) for k in eps[0] if k != "meta"}
    n = len(cat["mode"])
    speed = np.linalg.norm(cat["velocity"], axis=1)
    angle = np.abs(cat["track_angle"])
    offset = np.abs(cat["track_offset"])
    hits = sum(impacts(np.linalg.norm(e["velocity"], axis=1)) for e in eps)
    hours = n / fps / 3600

    print(f"{len(eps)} episodes, {n} frames, {hours:.2f} h")
    print("mode:      " + "  ".join(f"{m} {np.mean(cat['mode'] == i):.1%}" for i, m in enumerate(modes)))
    print(f"direction: forward {np.mean(angle < np.pi / 4):.1%}  "
          f"sideways {np.mean((angle >= np.pi / 4) & (angle < 3 * np.pi / 4)):.1%}  "
          f"backward {np.mean(angle >= 3 * np.pi / 4):.1%}")
    print(f"position:  on track {np.mean(offset <= 1):.1%}  off track {np.mean((offset > 1) & (offset <= 2)):.1%}  "
          f"far off (>2 half-widths) {np.mean(offset > 2):.1%}")
    print(f"speed:     <3 m/s {np.mean(speed < 3):.1%}  3-15 {np.mean((speed >= 3) & (speed < 15)):.1%}  "
          f">=15 {np.mean(speed >= 15):.1%}")
    print(f"impacts:   {hits} ({hits / max(hours, 1e-9):.0f}/h), rescues {int(cat['actions'][:, keys.index('rescue')].sum())}, "
          f"stationary outside idle {sum(stationary(e) for e in eps) / n:.1%}")
    print("keys held: " + "  ".join(f"{k} {cat['actions'][:, i].mean():.1%}" for i, k in enumerate(keys)))

    fwd, back = angle < np.pi / 2, angle >= np.pi / 2
    lap = cat["lap_distance"] % length
    bins = np.linspace(0, length, 21)
    cf, _ = np.histogram(lap[fwd], bins)
    cb, _ = np.histogram(lap[back], bins)
    scale = 50 / max(cf.max(), cb.max(), 1)
    print("\nlap position (# facing forward, = facing backward):")
    for lo, f, b in zip(bins, cf, cb):
        bar = "#" * round(f * scale) + "=" * round(b * scale)
        print(f"  {lo:5.0f} m  {bar:100s} {f / n:5.1%} {b / n:5.1%}")
    return cat


def draw_map(cat, track, modes, out, stride=3):
    nodes = track["path_nodes"]
    pts = cat["location"][::stride][:, [0, 2]]
    xy = np.concatenate([pts, nodes[:, :, [0, 2]].reshape(-1, 2)])
    lo, hi = xy.min(0) - 10, xy.max(0) + 10
    scale = (MAP_SIZE - 20) / (hi - lo).max()

    def px(p):
        return (10 + (p[..., 0] - lo[0]) * scale, MAP_SIZE - 10 - (p[..., 1] - lo[1]) * scale)

    img = Image.new("RGB", (MAP_SIZE, MAP_SIZE), (18, 18, 22))
    draw = ImageDraw.Draw(img)
    for (a, b), w in zip(nodes, track["path_width"][:, 0]):
        t = b[[0, 2]] - a[[0, 2]]
        side = np.array([t[1], -t[0]]) / (np.linalg.norm(t) + 1e-6) * w / 2
        quad = np.array([a[[0, 2]] + side, b[[0, 2]] + side, b[[0, 2]] - side, a[[0, 2]] - side])
        x, y = px(quad)
        draw.polygon(list(zip(x, y)), fill=(55, 55, 62))
    x, y = px(pts)
    for xi, yi, m in zip(x, y, cat["mode"][::stride]):
        draw.point((xi, yi), fill=MODE_COLORS[modes[m]])
    for i, m in enumerate(modes):
        draw.rectangle([12, 12 + 18 * i, 24, 24 + 18 * i], fill=MODE_COLORS[m])
        draw.text((30, 12 + 18 * i), m, fill=(230, 230, 230))
    img.save(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, help="directory of episodes")
    p.add_argument("--map", type=Path, help="output PNG (default: <data>/coverage.png)")
    args = p.parse_args()
    paths = sorted(p for p in args.data.glob("ep_*.npz") if ".tmp" not in p.name)
    if not paths:
        raise SystemExit(f"no episodes in {args.data}")
    eps = load(paths)
    cat = report(eps)
    meta = eps[0]["meta"]
    track_file = args.data / f"track_{meta['track']}.npz"
    if track_file.exists():
        out = args.map or args.data / "coverage.png"
        draw_map(cat, np.load(track_file), meta["modes"], out)
        print(f"\nmap: {out}")


if __name__ == "__main__":
    main()
