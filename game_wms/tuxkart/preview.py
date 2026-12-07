"""Summarize recorded episodes and render them as GIFs with the pressed keys overlaid.

Usage:
    uv run python -m game_wms.tuxkart.preview data/sample/*.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCALE = 3
HUD_HEIGHT = 44
KEY = 18  # arrow key box size in pixels
ON, OFF = (90, 220, 90), (60, 60, 60)


def summarize(path, d, meta):
    a = d["actions"]
    speed = np.linalg.norm(d["velocity"], axis=1)
    print(f"{path.name}: {meta['track']} / {meta['kart']}, {meta['opponents']} opponents, "
          f"{len(a)} frames @ {meta['fps']} fps")
    print(f"  distance {d['distance'][0]:.0f} -> {d['distance'][-1]:.0f} m, "
          f"speed mean {speed.mean():.1f} max {speed.max():.1f} m/s")
    print("  keys held: " + ", ".join(f"{k} {a[:, i].mean():.0%}" for i, k in enumerate(meta["action_keys"])))
    print("  style " + ", ".join(f"{k}={v:.3g}" for k, v in meta["style"].items()))


def render_gif(d, meta, out, seconds):
    n = round(seconds * meta["fps"])
    frames, actions = d["frames"][:n], d["actions"][:n]
    speed = np.linalg.norm(d["velocity"], axis=1)
    keys = meta["action_keys"]
    h, w = frames.shape[1] * SCALE, frames.shape[2] * SCALE
    images = []
    for t, (f, a) in enumerate(zip(frames, actions)):
        pressed = dict(zip(keys, a))
        img = Image.new("RGB", (w, h + HUD_HEIGHT))
        img.paste(Image.fromarray(f).resize((w, h), Image.NEAREST))
        draw = ImageDraw.Draw(img)
        # Inverted-T arrow cluster: up on top, left/down/right below.
        x0, y0 = 6, h + 3
        for name, (cx, cy), glyph in [("up", (1, 0), "^"), ("left", (0, 1), "<"),
                                       ("down", (1, 1), "v"), ("right", (2, 1), ">")]:
            box = [x0 + cx * (KEY + 2), y0 + cy * (KEY + 2), x0 + cx * (KEY + 2) + KEY, y0 + cy * (KEY + 2) + KEY]
            draw.rectangle(box, fill=ON if pressed[name] else OFF)
            draw.text((box[0] + 6, box[1] + 3), glyph, fill=(0, 0, 0) if pressed[name] else (150, 150, 150))
        flags = " ".join(k.upper() for k in ("drift", "nitro", "fire", "rescue") if pressed[k])
        mode = f"  [{meta['modes'][d['mode'][t]]}]" if "mode" in d else ""
        draw.text((x0 + 3 * (KEY + 2) + 8, y0 + 4), f"t={t:4d}  {speed[t]:4.1f} m/s{mode}", fill=(230, 230, 230))
        draw.text((x0 + 3 * (KEY + 2) + 8, y0 + 22), flags, fill=(255, 200, 80))
        images.append(img)
    images[0].save(out, save_all=True, append_images=images[1:], duration=round(1000 / meta["fps"]), loop=0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("episodes", nargs="+", type=Path)
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--gif-seconds", type=float, default=30, help="length of each GIF from the episode start")
    args = p.parse_args()
    for path in args.episodes:
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        summarize(path, d, meta)
        if not args.no_gif:
            out = path.with_suffix(".gif")
            render_gif(d, meta, out, args.gif_seconds)
            print(f"  wrote {out}")


if __name__ == "__main__":
    main()
