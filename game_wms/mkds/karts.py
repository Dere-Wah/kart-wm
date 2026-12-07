"""Which kart each frame of an encoded MKDS dataset shows, for kart conditioning.

    uv run python -m game_wms.mkds.karts data/mkds_yoshi_latents data/mkds_ft_latents

The model only sees the last second of frames, so after a fall (water, Lakitu, a fade)
nothing on screen says who was driving, and it redraws the kart it saw most: Mario.
Telling it the kart, like the keys, fixes that. This writes, next to encode.py's
arrays, {train,val}/kart.npy (one index into KARTS per frame) and karts.json (KARTS),
from each episode's meta.
"""
import argparse
import json
from pathlib import Path

import numpy as np

# Every character's own kart (1) and Standard kart (2), as setup.py names them.
KARTS = tuple(f"{c}_{n}" for c in ("mario", "luigi", "peach", "yoshi", "toad", "dk", "wario", "bowser") for n in (1, 2))


def kart_of_state(state):
    """roms/karts/luigi_2.dst -> "luigi_2"; setup.py's default savestate for a track
    (roms/<track>_tt.dst) is Mario's B Dasher."""
    return "mario_1" if Path(state).stem.endswith("_tt") else Path(state).stem


def kart_of(meta):
    """meta["kart"] is "bowser_1" etc., or "mario/b_dasher" in data from the original savestate."""
    k = meta["kart"]
    return "mario_1" if k == "mario/b_dasher" else k


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("latents", type=Path, nargs="+", help="encode.py output directories")
    for root in p.parse_args().latents:
        split = json.loads((root / "split.json").read_text())
        for name in ("train", "val"):
            start = np.load(root / name / "episode_start.npy")
            kart = np.empty(start[-1], np.int8)
            for e, path in enumerate(split[name]):
                kart[start[e]:start[e + 1]] = KARTS.index(kart_of(json.loads(str(np.load(path)["meta"]))))
            np.save(root / name / "kart.npy", kart)
            counts = np.bincount(kart, minlength=len(KARTS))
            print(f"{root}/{name}: " + ", ".join(f"{k} {c / len(kart):.0%}" for k, c in zip(KARTS, counts) if c))
        (root / "karts.json").write_text(json.dumps(KARTS))


if __name__ == "__main__":
    main()
