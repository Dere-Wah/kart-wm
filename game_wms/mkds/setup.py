"""Make the Time Trial savestate that every episode starts from.

Boots the ROM and goes through the menus with timed key presses: Single Player ->
Time Trials -> Mario -> B Dasher -> Mushroom Cup -> Yoshi Falls -> OK (or another
track.TRACKS cup and track with --track), then waits for
the countdown to finish and saves the state just as the race starts. Checks that the
kart is on the start line (track.py's KTPS) and writes a contact sheet of the menu
screens to roms/mkds_setup.png either way, to see where it went wrong if it did.

    uv run python -m game_wms.mkds.setup     # -> roms/yoshi_falls_tt.dst
    uv run python -m game_wms.mkds.setup --track moo_moo_farm --out roms/moo_moo_farm_tt.dst

DeSmuME keeps the game's save memory in ~/.config/desmume/mkds.dsv. Without it (first
boot) the game asks a few setup questions first; FIRST_BOOT answers them.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from game_wms.mkds.emulator import Emulator
from game_wms.mkds.track import TRACKS, Track

BOOT_FRAMES = 600
# (DS buttons, frames held, frames to wait after). "touch x y" taps the bottom screen.
# Screens ignore input while they fade in, hence the long waits.
MENU = [
    ("A", 6, 150),             # title screen -> main menu
    ("DOWN", 6, 90),
    ("A", 6, 150),             # -> single player modes
    ("A", 6, 150),             # Time Trials
    ("A", 6, 150, "character"),  # character (Mario unless --character)
    ("A", 6, 180, "kart"),     # kart (their own, B Dasher for Mario; --kart 2 = Standard)
    ("A", 6, 180, "cup"),      # Mushroom Cup (or --track's) -> its track list
    ("track",),                # down to Yoshi Falls (or --track)
    ("A", 6, 240),             # Yoshi Falls
    ("touch 128 71", 6, 440),  # OK on the touch screen, then the intro flyover and countdown
]
# Without a save (first boot) the game asks about the nickname, showing it in races and a
# custom emblem before the main menu; A through those, then pick Time Trials by hand.
FIRST_BOOT = [
    ("A", 6, 150),             # title screen
    ("A", 6, 150),             # nickname "DeSmuME" is OK
    ("A", 6, 150),             # show it during races
    ("A", 6, 150),             # emblem prompt -> main menu
    ("A", 6, 150),             # Single Player
    ("DOWN", 6, 90),           # Grand Prix -> Time Trials
    ("A", 6, 150),             # Time Trials
    ("A", 6, 150),
    ("A", 6, 180, "character"),  # character (Mario unless --character)
    ("A", 6, 180, "kart"),     # kart (their own, B Dasher for Mario; --kart 2 = Standard)
    ("A", 6, 150, "cup"),      # Mushroom Cup -> its track list (Figure-8 Circuit)
    ("track",),                # Yoshi Falls
    ("A", 6, 240),
    ("touch 128 71", 6, 440),
]

# D-pad presses on the character screen, from Mario (the cursor's starting place). The
# grid: Mario Luigi Peach / Yoshi Toad / Donkey Kong Wario Bowser. Every character has
# two karts in a fresh save (kart 2 is one RIGHT on the kart screen).
CHARACTERS = {
    "mario": [], "luigi": ["RIGHT"], "peach": ["RIGHT", "RIGHT"], "toad": ["RIGHT", "RIGHT", "DOWN"],
    "yoshi": ["RIGHT", "RIGHT", "DOWN", "LEFT"], "dk": ["RIGHT", "RIGHT", "DOWN", "LEFT", "DOWN"],
    "wario": ["RIGHT", "RIGHT", "DOWN", "LEFT", "DOWN", "RIGHT"],
    "bowser": ["RIGHT", "RIGHT", "DOWN", "LEFT", "DOWN", "RIGHT", "RIGHT"],
}


def with_choice(menu, character, kart, track="yoshi_falls"):
    """menu with D-pad moves inserted before the character, kart and cup confirmations,
    and the track's moves in the cup's track list."""
    out = []
    for step in menu:
        if step == ("track",):
            out += [(k, 6, 90) for k in TRACKS[track]["track"]]
            continue
        if step[3:] == ("character",):
            out += [(k, 6, 40) for k in CHARACTERS[character]]
        elif step[3:] == ("kart",):
            out += [("RIGHT", 6, 60)] * (kart - 1)
        elif step[3:] == ("cup",):
            out += [(k, 6, 90) for k in TRACKS[track]["cup"]]
        out.append(step[:3])
    return out


def save_file():
    """Where DeSmuME keeps the game's save memory."""
    import os

    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "desmume" / "mkds.dsv"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rom", type=Path, default=Path("roms/mkds.nds"))
    p.add_argument("--character", choices=CHARACTERS, default="mario")
    p.add_argument("--kart", type=int, choices=[1, 2], default=1, help="1 = the character's own kart (B Dasher for Mario), 2 = their Standard kart")
    p.add_argument("--track", choices=TRACKS, default="yoshi_falls")
    p.add_argument("--out", type=Path, default=Path("roms/yoshi_falls_tt.dst"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    menu = with_choice(MENU if save_file().exists() else FIRST_BOOT, args.character, args.kart, args.track)
    emu = Emulator(args.rom)
    emu.press(BOOT_FRAMES)
    shots = []
    for keys, held, wait in menu:
        if keys.startswith("touch"):
            _, x, y = keys.split()
            emu.emu.input.touch_set_pos(int(x), int(y))
            emu.press(held)
            emu.emu.input.touch_release()
        else:
            emu.press(held, ["KEY_" + k for k in keys.split()])
        emu.press(wait)
        shots.append(emu.emu.screenshot())
    sheet = Image.new("RGB", (256 * len(shots), 384))
    for i, im in enumerate(shots):
        sheet.paste(im, (256 * i, 0))
    sheet.save(args.out.with_name("mkds_setup.png"))

    start = Track.from_rom(args.rom, args.track).start
    loc = emu.kart()["location"]
    if np.linalg.norm(loc[[0, 2]] - start[[0, 2]]) > 50:
        raise SystemExit(f"kart at {loc.round()}, not on the {args.track} start line {start.round()}; "
                         f"see {args.out.with_name('mkds_setup.png')}")
    emu.save_state(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
