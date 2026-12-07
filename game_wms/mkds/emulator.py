"""Mario Kart DS in DeSmuME (py-desmume), stepped headless from Python.

One emulator per process: py-desmume wraps a single global DeSmuME instance.
cycle() runs one 60 Hz game frame. The top screen (256x192, the 3D view with the
HUD) is the observation; the bottom screen (map, timer) is ignored.

The kart is read straight from RAM (USA ROM, AMCE):
    0x0217ACF8         pointer to the player kart
    kart + 0x50/54/58  forward unit vector, fx32 (/4096)
    kart + 0x80/84/88  position x, y, z, fx32, y up
    kart + 0x2A8       speed along the kart's heading, fx32 (game units per frame)

Time Trial ends after 3 laps, after which the game drives the kart itself. LAP_BYTES
are the lap counters (found by diffing RAM across laps); once the kart starts lap 2,
hold_lap() winds them all back one lap, so the race never finishes and the HUD keeps
showing LAP 1/3. Two of them are found through the race status pointer, which moves
with the character chosen; the fixed ones work on Yoshi Falls and Moo Moo Farm alike
(checked over five laps from each track's setup.py savestate).
"""
import os

from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

KART_PTR = 0x0217ACF8
RACE_PTR = 0x021755FC  # pointer to the race status, which moves with the character chosen
LAP_COUNT = 0x38       # race status + this: 0 before first crossing the line, then 1, 2, ...
RACE_LAP_BYTES = (0x38, 0x4E)  # race status offsets that count laps
LAP_BYTES = (0x0217B85C, 0x0217C809)  # fixed addresses that count laps (one drives the HUD)
GAME_HZ = 60

# Keys as DeSmuME names them, per dataset action key (driver.ACTION_KEYS).
BUTTONS = {"up": "KEY_A", "down": "KEY_B", "left": "KEY_LEFT", "right": "KEY_RIGHT",
           "drift": "KEY_R", "item": "KEY_L"}


def limit_threads(n):
    """Make emulators started from now on in child processes (multiprocessing spawn) use n
    threads for 3D rendering instead of one per CPU. DeSmuME sizes that pool from
    sysconf(), so this preloads cores.c, compiled to build/ on first use, which reports n
    CPUs. With 32 workers on a 32-thread CPU, n=1 records 1.33x faster than the default
    (and than n=2, or 48 workers)."""
    import subprocess

    lib = Path(__file__).resolve().parents[2] / "build" / "libcores.so"
    if not lib.exists():
        lib.parent.mkdir(exist_ok=True)
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(lib), str(Path(__file__).with_name("cores.c")), "-ldl"],
                       check=True)
    os.environ["LD_PRELOAD"] = " ".join(filter(None, [os.environ.get("LD_PRELOAD"), str(lib)]))
    os.environ["DESMUME_CORES"] = str(n)


class Emulator:
    def __init__(self, rom="roms/mkds.nds"):
        from desmume.controls import Keys, keymask
        from desmume.emulator import DeSmuME

        self.emu = DeSmuME()
        self.emu.open(str(rom))
        self.emu.volume_set(0)
        self.masks = {name: keymask(getattr(Keys, name)) for name in dir(Keys) if name.startswith("KEY_")}
        self.s, self.u = self.emu.memory.signed, self.emu.memory.unsigned

    def load_state(self, path):
        self.emu.savestate.load_file(str(path))

    def save_state(self, path):
        self.emu.savestate.save_file(str(path))

    def advance(self, frames, keys=()):
        """In a race: hold `keys` (dataset key names, BUTTONS) for `frames` game frames."""
        self.press(frames, [BUTTONS[k] for k in keys])
        self.hold_lap()

    def press(self, frames, buttons=()):
        """Hold DS `buttons` (e.g. "KEY_A") for `frames` game frames."""
        self.emu.input.keypad_update(0)
        for b in buttons:
            self.emu.input.keypad_add_key(self.masks[b])
        for _ in range(frames):
            self.emu.cycle(with_joystick=False)

    def hold_lap(self):
        race = self.u.read_long(RACE_PTR)
        if self.u.read_byte(race + LAP_COUNT) >= 2:
            for a in (*LAP_BYTES, *(race + o for o in RACE_LAP_BYTES)):
                self.emu.memory.write_byte(a, self.u.read_byte(a) - 1)

    def frame(self, res=128):
        """Top screen as (res, res, 3) uint8, squeezed from 4:3 to square."""
        top = self.emu.screenshot().crop((0, 0, 256, 192))
        return np.asarray(top.resize((res, res), Image.BILINEAR))

    def kart(self):
        """dict(location (3,), forward (3,), speed) for the player kart."""
        p = self.u.read_long(KART_PTR)
        r = self.s.read_long
        return dict(location=np.array([r(p + 0x80), r(p + 0x84), r(p + 0x88)], np.float32) / 4096,
                    forward=np.array([r(p + 0x50), r(p + 0x54), r(p + 0x58)], np.float32) / 4096,
                    speed=r(p + 0x2A8) / 4096)

    def close(self):
        self.emu.destroy()
