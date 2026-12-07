"""The playable Mario Kart DS world model, for web.py. The same as TuxKart's Game: the
action layout differs (6 keys, driver.ACTION_KEYS) but race mode, the track_offset
label and up = accelerate line up.

By default every session starts at the same place: parked on the start line with all
three mushrooms, as a Time Trial begins. The context is one second of real frames
recorded from a setup.py savestate when the web player starts (just after the START
banner, nothing pressed), encoded with the VAE; one per character and kart on offer,
which the page's kart picker chooses between. Models trained with kart labels
(game_wms.mkds.karts) are also told the kart every frame, so it survives falls.
With start="anywhere" sessions start like TuxKart's instead, from a random second of
racing from a held-out episode.
"""
from pathlib import Path

import numpy as np
import torch

from game_wms.encode import to_vae_input
from game_wms.mkds.karts import KARTS, kart_of_state
from game_wms.tuxkart.game import N_CONTEXT, Game as _Game

BANNER_STEPS = 15  # the START banner has faded a second after the savestate
_emulator = None   # start_line_frames' emulator


def start_line_frames(states, rom="roms/mkds.nds"):
    """{state path: (N_CONTEXT real frames, (N, 128, 128, 3) uint8, of the kart parked on the
    start line; the last of them at full size, (192, 256, 3), for the kart select screen)}.
    One emulator for all of them, kept for later calls: py-desmume can't make a second one."""
    global _emulator
    from game_wms.mkds.collect import GAME_HZ
    from game_wms.mkds.emulator import Emulator

    if _emulator is None:
        _emulator = Emulator(rom)
    emu = _emulator
    out = {}
    for state in states:
        emu.load_state(state)
        emu.advance(BANNER_STEPS * GAME_HZ // 15)
        frames = []
        for _ in range(N_CONTEXT):
            frames.append(emu.frame())
            emu.advance(GAME_HZ // 15)
        out[state] = np.stack(frames), np.asarray(emu.emu.screenshot().crop((0, 0, 256, 192)))
    return out


def kart_name(state):
    """roms/karts/luigi_2.dst -> "luigi_2"; a track's original savestate is Mario's B Dasher."""
    return kart_of_state(state)


class Game(_Game):
    RUN_DIR = "runs/mkds-base-100k"

    def __init__(self, ckpt=None, data="data/mkds_yoshi_latents", steps=10, guidance=1.0, window=None,
                 start="line", states=(Path("roms/yoshi_falls_tt.dst"),)):
        """states: savestates to start from (start="line"), or {name: savestate} to name them
        (a multi-track player names them "<track>.<kart>"); command("kart:<name>") picks one."""
        self.start_latents = None
        self.line = start == "line"
        if self.line:
            states = states if isinstance(states, dict) else {kart_name(s): s for s in states}
            frames = start_line_frames(list(states.values()))
        super().__init__(ckpt, data, steps, guidance, "anywhere", window)
        if start == "line":
            self.karts, self.portraits = {}, {}
            with torch.no_grad():
                for name, state in states.items():
                    f, self.portraits[name] = frames[state]
                    z = self.vae.encode(to_vae_input(f)).latent_dist.mean.float()
                    self.karts[name] = self.stats.normalize(z.cpu()).cuda()
            self.set_kart(next((k for k in self.karts if k.split(".")[-1] == "mario_1"), next(iter(self.karts))))

    def set_kart(self, name):
        """Start from this kart's start line; a kart-conditioned model is also told who drives."""
        self.kart = name
        self.start_latents = self.karts[name]
        if self.model.kart_embed is not None:
            self.kart_index = torch.tensor([KARTS.index(name.split(".")[-1])], device="cuda")

    def command(self, cmd):
        if cmd.startswith("kart:") and getattr(self, "karts", None) and cmd[5:] in self.karts:
            self.set_kart(cmd[5:])
            self.restart()

    def find_starts(self, data, start):
        # Start-line sessions never use held-out starts, so don't require the val split to have any.
        return np.zeros(0, np.int64) if self.line else super().find_starts(data, start)

    @torch.no_grad()
    def restart(self):
        if self.start_latents is None:
            if self.line:  # still in __init__: the start line's frames come right after
                return None
            image = super().restart()
            if self.model.kart_embed is not None:  # tell the model who drives that held-out second
                k = int(self.val.kart[self.start_frame]) if self.val.kart is not None else KARTS.index("mario_1")
                self.kart_index = torch.tensor([k], device="cuda")
            return image
        self.frames = list(self.start_latents.unbind(0))
        self.keys = [torch.zeros(self.n_keys, device="cuda") for _ in range(N_CONTEXT)]
        return self.decode(self.frames[-1][None])
