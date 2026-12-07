"""Play the Mario Kart DS world model in a browser (any device on your network or tailnet).

    uv run python -m game_wms.mkds.web                     # newest checkpoint, http://127.0.0.1:8767
    uv run python -m game_wms.mkds.web --host 127.0.0.1 $(tailscale ip -4)
    uv run python -m game_wms.mkds.web --track moo_moo_farm --ckpt runs/mkds-farm-kart/ckpt.pt   # :8768
    uv run python -m game_wms.mkds.web --tracks yoshi_falls moo_moo_farm --ckpt runs/mkds-two-track/ckpt.pt   # :8769
    uv run python -m game_wms.mkds.web --track waluigi_pinball --ckpt runs/mkds-pinball-base-100k/ckpt.pt   # :8770
    uv run python -m game_wms.mkds.web --track delfino_square --ckpt runs/mkds-delfino-base-100k/ckpt.pt    # :8771

TuxKart's server (game_wms.tuxkart.web) with its own page, web.html. Arrows drive
(up = A, accelerate; down = B, brake and reverse), space drifts (R), X uses an item (L).
M toggles the music, if the track has some. With --tracks, one model drives several
tracks and the page first offers a course select.
Sessions start parked on the start line with three mushrooms (--start).
Frames are the DS's 4:3 top screen, squeezed square for the model and stretched back here.
"""
import argparse
import io
import json
from pathlib import Path

from aiohttp import web
from PIL import Image

from game_wms.mkds.game import Game
from game_wms.mkds.track import TRACKS
from game_wms.tuxkart.web import Server


CHARACTERS = {"mario": "Mario", "luigi": "Luigi", "peach": "Peach", "yoshi": "Yoshi", "toad": "Toad",
              "dk": "Donkey Kong", "wario": "Wario", "bowser": "Bowser"}
FACE_BOX = (84, 92, 172, 180)  # in the 256x192 top screen: the kart and driver on the grid
GRID = (("mario", "luigi", "peach"), ("yoshi", "toad"), ("dk", "wario", "bowser"))  # as on the DS
# Per track: the encoded dataset, the folder of setup.py savestates for the kart picker
# (beside roms/<track>_tt.dst), and the port.
TRACK_DEFAULTS = {
    "yoshi_falls": dict(data="data/mkds_yoshi_latents", karts="roms/karts", port=8767),
    "moo_moo_farm": dict(data="data/mkds_farm_latents", karts="roms/karts_moo_moo_farm", port=8768),
    "waluigi_pinball": dict(data="data/mkds_pinball_latents", karts="roms/karts_waluigi_pinball", port=8770),
    "delfino_square": dict(data="data/mkds_delfino_latents", karts="roms/karts_delfino_square", port=8771),
}

# The page (web.html) is a dual-screen handheld drawn in CSS, in the style of the DS
# menus (scrolling blue checks, chunky yellow titles). Before racing, the top screen shows
# the chosen kart and the touch screen a 3-2-3 character grid, then one of their two karts
# with left/right, as in the game; the pictures are each kart's start-line frame from its
# savestate (/portrait/<kart>.jpg). Racing, the top screen is the game and the touch
# screen the settings; the drawn D-pad, A, B, L and R press down with the keys, and are
# the controls on a phone. The game only connects (and the GPU only works) once a kart
# is chosen; Esc goes back to the select screen.
PAGE = (Path(__file__).parent / "web.html").read_text()


def page(karts, tracks):
    """The page for the karts on offer (ids like "luigi_2", or "yoshi_falls.luigi_2" with
    several tracks) on these tracks ([{"id", "name", "prefix", "music"}]). The tiles' pictures
    are the first track's; the page swaps them when another track is chosen."""
    kart = lambda c, n: f"{tracks[0]['prefix']}{c}_{n}"
    grid = [[c for c in row if any(k.split(".")[-1] in (f"{c}_1", f"{c}_2") for k in karts)] for row in GRID]
    grid = [row for row in grid if row]
    tiles = "".join('<div class="grow">' + "".join(
        f'<button class="tile" data-c="{c}" aria-label="{CHARACTERS[c]}" '
        f'style="background-image:url(portrait/{kart(c, 1 if kart(c, 1) in karts else 2)}-face.png)"></button>' for c in row)
        + "</div>" for row in grid)
    track_tiles = "".join(f'<button class="tile course" data-t="{i}" aria-label="{t["name"]}" '
                          f'style="background-image:url(portrait/{t["prefix"]}mario_1.jpg)"></button>' for i, t in enumerate(tracks))
    return (PAGE.replace("KARTS_JSON", json.dumps({k: True for k in karts})).replace("GRID_JSON", json.dumps(grid))
            .replace("NAMES_JSON", json.dumps(CHARACTERS)).replace("TRACKS_JSON", json.dumps(tracks))
            .replace("GRID_HTML", tiles).replace("COURSE_HTML", track_tiles))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", help="checkpoint (default: newest in runs/mkds-base-100k)")
    p.add_argument("--track", choices=TRACKS, default="yoshi_falls", help="sets the defaults of --data, --karts, --music and --port")
    p.add_argument("--tracks", choices=TRACKS, nargs="+",
                   help="several tracks for one model trained on them all, with a course select (default port 8769)")
    p.add_argument("--data")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--start", choices=["line", "anywhere"], default="line",
                   help="where sessions begin: parked on the start line with three mushrooms (from the "
                        "savestate), or a random second of racing from a held-out episode")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--window", type=int, default=None,
                   help="frames the model sees, new one included (16 = 1s); default: its training clip length")
    p.add_argument("--host", nargs="+", default=["127.0.0.1"],
                   help="addresses to listen on; add the machine's Tailscale IP (tailscale ip -4) for your tailnet")
    p.add_argument("--port", type=int, help="8765 is TuxKart, 8767 Yoshi Falls, 8768 Moo Moo Farm, 8769 several, 8770 Waluigi Pinball")
    # Every 4th of the DS's 60 frames per second is kept, so 15 fps is real speed.
    p.add_argument("--fps", type=float, default=15, help="frame-rate cap; 15 = real game speed")
    p.add_argument("--karts", type=Path, nargs="+",
                   help="savestates the kart picker offers (setup.py; default roms/<track>_tt.dst and the track's "
                        "kart folder); roms/karts/mario_1.dst duplicates the first")
    p.add_argument("--music", type=Path,
                   help="looped on the page if it exists (M toggles it; default roms/<track>_music.m4a); roms/ is not committed")
    args = p.parse_args()
    multi = bool(args.tracks)
    tracks = args.tracks or [args.track]
    defaults = TRACK_DEFAULTS[tracks[0]]
    args.data = args.data or defaults["data"]  # with --tracks, held-out starts (--start anywhere) come from the first
    args.port = args.port or (8769 if multi else defaults["port"])

    from game_wms.mkds.game import kart_name

    # Kart savestates per track, named "<track>.<kart>" with several tracks (so the same kart
    # can start on each) and just "<kart>" with one, as before.
    states, track_info, music = {}, [], {}
    for t in tracks:
        prefix = f"{t}." if multi else ""
        karts = (args.karts if args.karts and not multi else
                 [Path(f"roms/{t}_tt.dst"), *sorted(Path(TRACK_DEFAULTS[t]["karts"]).glob("*.dst"))])
        named = {kart_name(s): s for s in karts if s.exists()}  # one per kart name
        for k in sorted(named, key=lambda k: (list(CHARACTERS).index(k.split("_")[0]) if k.split("_")[0] in CHARACTERS else 99, k)):
            states[prefix + k] = named[k]
        song = (args.music if args.music and not multi else None) or Path(f"roms/{t}_music.m4a")
        if song.exists():
            music[t] = song
        track_info.append({"id": t, "name": t.replace("_", " ").title(), "prefix": prefix, "music": t in music})
    game = Game(args.ckpt, args.data, args.steps, args.guidance, args.window, args.start, states)
    print(f"checkpoint step {game.ckpt_step}, starting from " +
          ("the start line" if args.start == "line" else f"{len(game.starts):,} possible points"), flush=True)
    app = web.Application()
    server = Server(game, args.fps, page(list(getattr(game, "karts", {})), track_info))
    portraits = {}
    for name, img in getattr(game, "portraits", {}).items():
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=90)
        portraits[f"{name}.jpg"] = buf.getvalue()
        # The driver from behind, for the character grid: the kart sits low in the middle.
        buf = io.BytesIO()
        Image.fromarray(img).crop(FACE_BOX).resize((176, 176), Image.NEAREST).save(buf, format="PNG")
        portraits[f"{name}-face.png"] = buf.getvalue()

    async def portrait(request):
        data = portraits.get(request.match_info["name"])
        return (web.Response(body=data, content_type="image/png" if request.match_info["name"].endswith(".png") else "image/jpeg")
            if data else web.HTTPNotFound())

    app.router.add_get("/", server.page)
    app.router.add_get("/portrait/{name}", portrait)
    app.router.add_get("/ws", server.socket)
    async def song(request):
        f = music.get(request.match_info["track"])
        return web.FileResponse(f, headers={"Content-Type": "audio/mp4"}) if f else web.HTTPNotFound()

    app.router.add_get("/music/{track}.m4a", song)
    web.run_app(app, host=args.host, port=args.port, print=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
