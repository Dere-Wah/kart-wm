"""Build deploy/bundle/ from a checkpoint: everything the hosted player needs, and nothing
made with the emulator at serve time (the ROM never leaves this machine).

    uv run python -m deploy.export --ckpt runs/mkds-two-track/ckpt.pt                 # one model, both courses
    uv run python -m deploy.export --model yoshi_falls=runs/mkds-kart/ckpt.pt \
                                   --model moo_moo_farm=runs/mkds-farm-kart/ckpt.pt     # a model per course

bundle/
  models/<n>/    one per checkpoint:
    weights.pt   the EMA weights in bf16 (no optimizer state) and the model's shape
    stats.json   the latent normalization the model was trained with
    starts.pt    {"<track>.<kart>": (15, 16, 16, 16) latents, normalized as this model's}: one
                 second parked on the start line, the context every session begins from
  meta.json      tracks (each with its model), karts and character names (also
                 site/assets/meta.json, for the page)
  vae/           the FLUX.1-schnell VAE (decoder used; ~160 MB)
site/assets/     portraits (kart select), dream previews (mp4, made by the model)
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from game_wms.encode import VAE_ID
from game_wms.mkds.game import Game
from game_wms.mkds.karts import KARTS
from game_wms.mkds.web import CHARACTERS, FACE_BOX, TRACK_DEFAULTS

DEPLOY = Path(__file__).parent
# A short scripted drive from the start line for each course's preview: (frames, held keys)
# in the order up down left right drift item.
PREVIEW = [(20, [1, 0, 0, 0, 0, 0]), (14, [1, 0, 0, 1, 0, 0]), (26, [1, 0, 0, 0, 0, 0]),
           (14, [1, 0, 1, 0, 0, 0]), (26, [1, 0, 0, 0, 0, 0]), (10, [1, 0, 0, 1, 0, 0]), (20, [1, 0, 0, 0, 0, 0])]


def mp4(frames, path, fps=15):
    """(T, H, W, 3) uint8 -> H.264 mp4 that every browser plays inline."""
    import imageio_ffmpeg
    h, w = frames.shape[1:3]
    p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                          "-crf", "20", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    p.communicate(frames.tobytes())
    assert p.returncode == 0, path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/mkds-two-track/ckpt.pt", help="the model for every course in --tracks")
    p.add_argument("--tracks", nargs="+", default=["yoshi_falls", "moo_moo_farm"])
    p.add_argument("--model", action="append", metavar="TRACK=CKPT",
                   help="a course and its own model (repeatable); replaces --ckpt and --tracks")
    p.add_argument("--mario-only", action="store_true",
                   help="start every course with Mario's own kart only (roms/<track>_tt.dst), for models without kart conditioning")
    p.add_argument("--steps", type=int, default=5, help="denoising steps per preview frame (as modal_app.SAMPLE_STEPS)")
    p.add_argument("--out", type=Path, default=DEPLOY / "bundle")
    p.add_argument("--site", type=Path, default=DEPLOY / "site" / "assets")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for d in ("portraits", "previews"):
        (args.site / d).mkdir(parents=True, exist_ok=True)

    models = dict(m.split("=", 1) for m in args.model) if args.model else {t: args.ckpt for t in args.tracks}
    args.tracks = list(models)
    shutil.rmtree(args.out / "models", ignore_errors=True)
    for old in ("weights.pt", "stats.json", "starts.pt"):  # the one-model layout's files
        (args.out / old).unlink(missing_ok=True)
    from game_wms.mkds.game import kart_name
    states, model_of, step_of = {}, {}, {}
    for n, ckpt in enumerate(dict.fromkeys(models.values())):
        out = args.out / "models" / str(n)
        out.mkdir(parents=True)
        tracks = [t for t in models if models[t] == ckpt]
        # Weights: the EMA copy only, in bf16 (the player runs under bf16 autocast anyway).
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        shape = {k: ck["args"][k] for k in ("preset", "clip_len", "latent_size", "n_actions")}
        shape["n_karts"] = ck["args"].get("n_karts") or 0  # older checkpoints predate kart conditioning
        torch.save({"ema": {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in ck["ema"].items()},
                    "shape": shape, "step": ck["step"]}, out / "weights.pt")
        stats = ck["args"].get("stats") or str(Path(ck["args"]["data"]) / "stats.json")
        shutil.copy(stats, out / "stats.json")
        print(f"{ckpt} for {', '.join(tracks)}: step {ck['step']}, {(out / 'weights.pt').stat().st_size / 1e6:.0f} MB")
        del ck

        # Start lines: the emulator runs here, once; the bundle only carries the encoded result.
        mine = {}
        for t in tracks:
            model_of[t] = str(n)
            karts = [] if args.mario_only else sorted(Path(TRACK_DEFAULTS[t]["karts"]).glob("*.dst"))
            for st in [Path(f"roms/{t}_tt.dst"), *karts]:
                mine.setdefault(f"{t}.{kart_name(st)}", st)
        states.update(mine)
        game = Game(ckpt, TRACK_DEFAULTS[tracks[0]]["data"], steps=args.steps, states=mine)
        torch.save({k: v.to(torch.float16).cpu() for k, v in game.karts.items()}, out / "starts.pt")
        for name, img in game.portraits.items():
            Image.fromarray(img).save(args.site / "portraits" / f"{name}.jpg", quality=90)
            Image.fromarray(img).crop(FACE_BOX).resize((176, 176), Image.NEAREST).save(args.site / "portraits" / f"{name}-face.png")

        # Previews: the model dreaming a drive from each start line, at the page's 4:3.
        for t in tracks:
            step_of[t] = game.ckpt_step
            game.set_kart(f"{t}.mario_1")
            frames = [game.restart()]
            torch.manual_seed(0)
            for k, keys in PREVIEW:
                frames += [game.step(keys) for _ in range(k)]
            frames = np.stack([np.asarray(Image.fromarray(f).resize((320, 240), Image.BILINEAR)) for f in frames])
            mp4(frames, args.site / "previews" / f"{t}.mp4")
            Image.fromarray(frames[len(frames) // 2]).save(args.site / "previews" / f"{t}.jpg", quality=88)
        del game
        torch.cuda.empty_cache()

    tracks = []
    for t in args.tracks:
        # No game music on the site (it's Nintendo's): the page plays none.
        tracks.append({"id": t, "name": t.replace("_", " ").title(), "model": model_of[t], "step": step_of[t],
                       "karts": sorted({k.split(".")[1] for k in states if k.startswith(t + ".")})})
    # karts: the model's kart-embedding order (karts.KARTS); the page reads the same file.
    meta = json.dumps({"tracks": tracks, "characters": CHARACTERS, "karts": KARTS, "step": max(step_of.values())}, indent=1)
    (args.out / "meta.json").write_text(meta)
    (args.site / "meta.json").write_text(meta)

    # The VAE, from the local Hugging Face cache, so the container never downloads it.
    from huggingface_hub import snapshot_download
    vae = Path(snapshot_download(VAE_ID, allow_patterns=["vae/*"])) / "vae"
    shutil.rmtree(args.out / "vae", ignore_errors=True)  # the cache's files are read-only, so replace, don't overwrite
    shutil.copytree(vae, args.out / "vae")  # follows the cache's symlinks
    print("bundle:", sorted(f.name for f in args.out.iterdir()), "site assets:", sum(1 for _ in args.site.rglob("*.*")))


if __name__ == "__main__":
    main()
