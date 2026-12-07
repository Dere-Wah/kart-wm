"""A results table: the deployed model at its denoising steps, the same model
at 10 (training's default), a single-course model when the deployed one drives several,
and the repeat-the-last-frame baseline, all on the same held-out drives.

    uv run python -m deploy.results --ckpt runs/mkds-kart/ckpt.pt --tracks yoshi_falls --steps 5
    # prints the table and writes site/assets/results.json

Like train.py's rollout PSNR, but over 32 drives per course instead of 4: the model gets 4
real frames, then generates 30 with the keys the bot pressed, and each generated frame is
compared with the real one (both decoded by the VAE) 1, 5, 15 and 30 frames in. Each model
is fed latents normalized its own way.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from game_wms.data import ClipDataset, LatentStats
from game_wms.encode import from_vae_output, load_vae
from game_wms.model import build_model
from game_wms.sample import generate

SITE = Path(__file__).parent / "site" / "index.html"
# Per course: name, held-out data, its single-course model.
COURSES = {"yoshi_falls": ("Yoshi Falls", "data/mkds_yoshi_latents", "runs/mkds-kart/ckpt.pt"),
           "moo_moo_farm": ("Moo Moo Farm", "data/mkds_farm_latents", "runs/mkds-farm-kart/ckpt.pt"),
           "waluigi_pinball": ("Waluigi Pinball", "data/mkds_pinball_latents", "runs/mkds-pinball-base-100k/ckpt.pt"),
           "delfino_square": ("Delfino Square", "data/mkds_delfino_latents", "runs/mkds-delfino-base-100k/ckpt.pt")}
N_CLIPS, N_CTX, N_GEN, AHEAD = 32, 4, 30, (1, 5, 15, 30)


def psnr(a, b):
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    return float((10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-8))).mean())


def load(path):
    ck = torch.load(path, map_location="cuda", weights_only=True)
    a = ck["args"]
    model = build_model(a["preset"], max_frames=a["clip_len"], latent_size=a["latent_size"], n_actions=a["n_actions"],
                        n_karts=int(a.get("n_karts") or 0)).cuda().eval()  # older checkpoints have none
    model.load_state_dict(ck["ema"])
    return model, LatentStats(a.get("stats") or a["data"]), ck["step"]


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="runs/mkds-kart/ckpt.pt", help="the deployed model")
    p.add_argument("--tracks", nargs="+", default=["yoshi_falls"], choices=COURSES)
    p.add_argument("--steps", type=int, default=5, help="the deployed denoising steps (modal_app.SAMPLE_STEPS)")
    args = p.parse_args()
    vae = load_vae()
    decode = lambda z, stats: np.concatenate([from_vae_output(vae.decode(stats.denormalize(c.float()).to(torch.bfloat16)).sample)
                                              for c in z.flatten(0, 1).split(64)]).reshape(*z.shape[:2], 128, 128, 3)
    _, _, step = load(args.ckpt)
    rows = []
    for t in args.tracks:
        name, data, single = COURSES[t]
        ds = ClipDataset(data, "val", clip_len=16)
        rng = np.random.default_rng(0)
        long_eps = [e for e, (a, b) in enumerate(ds.bounds) if b - a - 1 >= N_CTX + N_GEN]  # long enough to compare
        eps = rng.choice(long_eps, N_CLIPS, replace=len(long_eps) < N_CLIPS)
        clips = [ds.get_long_clip(e, N_CTX + N_GEN, q) for e, q in zip(eps, rng.uniform(0.1, 0.9, N_CLIPS))]
        raw = ds.stats.denormalize(torch.stack([c[0] for c in clips])).cuda()  # back to VAE latents
        keys = torch.stack([c[1] for c in clips]).cuda()
        karts = None if ds.kart is None else torch.tensor([ds.episode_kart(e) for e in eps]).cuda()
        real = decode(ds.stats.normalize(raw), ds.stats)
        runs = [(f"this model, {args.steps} steps (as played)", args.ckpt, args.steps)]
        if args.steps != 10:
            runs.append(("this model, 10 steps", args.ckpt, 10))
        if Path(single) != Path(args.ckpt):
            runs.append((f"{name}-only model, 10 steps", single, 10))
        scores = {}
        for label, path, steps in runs:
            model, stats, _ = load(path)
            g = torch.Generator(device="cuda").manual_seed(0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gen = generate(model, stats.normalize(raw[:, :N_CTX]), keys, N_GEN, steps=steps, generator=g,
                               kart=karts if model.kart_embed is not None else None).float()  # only kart-conditioned models take one
            px = decode(gen, stats)
            scores[label] = [psnr(px[:, N_CTX + k - 1], real[:, N_CTX + k - 1]) for k in AHEAD]
            del model
        scores["repeat last frame"] = [psnr(real[:, N_CTX - 1], real[:, N_CTX + k - 1]) for k in AHEAD]
        for label, s in scores.items():
            rows.append((name, label, s))
            print(f"{name:13s} {label:34s} " + "  ".join(f"{v:5.1f}" for v in s))

    (SITE.parent / "assets" / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
