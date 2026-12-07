"""Split episodes into train/val and encode every frame to FLUX VAE latents.

Output layout (all flat arrays concatenated over episodes, as .npy memmaps):
    <out>/split.json            episode files in each split, seed
    <out>/stats.json            per-channel latent mean/std over train, VAE id
    <out>/{train,val}/latents.npy        (N, 16, 16, 16) fp16, raw VAE posterior means
    <out>/{train,val}/actions.npy        (N, n_keys) uint8, aligned with latents
    <out>/{train,val}/mode.npy and the game's labels (games.py), e.g. lap_distance.npy
    <out>/{train,val}/episode_start.npy  (E + 1,) int64 offsets; episode e is [start[e], start[e+1])
    <out>/val/frames.npy                 (N, 128, 128, 3) uint8, for rollout metrics

Usage:
    uv run python -m game_wms.encode --data data/lighthouse --out data/lighthouse_latents
"""
import argparse
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from game_wms.games import DEFAULT_GAME, GAMES

VAE_ID = "black-forest-labs/FLUX.1-schnell"
PREFETCH = 4  # episodes decompressed ahead of the GPU


def load_vae(device="cuda"):
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_pretrained(VAE_ID, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()


def to_vae_input(frames, device="cuda"):
    """uint8 (B, H, W, 3) -> bf16 (B, 3, H, W) in [-1, 1]."""
    x = torch.from_numpy(frames).to(device, non_blocking=True)
    return x.permute(0, 3, 1, 2).to(torch.bfloat16).div(127.5).sub(1)


def from_vae_output(x):
    """bf16 (B, 3, H, W) in [-1, 1] -> uint8 (B, H, W, 3) numpy."""
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def split_episodes(paths, val_frac, seed):
    order = np.random.default_rng(seed).permutation(len(paths))
    n_val = max(1, round(len(paths) * val_frac))
    val = sorted(paths[i] for i in order[:n_val])
    train = sorted(paths[i] for i in order[n_val:])
    return {"train": train, "val": val}


def encode_split(name, paths, out, vae, batch, save_frames, labels):
    lengths = [len(np.load(p)["mode"]) for p in paths]
    n = sum(lengths)
    sample = np.load(paths[0])
    res = sample["frames"].shape[1]
    d = out / name
    d.mkdir(parents=True)
    with torch.no_grad():
        lat_shape = tuple(vae.encode(to_vae_input(sample["frames"][:1])).latent_dist.mean.shape[1:])
    arrays = {"latents": np.lib.format.open_memmap(d / "latents.npy", "w+", np.float16, (n, *lat_shape))}
    for k in labels:
        arrays[k] = np.lib.format.open_memmap(d / f"{k}.npy", "w+", sample[k].dtype, (n, *sample[k].shape[1:]))
    if save_frames:
        arrays["frames"] = np.lib.format.open_memmap(d / "frames.npy", "w+", np.uint8, (n, res, res, 3))
    np.save(d / "episode_start.npy", np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))

    # Per-channel running sums in float64 for the latent statistics.
    s1 = torch.zeros(lat_shape[0], dtype=torch.float64, device="cuda")
    s2 = torch.zeros_like(s1)

    def read(p):
        e = np.load(p)
        return {k: e[k] for k in ("frames", *labels)}

    pos = 0
    # Decompressing an episode takes about a second of CPU, so read ahead on threads while the
    # GPU encodes. Keep the read-ahead bounded: Executor.map would queue every episode at once,
    # and reads outpace encoding, so decompressed episodes (~133 MB each) would pile up in RAM.
    with ThreadPoolExecutor(PREFETCH) as pool, tqdm(total=n, desc=name, unit="frame") as bar:
        pending = deque(pool.submit(read, p) for p in paths[:PREFETCH])
        queued = len(pending)
        while pending:
            ep = pending.popleft().result()
            if queued < len(paths):
                pending.append(pool.submit(read, paths[queued]))
                queued += 1
            T = len(ep["mode"])
            for k in labels:
                arrays[k][pos:pos + T] = ep[k]
            if save_frames:
                arrays["frames"][pos:pos + T] = ep["frames"]
            for i in range(0, T, batch):
                with torch.no_grad():
                    z = vae.encode(to_vae_input(ep["frames"][i:i + batch])).latent_dist.mean.float()
                s1 += z.sum(dim=(0, 2, 3), dtype=torch.float64)
                s2 += z.double().pow(2).sum(dim=(0, 2, 3))
                arrays["latents"][pos + i:pos + i + len(z)] = z.half().cpu().numpy()
                bar.update(len(z))
            pos += T
    for a in arrays.values():
        a.flush()
    count = n * lat_shape[1] * lat_shape[2]
    mean = s1 / count
    std = (s2 / count - mean.pow(2)).clamp_min(0).sqrt()
    return mean.cpu().numpy(), std.cpu().numpy(), lat_shape


def check_roundtrip(out, vae, n=256, seed=0):
    """Decode random val latents and compare with the stored real frames."""
    lat = np.load(out / "val" / "latents.npy", mmap_mode="r")
    frames = np.load(out / "val" / "frames.npy", mmap_mode="r")
    idx = np.sort(np.random.default_rng(seed).choice(len(lat), n, replace=False))
    with torch.no_grad():
        rec = from_vae_output(vae.decode(torch.from_numpy(lat[idx]).cuda().to(torch.bfloat16)).sample)
    mse = ((rec.astype(np.float32) - frames[idx].astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    return float(np.mean(10 * np.log10(255**2 / np.maximum(mse, 1e-6))))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/lighthouse"))
    p.add_argument("--out", type=Path, default=Path("data/lighthouse_latents"))
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--limit", type=int, help="only use the first N episodes (for testing)")
    args = p.parse_args()

    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; remove it to re-encode")
    paths = sorted(str(p) for p in args.data.glob("ep_*.npz") if ".tmp" not in p.name)[: args.limit]  # not older runs' half-written files
    if not paths:
        raise SystemExit(f"no episodes in {args.data}")
    meta = json.loads(str(np.load(paths[0])["meta"]))
    game = meta.get("game", DEFAULT_GAME)
    labels = ("actions", "mode", *GAMES[game]["labels"])
    split = split_episodes(paths, args.val_frac, args.seed)
    args.out.mkdir(parents=True)
    (args.out / "split.json").write_text(json.dumps({"seed": args.seed, "val_frac": args.val_frac, **split}, indent=1))
    print(f"{game}: {len(split['train'])} train / {len(split['val'])} val episodes")

    vae = load_vae()
    mean, std, lat_shape = encode_split("train", split["train"], args.out, vae, args.batch, save_frames=False, labels=labels)
    encode_split("val", split["val"], args.out, vae, args.batch, save_frames=True, labels=labels)
    stats = {"game": game, "vae": VAE_ID, "latent_shape": lat_shape, "mean": mean.tolist(), "std": std.tolist()}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1))
    print("latent channel mean", np.round(mean, 3), "\nlatent channel std ", np.round(std, 3))
    print(f"val round-trip PSNR (decode(latent) vs real frame): {check_roundtrip(args.out, vae):.1f} dB")


if __name__ == "__main__":
    main()
