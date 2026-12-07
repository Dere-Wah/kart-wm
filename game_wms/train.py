"""Train the world model (see model.py for the architecture, sample.py for generation).

Usage:
    # Sanity check: can a tiny model memorize a single episode? (~30-60 min)
    uv run python -m game_wms.train --preset tiny --episodes 0 --steps 5000

    # First real run
    uv run python -m game_wms.train --preset base --steps 100000 --compile

    # Fine-tune on extra targeted data, half of each batch, half the original data
    uv run python -m game_wms.train --init runs/mkds-base-100k/ckpt.pt --data data/mkds_yoshi_latents \
        --mix-data data/mkds_stop_latents --mix-share 0.5 --preset base --lr 5e-5 --steps 15000 --compile

What one training step does
---------------------------
1. Grab a batch of clips: B clips x K consecutive frames of clean latents, plus keys.
2. Pick a random noise level t for *every frame independently* (diffusion forcing).
3. Mix each frame with Gaussian noise according to its t: x_t = (1 - t) x0 + t eps.
4. Ask the model to predict the velocity eps - x0 for every frame.
5. Loss = mean squared error between prediction and truth. Backpropagate, update weights.

Over many steps the model learns what the world looks like (to remove noise it has to
know what's plausible) and how it changes in response to keys (the past frames and keys
are the only clues about what the noisy current frame should be).

What gets logged to Weights & Biases
------------------------------------
* train/loss and loss split by noise level. High-noise frames are harder, so their loss
  stays higher; low-noise loss shows fine detail.
* val/loss on held-out episodes, the honest measure of generalization.
* Videos: rollouts (real vs generated, same keys) and an action probe (same start, five
  different held keys). The videos matter more than the loss numbers; a model can have
  good loss and still drift into mush when rolled out.
"""
import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler, WeightedRandomSampler

from game_wms.data import ClipDataset, LatentStats
from game_wms.encode import from_vae_output, load_vae
from game_wms.games import DEFAULT_GAME, GAMES, probe_vectors
from game_wms.model import PRESETS, build_model, extend_time_positions
from game_wms.sample import generate

# Held keys for the action probe, in ACTION_KEYS order: up down left right drift nitro fire rescue.
T_BUCKETS = (0.0, 0.25, 0.5, 0.75, 1.0)  # noise-level ranges for split-out loss logging


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/lighthouse_latents")
    p.add_argument("--preset", choices=PRESETS, default="tiny")
    p.add_argument("--clip-len", type=int, default=16, help="frames per training clip")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--ema", type=float, default=0.999, help="decay of the weight moving average used for eval")
    p.add_argument("--episodes", type=int, nargs="*", help="restrict training to these train episodes (overfit test)")
    p.add_argument("--compile", action="store_true", help="torch.compile the model (faster, slow first step)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--ckpt-every", type=int, default=5000)
    p.add_argument("--rollout-frames", type=int, default=60, help="frames generated in eval videos (60 = 4s)")
    p.add_argument("--sample-steps", type=int, default=10, help="denoising steps per generated frame")
    p.add_argument("--action-dropout", type=float, default=0.1,
                   help="fraction of clips trained with keys hidden, which enables guidance")
    p.add_argument("--probe-guidance", type=float, default=3.0, help="guidance for the extra guided action probe")
    p.add_argument("--name", help="run name (default: preset + time)")
    p.add_argument("--no-wandb", action="store_true")
    p.add_argument("--resume", type=Path, help="checkpoint to resume from")
    p.add_argument("--mix-data", nargs="+", default=[],
                   help="more encoded datasets to train on as well (normalized like --data)")
    p.add_argument("--mix-share", type=float, nargs="+", default=[0.5],
                   help="share of training clips drawn from each --mix-data; one value is split evenly among them")
    p.add_argument("--stats", type=Path,
                   help="stats.json to normalize every dataset with (default: --data's), e.g. pooled over several tracks")
    p.add_argument("--init", type=Path,
                   help="start a new run from these weights (fine-tuning): model + EMA only, with a fresh "
                        "optimizer and schedule; time positions are extended if --clip-len is longer")
    p.add_argument("--wandb-id", help="W&B run id to continue (with --resume), so the charts carry on in the same run")
    return p.parse_args()


def lr_at(step, args):
    """Learning-rate schedule: ramp up linearly for `warmup` steps (big updates on a fresh,
    random network are unstable), then decay along a cosine curve to 10% of the peak
    (small steps late in training let the model settle into a good solution)."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    progress = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def flow_matching_loss(model, latents, actions, t=None, noise=None, drop_actions=None, kart=None):
    """The diffusion-forcing training objective. Returns (mean loss, per-frame loss, t).

    Noise levels are drawn from a logit-normal distribution (sigmoid of a standard normal):
    it concentrates on mid-range noise, where the model learns the most, while still
    covering nearly clean and nearly pure-noise frames. This choice comes from the
    Stable Diffusion 3 paper."""
    B, K = latents.shape[:2]
    if t is None:
        t = torch.sigmoid(torch.randn(B, K, device=latents.device))
    if noise is None:
        noise = torch.randn_like(latents)
    t5 = t[:, :, None, None, None]  # broadcast the per-frame t over channels and pixels
    x_t = (1 - t5) * latents + t5 * noise
    with torch.autocast("cuda", dtype=torch.bfloat16):
        v_pred = model(x_t, t, actions, drop_actions, kart=kart)
    per_frame = (v_pred.float() - (noise - latents)).pow(2).mean(dim=(2, 3, 4))  # (B, K)
    return per_frame.mean(), per_frame, t


class Videos:
    """Builds the evaluation videos: decoding latents to frames with the VAE and laying
    the results out side by side."""

    def __init__(self, stats):
        self.vae = load_vae()
        self.stats = stats

    @torch.no_grad()
    def decode(self, latents):
        """(B, T, C, H, W) normalized latents -> (B, T, H*8, W*8, 3) uint8 frames."""
        B, T = latents.shape[:2]
        z = self.stats.denormalize(latents.flatten(0, 1).float()).to(torch.bfloat16)
        out = [from_vae_output(self.vae.decode(chunk).sample) for chunk in z.split(32)]  # small chunks: decoding 256 px frames takes a lot of memory
        return np.concatenate(out).reshape(B, T, *out[0].shape[1:])

    @staticmethod
    def label(frames, texts):
        """Write a caption at the top of each column of a (T, H, W, 3) video."""
        col = frames.shape[2] // len(texts)
        out = []
        for f in frames:
            img = Image.fromarray(f)
            d = ImageDraw.Draw(img)
            for i, s in enumerate(texts):
                d.text((i * col + 3, 2), s, fill=(255, 255, 0))
            out.append(np.asarray(img))
        return np.stack(out)

    @staticmethod
    def to_wandb(frames, caption, fps=15):
        import wandb
        return wandb.Video(frames.transpose(0, 3, 1, 2), fps=fps, format="mp4", caption=caption)


def psnr(a, b):
    """Peak signal-to-noise ratio between two batches of uint8 frames, averaged, in dB."""
    mse = ((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean(axis=(1, 2, 3))
    return float((10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-8))).mean())


@torch.no_grad()
def evaluate(model, val_batch, eval_ds, videos, args, step):
    """Validation loss on a fixed batch, plus rollout and action-probe videos."""
    logs = {}
    lat, act, t, noise, kart = val_batch
    loss, per_frame, _ = flow_matching_loss(model, lat, act, t, noise, kart=kart)
    logs["val/loss"] = loss.item()
    for lo, hi in zip(T_BUCKETS[:-1], T_BUCKETS[1:]):
        m = (t >= lo) & (t < hi)
        logs[f"val/loss_t{lo:.2f}-{hi:.2f}"] = per_frame[m].mean().item()
    if videos is None:
        return logs

    # Rollouts: start from 4 real frames, then generate with the *recorded* keys, so the
    # generated video should follow the real one. Divergence over time is expected (the
    # future is uncertain), but it should keep looking like lighthouse.
    g = torch.Generator(device="cuda").manual_seed(0)
    n_ctx, n_gen = 4, args.rollout_frames
    # Four clips from different episodes (or, in the overfit test, different points of the one episode).
    rng = np.random.default_rng(0)
    # Only episodes long enough for the whole rollout (some data, e.g. short focus episodes, isn't).
    long_eps = [e for e, (a, b) in enumerate(eval_ds.bounds) if b - a - 1 >= n_ctx + n_gen]
    if not long_eps:
        print(f"no eval episode has {n_ctx + n_gen + 1} frames: skipping rollouts (lower --rollout-frames)", flush=True)
        return logs
    eps = rng.choice(long_eps, 4, replace=len(long_eps) < 4)
    clips = [eval_ds.get_long_clip(e, n_ctx + n_gen, pos) for e, pos in zip(eps, (0.2, 0.4, 0.6, 0.8))]
    real = torch.stack([c[0] for c in clips]).cuda()
    keys = torch.stack([c[1] for c in clips]).cuda()
    karts = None if eval_ds.kart is None else torch.tensor([eval_ds.episode_kart(e) for e in eps]).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        gen = generate(model, real[:, :n_ctx], keys, n_gen, steps=args.sample_steps,
                       window=args.clip_len, generator=g, kart=karts).float()
    real_px, gen_px = videos.decode(real), videos.decode(gen)
    # How close generated frames are to the real ones, in dB (higher = closer), 1, 5, 15
    # and 30 frames after the context. "copy" is the score of just repeating the last
    # real frame: a model that has learned motion should beat it, at least early on.
    for k in (k for k in (1, 5, 15, 30) if k <= n_gen):
        f = n_ctx + k - 1
        logs[f"rollout/psnr_f{k}"] = psnr(gen_px[:, f], real_px[:, f])
        logs[f"rollout/psnr_copy_f{k}"] = psnr(real_px[:, n_ctx - 1], real_px[:, f])
    # Layout: each row is one clip, [real | generated]; rows stacked vertically.
    rows = np.concatenate([real_px, gen_px], axis=3)                  # (4, T, 128, 256, 3)
    grid = np.concatenate(list(rows), axis=1)                        # (T, 512, 256, 3)
    logs["video/rollout"] = videos.to_wandb(videos.label(grid, ["real", "generated"]),
                                            f"step {step}: first {n_ctx} frames real, then generated with recorded keys")

    # Action probe: same 4 starting frames, different keys held for 3 seconds (see
    # games.py for what each game's probes should show if the model listens to the keys).
    PROBES = probe_vectors(args.game)
    n_probe = 45
    start = real[:1, :n_ctx].expand(len(PROBES), -1, -1, -1, -1)
    held = torch.tensor(list(PROBES.values()), dtype=torch.float32, device="cuda")
    probe_keys = torch.cat([keys[:1, :n_ctx].expand(len(PROBES), -1, -1),
                            held[:, None].expand(-1, n_probe, -1)], dim=1)
    probe_karts = None if karts is None else karts[:1].expand(len(PROBES))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        probe = generate(model, start, probe_keys, n_probe, steps=args.sample_steps,
                         window=args.clip_len, generator=g, kart=probe_karts).float()
    probe_px = np.concatenate(list(videos.decode(probe)), axis=2)     # (T, 128, n_probes*128, 3)
    logs["video/action_probe"] = videos.to_wandb(videos.label(probe_px, list(PROBES)),
                                                 f"step {step}: same start, different held keys")
    # The same probe with guidance, which should make the keys' effect easier to see.
    g.manual_seed(1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        probe = generate(model, start, probe_keys, n_probe, steps=args.sample_steps,
                         window=args.clip_len, generator=g, guidance=args.probe_guidance, kart=probe_karts).float()
    probe_px = np.concatenate(list(videos.decode(probe)), axis=2)
    logs["video/action_probe_guided"] = videos.to_wandb(
        videos.label(probe_px, list(PROBES)), f"step {step}: same start, different held keys, guidance {args.probe_guidance}")
    return logs


def main():
    args = parse_args()
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True  # faster float32 matmuls on Ampere+ GPUs
    name = args.name or f"{args.preset}-{time.strftime('%m%d-%H%M')}"
    run_dir = Path("runs") / name
    run_dir.mkdir(parents=True, exist_ok=True)

    # ---- Data ----
    stats = LatentStats(args.stats) if args.stats else None
    train_ds = ClipDataset(args.data, "train", clip_len=args.clip_len, episodes=args.episodes, stats=stats)
    stats = train_ds.stats  # every dataset is normalized alike (the model's inputs must not shift)
    # In the overfit test we evaluate on the same episode we train on: the point is to
    # check the model *can* memorize, not that it generalizes.
    eval_split = "train" if args.episodes else "val"
    eval_ds = ClipDataset(args.data, eval_split, clip_len=args.clip_len, episodes=args.episodes, stats=stats)
    # Sample clips uniformly at random, with replacement, forever.
    sampler = RandomSampler(train_ds, replacement=True, num_samples=10**12)
    primary = train_ds  # latent shape and key count come from --data
    mixes = {}  # eval prefix -> val split of each --mix-data
    if args.mix_data:
        # More datasets, each drawn for its --mix-share of the clips whatever the datasets' sizes.
        shares = args.mix_share if len(args.mix_share) > 1 else [args.mix_share[0] / len(args.mix_data)] * len(args.mix_data)
        assert len(shares) == len(args.mix_data) and sum(shares) < 1, "one --mix-share per --mix-data, summing below 1"
        parts, weights = [train_ds], [torch.full((len(train_ds),), (1 - sum(shares)) / len(train_ds))]
        for d, share in zip(args.mix_data, shares):
            mix_train = ClipDataset(d, "train", clip_len=args.clip_len, stats=stats)
            # Batches mix clips from every dataset, so kart labels must be all or nothing, and mean the same karts.
            if (mix_train.kart is None) != (primary.kart is None):
                with_, without = (args.data, d) if mix_train.kart is None else (d, args.data)
                raise SystemExit(f"{with_} has kart labels but {without} doesn't: add them with "
                                 f"`python -m game_wms.mkds.karts` (see its docstring), or mix datasets alike")
            karts_json = [Path(x) / "karts.json" for x in (args.data, d)]
            if primary.kart is not None and all(k.exists() for k in karts_json) and \
                    json.loads(karts_json[0].read_text()) != json.loads(karts_json[1].read_text()):
                raise SystemExit(f"{args.data} and {d} number their karts differently (karts.json)")
            # A single mixed-in dataset logs under mix/, as before; several under mix/<name>/.
            mixes["mix" if len(args.mix_data) == 1 else f"mix/{Path(d).name}"] = ClipDataset(d, "val", clip_len=args.clip_len, stats=stats)
            parts.append(mix_train)
            weights.append(torch.full((len(mix_train),), share / len(mix_train)))
            print(f"mixing in {d}: {len(mix_train):,} clips, {share:.0%} of each batch")
        # It draws every index up front, so ask for just enough for the run.
        sampler = WeightedRandomSampler(torch.cat(weights).double(), num_samples=(args.steps + 1) * args.batch, replacement=True)
        train_ds = ConcatDataset(parts)
    loader = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, num_workers=args.workers,
                        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    batches = iter(loader)
    print(f"train clips: {len(train_ds):,}  eval clips: {len(eval_ds):,}  ({eval_split})")

    # A fixed validation batch (same clips, noise levels and noise every time), so val/loss
    # is comparable across steps rather than jumping around from random sampling.
    g = torch.Generator().manual_seed(1)
    idx = torch.randint(len(eval_ds), (64,), generator=g)
    vb = torch.utils.data.default_collate([eval_ds[i] for i in idx])
    val_lat, val_act = vb["latents"].cuda(), vb["actions"].cuda()
    val_t = torch.sigmoid(torch.randn(val_lat.shape[:2], generator=g)).cuda()
    val_noise = torch.randn(val_lat.shape, generator=g).cuda()
    val_kart = vb["kart"].cuda() if "kart" in vb else None
    mix_batches = {}
    for prefix, mix in mixes.items():
        idx = torch.randint(len(mix), (64,), generator=g)
        mb = torch.utils.data.default_collate([mix[i] for i in idx])
        mix_batches[prefix] = (mb["latents"].cuda(), mb["actions"].cuda(), torch.sigmoid(torch.randn(mb["latents"].shape[:2], generator=g)).cuda(),
                               torch.randn(mb["latents"].shape, generator=g).cuda(), mb["kart"].cuda() if "kart" in mb else None)

    # ---- Model ----
    # Latent size follows the data: 16x16 latents for 128 px frames, 32x32 for 256 px.
    args.latent_size = int(primary.latents.shape[-1])
    args.n_actions = int(primary.actions.shape[-1])
    args.game = json.loads((Path(args.data) / "stats.json").read_text()).get("game", DEFAULT_GAME)
    # Kart labels (MKDS, game_wms.mkds.karts) turn on kart conditioning.
    args.n_karts = len(json.loads((Path(args.data) / "karts.json").read_text())) if primary.kart is not None else 0
    model = build_model(args.preset, max_frames=args.clip_len, latent_size=args.latent_size,
                        n_actions=args.n_actions, n_karts=args.n_karts).cuda()
    # EMA ("exponential moving average") keeps a smoothed copy of the weights:
    # ema = 0.999 * ema + 0.001 * current after every step. It averages out the noise of
    # individual updates and almost always generates better samples than the raw weights.
    ema = copy.deepcopy(model).requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model: {args.preset}, {n_params / 1e6:.1f}M parameters")
    # AdamW: the standard optimizer for transformers. Weight decay gently pulls weights
    # toward zero, which helps generalization.
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    step = 0
    if args.init:
        # Fine-tuning: copy the weights, but not the optimizer state or step count, so the
        # new run gets its own warmup and learning-rate schedule.
        ck = torch.load(args.init, map_location="cuda", weights_only=True)
        # Weights new to this run (a kart embedding) keep their initialization.
        for m, key in ((model, "model"), (ema, "ema")):
            missing, unexpected = m.load_state_dict(extend_time_positions(ck[key], args.clip_len), strict=False)
            assert not unexpected and all(k.startswith("kart_embed.") for k in missing), (missing, unexpected)
        print(f"initialized from {args.init} (trained {ck['step']} steps on {ck['args']['clip_len']}-frame clips)")
        del ck
    if args.resume:
        ck = torch.load(args.resume, map_location="cuda", weights_only=True)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from {args.resume} at step {step}")
    train_model = torch.compile(model) if args.compile else model

    # ---- Logging ----
    wandb = None
    if not args.no_wandb:
        import wandb
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        wandb.init(project=GAMES[args.game]["wandb_project"], name=name, dir=run_dir, id=args.wandb_id, resume="must" if args.wandb_id else None,
                   config={**vars(args), "params": n_params, "git_commit": commit, "train_clips": len(train_ds)},
                   allow_val_change=True)
    videos = Videos(primary.stats) if wandb else None

    # ---- Training loop ----
    model.train()
    t0, seen = time.time(), 0
    while step < args.steps:
        batch = next(batches)
        latents = batch["latents"].cuda(non_blocking=True)
        actions = batch["actions"].cuda(non_blocking=True)
        for group in opt.param_groups:
            group["lr"] = lr_at(step, args)

        # Action dropout: hide the keys for a random ~10% of clips. The model then also
        # learns to predict *without* keys, which is what guidance needs (see sample.py).
        drop = torch.rand(latents.shape[0], device="cuda") < args.action_dropout
        kart = batch["kart"].cuda(non_blocking=True) if "kart" in batch else None
        loss, per_frame, t = flow_matching_loss(train_model, latents, actions, drop_actions=drop, kart=kart)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Gradient clipping: if an unusual batch produces a huge gradient, scale it down
        # so one bad step can't wreck the weights.
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - args.ema)
        step += 1
        seen += latents.shape[0] * latents.shape[1]

        if step % args.log_every == 0:
            dt = time.time() - t0
            logs = {"train/loss": loss.item(), "train/grad_norm": grad_norm.item(), "lr": lr_at(step, args),
                    "perf/steps_per_sec": args.log_every / dt, "perf/frames_per_sec": seen / dt,
                    "perf/gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9}
            for lo, hi in zip(T_BUCKETS[:-1], T_BUCKETS[1:]):
                m = (t >= lo) & (t < hi)
                if m.any():
                    logs[f"train/loss_t{lo:.2f}-{hi:.2f}"] = per_frame[m].mean().item()
            print(f"step {step:6d}  loss {logs['train/loss']:.4f}  grad {logs['train/grad_norm']:.2f}  "
                  f"{logs['perf/steps_per_sec']:.2f} it/s  mem {logs['perf/gpu_mem_gb']:.1f} GB", flush=True)
            if wandb:
                wandb.log(logs, step=step)
            t0, seen = time.time(), 0

        if step % args.eval_every == 0 or step == args.steps:
            ema.eval()
            logs = evaluate(ema, (val_lat, val_act, val_t, val_noise, val_kart), eval_ds, videos, args, step)
            for prefix, mix in mixes.items():  # the same evaluation on each mixed-in dataset
                logs.update({f"{prefix}/{k}": v for k, v in evaluate(ema, mix_batches[prefix], mix, videos, args, step).items()})
            for prefix in ["", *(f"{p}/" for p in mixes)]:
                psnrs = "  ".join(f"f{k} {logs[f'{prefix}rollout/psnr_f{k}']:.1f}/{logs[f'{prefix}rollout/psnr_copy_f{k}']:.1f}"
                                  for k in (1, 5, 15, 30) if f"{prefix}rollout/psnr_f{k}" in logs)
                print(f"step {step:6d}  {prefix}val/loss {logs[f'{prefix}val/loss']:.4f}  psnr model/copy {psnrs}", flush=True)
            if wandb:
                wandb.log(logs, step=step)
            t0 = time.time()  # don't count eval time in the throughput numbers

        if step % args.ckpt_every == 0 or step == args.steps:
            # Write to a temporary file, then rename: the rename is instant, so a crash
            # mid-save can't leave a broken ckpt.pt (and nothing copying it, e.g. an upload, sees half a file).
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                        "step": step, "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}},
                       run_dir / "ckpt.tmp")
            (run_dir / "ckpt.tmp").rename(run_dir / "ckpt.pt")

    if wandb:
        wandb.finish()


if __name__ == "__main__":
    main()
