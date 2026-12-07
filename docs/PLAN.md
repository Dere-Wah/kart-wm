# tuxkart-wm plan

> Historical design notes from the start of the project (before Mario Kart DS and W&B logging were added). See [README.md](../README.md) and the other files in `docs/` for the current pipeline.

Goal: a playable, action-conditioned video world model of SuperTuxKart's
**lighthouse** track, trained on a single RTX 6000 Ada (48 GB). You press arrow keys,
the model generates the next frame, and rollouts stay coherent for minutes rather than
collapsing after a few seconds.

## Decisions so far

| Area | Decision | Why |
|---|---|---|
| Scope | One track (lighthouse), one kart (tux), no opponents | Put all model capacity into one environment. Opponents add motion the player's keys can't explain. |
| Actions | 8 binary keys per frame: `up down left right drift nitro fire rescue` | Lets you play the model with a keyboard. Analog controls wouldn't match keyboard input. |
| Data | 600 × 3 min episodes = **30 h, 1.62M frames** at 15 fps, 128×128 | About 2,500 laps; collected in about 35 min. |
| Coverage | Scripted driver mixes race 42% / wrong_way 18% / wander 19% / edge 13% / idle 7%, plus reverse-out recovery | Autoregressive models drift into unusual states, so the data must contain them: 17% backward-facing, 47% off-track, about 13k wall impacts. |
| Resolution | **128×128** | Keeps the kart, items and fences, which are lost at 64px. |
| Latent space | **Pretrained FLUX.1 VAE, frozen** → 16×16×16 latent per frame | Clearly sharper than 64px at the same DiT cost (64 tokens per frame). Decodes in 2.4 ms per frame. No training needed. |
| Model | **Latent DiT trained with diffusion forcing** | Best stability on long rollouts, which addresses collapse. Fits the GPU (see below). |
| Split | 5% of episodes (30) held out for validation, chosen by fixed seed | Splitting by episode avoids near-identical neighboring frames leaking into validation. |
| Data location | Local only; `data/` is gitignored | The dataset never leaves this machine. |

## Pipeline

### 1. Data collection ✅
`game_wms/tuxkart/collect.py` writes `data/lighthouse/ep_XXXXXX.npz`. Check it with
`game_wms/tuxkart/coverage.py`, which prints stats and writes a map. See the README for the format.

### 2. Encode to latents
New script `game_wms/encode.py`:
- Assign the 600 episodes to train (570) and val (30) with a fixed seed. Write the
  assignment to `data/lighthouse_latents/split.json`.
- Run every frame through the frozen FLUX VAE encoder, keeping the posterior mean.
  At about 860 frames/s that takes about 31 min, once.
- Store each split as flat memmaps (`.npy`) in `data/lighthouse_latents/{train,val}/`:
  - `latents` (N, 16, 16, 16) fp16. About 13 GB total, which fits in RAM.
  - `actions` (N, 8) uint8, plus `mode`, `lap_distance`, `track_offset` for analysis.
  - `episode_start` (E+1,) int64: offsets of each episode within the flat arrays.
- Compute per-channel mean/std of the latents on train only, and save them in
  `stats.json`. Normalize with these rather than FLUX's global scale and shift.
- Val only: also store the 128px frames (about 4 GB), so rollout metrics can be measured
  against real frames. Train frames stay in the `.npz` files, which remain the source of truth.

### 3. Clip loader
`game_wms/data.py`: a PyTorch `Dataset` that returns random windows of K consecutive
frames from inside one episode, never crossing episode boundaries:
- `latents` (K, 16, 16, 16) float, normalized
- `actions` (K, 8) float: `actions[t]` is the keys held after frame t, which produce frame t+1
- K is configurable; start with 16. Sampling is uniform over valid start positions,
  with optional reweighting by mode.

### 4. Model: causal latent DiT with diffusion forcing
- **Tokens:** split each 16×16×16 latent into 2×2 patches → 64 tokens per frame. With
  16-frame clips, that's 1,024 tokens per sample.
- **Backbone:** DiT. Start at width 768, 12 layers, about 120M parameters.
- **Attention:** block-causal over the clip. Tokens attend to every token in their own
  frame and all earlier frames, never later ones. Use PyTorch SDPA or FlexAttention
  with a block mask.
- **Conditioning:** adaLN per frame, from (a) that frame's noise level and (b) the keys
  pressed after the previous frame.
- **Objective:** flow matching (rectified flow, predicting velocity) with an
  **independent noise level per frame**. That's diffusion forcing: the model learns to
  denoise a frame given context frames at any noise level, including clean ones.
- **Generation:** to make frame t, keep the past frames slightly noised. This is
  "context noise", which makes the model tolerant of its own errors and is the main
  defense against collapse. Then denoise frame t over N steps. Cache attention
  key/values for the past frames.

### 5. Training
- bf16, AdamW, cosine schedule, EMA of weights, gradient checkpointing if needed.
- Batch about 32 clips × 16 frames. About 100–200k steps, estimated at 1–3 days on this GPU.
- Log locally with TensorBoard: loss broken down by noise level, sample rollouts on val
  every N steps. No data or frames leave the machine.
- Dependencies: add `torch` and `diffusers` to this repo's Python 3.10 environment.

### 6. Evaluation
- **One-step quality:** val loss by noise level; next-frame LPIPS/PSNR against real
  val frames.
- **Rollout quality:** start from real val context, feed in the recorded keys, and
  compare generated frames with the real ones at 1 s, 5 s and 20 s.
- **Action response:** from the same context, apply ←, → and ↓. The kart must turn
  left, turn right and reverse. This catches models that ignore actions.
- **Stability:** 5-minute free rollouts, checked by eye and with simple statistics
  (brightness, color histogram, and whether it still looks like lighthouse).

### 7. Playback
`game_wms/tuxkart/play.py`: read the keyboard (pygame), generate the next latent, decode with
the VAE (2.4 ms), and display at 15 fps. The frame budget is 67 ms, so the number of DiT
denoising steps × time per step has to fit. Reduce steps (8 → 4) or distill if needed.

## Milestones
1. [x] Data collection with coverage checks (30 h lighthouse)
2. [x] `encode.py`: split + latents + stats; verify decoded val frames look right
3. [x] `data.py`: clip loader with unit checks (no clips crossing episode boundaries, actions aligned with frames)
4. [ ] Tiny DiT (about 20M parameters) overfit on 1 episode, to prove the pipeline end to end
5. [ ] Full DiT training run + evaluation
6. [ ] Interactive player
7. [ ] Iterate: VAE decoder fine-tune, more data, opponents, other tracks

## Risks and open questions
- **Generation speed:** with N denoising steps per frame, the 120M DiT may play below
  15 fps. Mitigations: fewer steps, KV caching, a smaller model, distillation.
- **Drift and collapse:** mitigated by coverage and context noise. If rollouts still
  degrade, try longer context or a higher noise floor on the context.
- **Fine detail from the VAE:** dense grass shows the largest reconstruction error.
  Fine-tuning only the decoder on our frames would sharpen output without changing the
  latents, so the DiT wouldn't need retraining.
- **Effects of items:** fire is rare (0.2% of frames), so the model may not learn item effects well. Fine for v1.
- **Off-track share:** about 47% of frames are off the track. If plain racing quality
  suffers, raise race's share in `BASE_MODE_MIX` and collect more.

## Alternatives considered
- **64×64 pixels with a small VAE:** cheaper, but loses the kart, items and fences.
- **96×96:** about 3× the DiT compute of the chosen setup, with less detail. Dropped.
- **Tokens + transformer (IRIS/Genie style):** simpler and faster to play, but quantized
  tokens blur fine detail, and drift is harder to control.
- **DIAMOND (pixel-space diffusion):** proven on games, but expensive at 128px and limited to a short context.
- **Other image VAEs (SD3, newer FLUX versions):** same 8× compression and 16+ channels, so roughly the same option. Not worth switching without a reconstruction comparison on our frames.

### Other latent spaces worth a later bake-off
- **High-compression autoencoders (e.g. DC-AE, f32):** 128px → 4×4 latents, about 16
  tokens per frame. That would allow much longer context at the same cost, if the detail survives.
- **Video VAEs with temporal compression (Wan 2.1, Cosmos, LTX-Video):** fewer latents
  per second, but one latent covers 4–8 frames. That conflicts with one action per frame
  and adds input lag in a game.
- **Video codecs (H.264/AV1):** good for compact storage, but their output isn't
  something a model can learn from well. Not a replacement for a VAE.
