# Hosting the player

`deploy/export.py` packs one or more checkpoints into `deploy/bundle/` (bf16 EMA weights,
one second of start-line latents per course and kart, and the VAE) plus the page's
assets (kart portraits and short generated previews). Nothing from the ROM is needed at
serve time.

```bash
uv run python -m deploy.export --model yoshi_falls=runs/mkds-base-100k/ckpt.pt --steps 5

# Run the player and the page together on your own GPU: http://127.0.0.1:8770
uv run --with fastapi --with "uvicorn[standard]" --with modal python -m deploy.modal_app

# Or host it: the player on Modal (one GPU container per player, L4 first)...
modal deploy deploy/modal_app.py
# ...and the page (deploy/site with assets/) on any static host, with MODAL_PLAY_URL in
# deploy/site/index.html set to the play endpoint the deploy printed.
```

Options, set at deploy time: `MKDS_ACCESS_CODE` (a code players must enter; empty = open),
`MKDS_WARM_SPARES` (loaded containers kept waiting, so a new player starts in about a
second instead of a ~25 s cold start; they bill while idle) and `POSTHOG_KEY` (optional
per-race analytics).
