#!/bin/bash
# Publish a model to the site: bundle it and deploy it. (deploy/results.py still measures it, on its own.)
#   deploy/release.sh                                    # the Yoshi Falls model, as now
#   CKPT=runs/mkds-two-track/ckpt.pt TRACKS="yoshi_falls moo_moo_farm" deploy/release.sh
# STEPS must match SAMPLE_STEPS in modal_app.py (the player's denoising steps).
# The page's text describes the Yoshi Falls model; edit site/index.html when changing models.
# The player's access code lives in deploy/.access_code (gitignored; made on the first run).
# Empty the file to make the player open to everyone.
set -e
cd "$(dirname "$0")/.."
CKPT=${CKPT:-runs/mkds-kart/ckpt.pt}
TRACKS=${TRACKS:-yoshi_falls}
STEPS=${STEPS:-5}
[ -f deploy/.access_code ] || python3 -c "import secrets; print(secrets.token_urlsafe(6))" > deploy/.access_code
rm -rf deploy/site/assets/{portraits,previews}  # rebuilt below, so no other course's pictures linger
uv run python -m deploy.export --ckpt "$CKPT" --tracks $TRACKS --steps "$STEPS"
MKDS_ACCESS_CODE=$(cat deploy/.access_code) modal deploy deploy/modal_app.py
echo "Player deployed. Set MODAL_PLAY_URL in deploy/site/index.html to the play endpoint above, then"
echo "host deploy/site (with assets/) on any static host."
