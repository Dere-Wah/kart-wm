"""What the shared pipeline (encode.py, train.py) needs to know about each game.

Episodes name their game in meta["game"]; encode.py copies it into stats.json, and
train.py reads it from there. Data recorded before this field existed is TuxKart.
"""

GAMES = {
    "tuxkart": dict(
        wandb_project="tuxkart-wm",
        action_keys=("up", "down", "left", "right", "drift", "nitro", "fire", "rescue"),
        # Per-frame labels, besides actions and mode, that encode.py keeps next to the latents.
        labels=("lap_distance", "track_offset"),
        # Eval action probe: keys held for 3 s from the same start. If the model listens to
        # them, the kart goes straight, turns left, turns right, reverses, and coasts.
        probes={"up": ["up"], "up+left": ["up", "left"], "up+right": ["up", "right"],
                "down": ["down"], "nothing": []},
    ),
    "mkds": dict(
        wandb_project="mkds-wm",
        # up = A (accelerate), down = B (brake/reverse), drift = R, item = L.
        action_keys=("up", "down", "left", "right", "drift", "item"),
        labels=("lap_distance", "track_offset"),
        probes={"up": ["up"], "up+left": ["up", "left"], "up+right": ["up", "right"],
                "down": ["down"], "nothing": []},
    ),
}
DEFAULT_GAME = "tuxkart"


def probe_vectors(game):
    """Probe names and their held-key vectors (0/1 per action key)."""
    g = GAMES[game]
    return {name: [int(k in held) for k in g["action_keys"]] for name, held in g["probes"].items()}
