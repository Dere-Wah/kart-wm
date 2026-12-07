"""The hosted world model: the player, on Modal. The page itself (site/) can live on any static
host (set MODAL_PLAY_URL in site/index.html to the play endpoint); run locally, this file serves both.

    uv run python -m deploy.export --ckpt runs/mkds-two-track/ckpt.pt   # build deploy/bundle and site assets
    deploy/release.sh                                                  # all of it: export, results, publish
    MKDS_ACCESS_CODE=... modal deploy deploy/modal_app.py              # just publish (code optional, see below)
    uv run --with fastapi --with "uvicorn[standard]" --with modal python -m deploy.modal_app    # or run it all here, http://127.0.0.1:8770

One endpoint:
  play  https://<workspace>--mkds-wm-play.modal.run   the game's websocket, on L4 GPUs (or A10 / L40S)

The GPU only starts when someone presses Play, and stops `scaledown_window` seconds after
the last session ends (Modal bills per second while it runs). A cold start (a GPU, then all
the models loaded and their CUDA graphs built) takes ~25 s, so WARM_SPARES containers stay
loaded ahead of demand, both when no one is playing (min_containers) and on top of the
players there are (buffer_containers, which alone only applies under load): a new player
takes a spare and starts in ~1 s while Modal warms a replacement. Spares cost GPU time while idle (~$40/day for 2), so they are off by default: deploy with
MKDS_WARM_SPARES=2 for a launch or a busy spell. A session ends when the tab
closes, after IDLE_SECONDS without a key change, or after SESSION_SECONDS, so a forgotten
tab can't keep the GPU running. Each player gets a GPU container of their own (one race per
container, at the full 15 fps), up to MAX_PLAYERS at once; past that, Modal queues new players
until a container frees up. Within one container (and on the local player) a new session
takes over from the old one. With an access code (MKDS_ACCESS_CODE at deploy time, else
deploy/.access_code), the websocket wants that code first (the page asks for it once and
remembers it); with an empty one anyone can play.

Protocol (the page's half is in site/index.html): the browser opens /ws and sends
{"code", "kart": "<track>.<kart>"}; then {"keys": [0/1, ...]} whenever the held keys change
(6: up down left right drift item) and {"cmd": "restart" | "kart:<track>[.<kart>]"}.
The server sends a JPEG per frame (128 px square; the page stretches it back to the DS's
4:3) and, every few frames, {"fps", "step"}; {"error": ...} before it
closes a session.
"""
import asyncio
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

DEPLOY = Path(__file__).parent
REPO = DEPLOY.parent
FPS = 15                # the DS keeps every 4th of its 60 frames: 15 is real speed
SESSION_SECONDS = 15 * 60
# Optional analytics: a race_ended event per race to PostHog, if POSTHOG_KEY (a project API key) is set at deploy time.
POSTHOG_KEY = os.environ.get("POSTHOG_KEY", "")
POSTHOG_URL = "https://us.i.posthog.com/i/v0/e/"
MAX_PLAYERS = 25        # GPU containers at once, one player each: the cap on simultaneous players (and on cost)
WARM_SPARES = int(os.environ.get("MKDS_WARM_SPARES", 0))  # idle, loaded containers kept ready (Modal buffer_containers)
IDLE_SECONDS = 90       # the page pauses itself after 60 s without input; this is the backstop
N_CONTEXT = 15          # start-line frames every session begins from (one second)
SAMPLE_STEPS = 5        # denoising steps per frame: half of training's eval default (10); with CUDA graphs an L4 holds 15 fps



def access_code():
    """MKDS_ACCESS_CODE if set (empty = open to everyone), else deploy/.access_code, so a deploy
    that forgets the variable keeps the code rather than opening the GPU to anyone."""
    if "MKDS_ACCESS_CODE" in os.environ:
        return os.environ["MKDS_ACCESS_CODE"]
    f = DEPLOY / ".access_code"
    return f.read_text().strip() if f.exists() else ""


app = modal.App("mkds-wm")
gpu_image = (modal.Image.debian_slim(python_version="3.11")
             .pip_install("torch==2.14.1", "diffusers==0.41.0", "numpy", "pillow", "fastapi[standard]==0.115.12")
             # Only the model and the sampler are needed, not the data collection around them.
             .add_local_file(REPO / "game_wms" / "__init__.py", "/root/game_wms/__init__.py")
             .add_local_file(REPO / "game_wms" / "model.py", "/root/game_wms/model.py")
             .add_local_file(REPO / "game_wms" / "sample.py", "/root/game_wms/sample.py")
             .add_local_file(REPO / "game_wms" / "fast.py", "/root/game_wms/fast.py")
             .add_local_dir(DEPLOY / "bundle", "/bundle"))


class Race:
    """One player's state: the frames the model sees and the keys that made them."""

    def __init__(self, kart):
        self.kart, self.frames, self.keys, self.kart_index, self.model = kart, [], [], None, None
        self.track = kart.split(".")[0]


class Model:
    """One checkpoint (bundle/models/<n>): the network, its latent normalization and its courses' start lines."""

    def __init__(self, path):
        import torch
        from game_wms.model import build_model

        w = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
        s = w["shape"]
        self.net = build_model(s["preset"], max_frames=int(s["clip_len"]), latent_size=int(s["latent_size"]),
                               n_actions=int(s["n_actions"]), n_karts=int(s.get("n_karts") or 0)).cuda().eval()
        self.net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w["ema"].items()})
        self.step_trained, self.n_keys = w["step"], int(s["n_actions"])
        stats = json.loads((path / "stats.json").read_text())
        self.mean = torch.tensor(stats["mean"], device="cuda")[:, None, None]
        self.std = torch.tensor(stats["std"], device="cuda")[:, None, None]
        self.starts = {k: v.float().cuda() for k, v in torch.load(path / "starts.pt", weights_only=True).items()}
        # The keys held during each start's frames, for games whose starts are mid-run (optional); kart starts are parked, keys all up.
        f = path / "start_keys.pt"
        self.start_keys = {k: v.float().cuda() for k, v in torch.load(f, weights_only=True).items()} if f.exists() else {}


def track(event, distinct_id, props):
    """Send one event to PostHog; never raises (analytics must not break a race)."""
    import urllib.request
    if not POSTHOG_KEY:
        return
    body = json.dumps({"api_key": POSTHOG_KEY, "event": event, "distinct_id": distinct_id,
                       "properties": {**props, "$process_person_profile": False}}).encode()
    try:
        urllib.request.urlopen(urllib.request.Request(POSTHOG_URL, body, {"Content-Type": "application/json"}), timeout=5)
    except Exception:
        pass


class PlayerCore:
    """The models (one per course, or one for several), the VAE and the start lines; generates
    frames for one race at a time."""

    def __init__(self, bundle="/bundle"):
        import torch
        from diffusers import AutoencoderKL

        bundle = Path(bundle)
        meta = json.loads((bundle / "meta.json").read_text())
        models = {d: Model(bundle / "models" / d) for d in sorted({t["model"] for t in meta["tracks"]})}
        self.model_of = {t["id"]: models[t["model"]] for t in meta["tracks"]}  # course -> its model
        # Levels that start from a random one of their starts each time (meta "random_start"), not a chosen kart.
        self.random_start = {t["id"] for t in meta["tracks"] if t.get("random_start")}
        self.starts = {k: v for m in models.values() for k, v in m.starts.items()}
        self.n_keys = max(m.n_keys for m in models.values())  # the most any game uses; each model takes its own
        self.vae = AutoencoderKL.from_pretrained(bundle / "vae", torch_dtype=torch.bfloat16).cuda().eval()
        self.karts = meta["karts"]
        # CUDA graphs (game_wms.fast): each frame's ~5,000 small kernels replay with one launch.
        # Every session starts from N_CONTEXT frames and keeps that many past frames, so
        # the shapes never change; anything else falls back to the eager path.
        from game_wms.fast import DecodeGraph, FrameGraph
        for m in models.values():
            m.frame_graph = FrameGraph(m.net, N_CONTEXT, m.n_keys, SAMPLE_STEPS, kart=m.net.kart_embed is not None)
        self.decode_graph = DecodeGraph(self.vae)
        self.gpu = ThreadPoolExecutor(max_workers=1)  # all model work on one thread
        self.current = None                            # the websocket racing now
        for track in self.model_of:                    # warm up each model's kernels before anyone waits on them
            first = next(k for k in self.starts if k.split(".")[0] == track)
            race = Race(first)
            self.restart(race, first)
            for _ in range(3):
                self.step(race, [1] + [0] * (self.n_keys - 1))

    def decode(self, latent, model):
        """(1, 16, 16, 16) latent, normalized as `model`'s -> JPEG bytes of the 128 px frame."""
        import torch
        from PIL import Image

        z = (latent.float() * model.std + model.mean).to(torch.bfloat16)
        x = self.decode_graph(z) if z.shape == self.decode_graph.z.shape else self.vae.decode(z).sample
        img = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    def valid(self, kart):
        """A start key ("<track>.<kart>") or a random-start level's id."""
        return isinstance(kart, str) and (kart in self.starts or kart in self.random_start)

    def restart(self, race, kart=None):
        """Back to the start line, parked, with `kart` (default: the race's); for a random-start
        level, back to one of its starts at random."""
        import random
        import torch

        if self.valid(kart):
            race.track = kart.split(".")[0]
            race.kart = kart
        if race.track in self.random_start:
            race.kart = random.choice([k for k in self.starts if k.split(".")[0] == race.track])
        race.model = self.model_of[race.track]
        race.frames = list(self.starts[race.kart].unbind(0))
        if race.kart in race.model.start_keys:
            race.keys = list(race.model.start_keys[race.kart].unbind(0))
        else:
            race.keys = [torch.zeros(race.model.n_keys, device="cuda") for _ in range(N_CONTEXT)]
        race.kart_index = None
        if race.model.net.kart_embed is not None and race.track not in self.random_start:
            race.kart_index = torch.tensor([self.karts.index(race.kart.split(".")[-1])], device="cuda")
        with torch.no_grad():
            return self.decode(race.frames[-1][None], race.model)

    def step(self, race, held):
        """The next frame for the held keys (the game's own, in the protocol's order), as JPEG bytes."""
        import torch
        from game_wms.sample import generate

        window = race.model.net.max_frames
        race.keys.append(torch.tensor(held[:race.model.n_keys], dtype=torch.float32, device="cuda"))
        context = torch.stack(race.frames[-(window - 1):])[None]
        acts = torch.stack(race.keys[-(context.shape[1] + 1):])[None]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            fg = race.model.frame_graph
            if context.shape[1] == fg.n_past and acts.shape == fg.keys.shape:
                new = fg(context, acts, kart=race.kart_index)
            else:
                new = generate(race.model.net, context, acts, 1, steps=SAMPLE_STEPS, kart=race.kart_index)[:, -1].float()
            jpeg = self.decode(new, race.model)
        race.frames, race.keys = (race.frames + [new[0]])[-window:], race.keys[-window:]
        return jpeg

    async def session(self, sock):
        """One race over a FastAPI websocket, at real speed, until it ends (see the module doc)."""
        from fastapi import WebSocketDisconnect

        loop = asyncio.get_running_loop()
        gpu = lambda fn, *a: loop.run_in_executor(self.gpu, fn, *a)
        await sock.accept()
        try:
            hello = await asyncio.wait_for(sock.receive_json(), 10)
        except Exception:
            return await sock.close()
        code = os.environ.get("ACCESS_CODE", "")
        if code and hello.get("code") != code:
            await sock.send_json({"error": "code"})
            return await sock.close()
        if self.current is not None:  # one race at a time: the newest wins
            try:
                await self.current.send_json({"error": "Someone else started playing, so this race ended."})
                await self.current.close()
            except Exception:
                pass
        self.current = sock
        race = Race(hello.get("kart") if self.valid(hello.get("kart")) else next(iter(self.starts)))
        pid = str(hello.get("pid") or "")[:200] or f"anon-{os.urandom(8).hex()}"  # the page's PostHog visitor
        courses, restarts, reason = [race.kart.split(".")[0]], 0, "closed"
        held, commands, last_input = [0] * self.n_keys, [], [time.time()]

        async def receive():
            try:
                while True:
                    data = await sock.receive_json()
                    last_input[0] = time.time()
                    if "keys" in data:
                        held[:] = ([1 if k else 0 for k in data["keys"]] + [0] * self.n_keys)[:self.n_keys]
                    if "cmd" in data:
                        commands.append(str(data["cmd"]))
            except Exception:
                pass

        reader = asyncio.create_task(receive())
        started, deadline, fps, n = time.time(), time.time(), 0.0, 0
        try:
            await sock.send_bytes(await gpu(self.restart, race, race.kart))
            while self.current is sock and not reader.done():
                if time.time() - started > SESSION_SECONDS:
                    reason = "time_limit"
                    await sock.send_json({"error": "Races last up to 15 minutes. Press Play to go again."})
                    break
                if time.time() - last_input[0] > IDLE_SECONDS:
                    reason = "idle"
                    await sock.send_json({"error": "idle"})
                    break
                while commands:
                    cmd = commands.pop(0)
                    if cmd == "restart":
                        restarts += 1
                        await gpu(self.restart, race)
                    elif cmd.startswith("kart:"):
                        await gpu(self.restart, race, cmd[5:])
                        courses.append(race.kart.split(".")[0])
                t0 = time.time()
                await sock.send_bytes(await gpu(self.step, race, list(held)))
                # Real speed: a frame per 1/15 s on a running schedule, restarted if we fall behind.
                deadline = max(deadline + 1 / FPS, time.time() - 1 / FPS)
                await asyncio.sleep(max(0.0, deadline - time.time()))
                fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-3)
                n += 1
                if n % 5 == 1:
                    await sock.send_json({"fps": round(fps, 1), "step": race.model.step_trained})
        except (WebSocketDisconnect, RuntimeError, ConnectionError):
            pass  # the browser went away
        finally:
            reader.cancel()
            if self.current is sock:
                self.current = None
            elif self.current is not None:
                reason = "replaced"
            import torch
            loop.run_in_executor(None, track, "race_ended", pid, {
                "course": courses[0], "courses": sorted(set(courses)), "seconds": round(time.time() - started, 1),
                "frames": n, "restarts": restarts, "reason": reason,
                "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"})
            try:
                await sock.close()
            except Exception:
                pass


def site_app(site):
    """The page and its assets, for local runs. No-store on the page so an edit shows up at once."""
    from fastapi import FastAPI
    from fastapi.responses import FileResponse
    from fastapi.staticfiles import StaticFiles

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.mount("/assets", StaticFiles(directory=f"{site}/assets"), name="assets")

    @api.get("/")
    def index():
        return FileResponse(f"{site}/index.html", headers={"Cache-Control": "no-store"})

    return api


# The cheapest GPU that holds 15 fps first; Modal falls back down the list when L4s are short.
# One websocket per container (max_inputs=1), so Modal starts a container per player.
@app.cls(image=gpu_image, gpu=["L4", "A10", "L40S"], scaledown_window=120, max_containers=MAX_PLAYERS,
         min_containers=WARM_SPARES, buffer_containers=WARM_SPARES, timeout=24 * 3600,
         secrets=[modal.Secret.from_dict({"ACCESS_CODE": access_code(), "POSTHOG_KEY": POSTHOG_KEY})])
@modal.concurrent(max_inputs=1)
class Player:
    @modal.enter()
    def load(self):
        self.core = PlayerCore()

    @modal.asgi_app(label="mkds-wm-play")
    def play(self):
        from fastapi import FastAPI, WebSocket

        api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        @api.websocket("/ws")
        async def ws(sock: WebSocket):
            await self.core.session(sock)

        @api.get("/health")
        def health():
            return {"ok": True, "courses": {t: m.step_trained for t, m in self.core.model_of.items()}}

        return api


if __name__ == "__main__":
    # Local run: the site and the player on one port, from deploy/bundle and deploy/site.
    import uvicorn
    from fastapi import WebSocket

    api = site_app(str(DEPLOY / "site"))
    core = PlayerCore(DEPLOY / "bundle")

    @api.websocket("/ws")
    async def ws(sock: WebSocket):
        await core.session(sock)

    uvicorn.run(api, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8770)))
