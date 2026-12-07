"""Play the world model in a browser (any device on your network or tailnet).

    uv run python -m game_wms.tuxkart.web                     # newest checkpoint, http://127.0.0.1:8765
    uv run python -m game_wms.tuxkart.web --host 127.0.0.1 $(tailscale ip -4)
                                                         # also reachable from your tailnet

The GPU on this machine generates every frame; the browser only shows frames and sends
which keys are held, over a websocket. One player at a time: a new browser tab takes
over from the previous one. Controls are the same as play.py, plus on-screen touch
buttons for phones. The track's music (from the SuperTuxKart data, e.g. Klabauter Dance
by Krobonil for the lighthouse, GPL) plays on a loop; M toggles it.
"""
import argparse
import asyncio
import io
import json
import subprocess
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import WSMsgType, web
from PIL import Image

from game_wms.tuxkart.game import Game

PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>tuxkart-wm</title>
<style>
  :root { --bg:#111418; --panel:#1b2027; --line:#2e3540; --fg:#e8eaee; --muted:#98a1b0; --key:#f2c230; --boost:#5aa9ff; }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  [hidden] { display:none !important; }  /* .msg sets display, which would otherwise beat the hidden attribute */
  html, body { margin:0; height:100%; background:var(--bg); color:var(--fg); font:15px/1.4 ui-monospace, Menlo, monospace; }
  body { display:flex; flex-direction:column; align-items:center; gap:10px; padding:12px; touch-action:none; user-select:none; -webkit-user-select:none; }
  .screen { position:relative; width:min(92vw, 70vh, 640px); aspect-ratio:1; }
  canvas { width:100%; height:100%; border-radius:8px; background:#000; display:block; }
  .pad { position:absolute; right:10px; bottom:10px; display:grid; grid-template-columns:repeat(3, 38px); gap:5px; }
  .pad div { height:38px; border:2px solid #fff; border-radius:6px; background:rgba(0,0,0,.45); display:grid; place-items:center; font-weight:700; }
  .pad .on { background:var(--key); color:#111; }
  .pad .wide { grid-column:span 3; height:24px; font-size:12px; display:flex; gap:5px; border:0; background:none; }
  .pad .wide span { flex:1; border:2px solid #fff; border-radius:6px; background:rgba(0,0,0,.45); display:grid; place-items:center; }
  .pad .wide span.on { background:var(--boost); }
  .recdot { position:absolute; left:10px; top:10px; padding:2px 8px; border-radius:6px; background:rgba(0,0,0,.55);
            color:#ff5252; font-weight:700; font-size:13px; }
  #music.on { border-color:var(--key); }
  #rec.on { background:#c62828; border-color:#c62828; color:#fff; }
  .msg { position:absolute; inset:0; display:grid; place-items:center; text-align:center; padding:20px; background:rgba(0,0,0,.6); border-radius:8px; }
  .bar { width:min(92vw, 640px); display:flex; flex-wrap:wrap; gap:8px 14px; align-items:center; justify-content:space-between; color:var(--muted); font-size:13px; }
  .bar b { color:var(--fg); font-weight:600; }
  button { font:inherit; color:var(--fg); background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:5px 10px; cursor:pointer; }
  button:focus-visible { outline:2px solid var(--key); }
  /* Gamepad for phones and tablets: steering pad on the left, gas/brake/drift/nitro on the right. */
  .touch { display:none; }
  .touch .pad-btn { display:grid; place-items:center; font-weight:700; color:var(--fg); background:var(--panel);
                    border:2px solid var(--line); border-radius:18px; touch-action:none; -webkit-touch-callout:none; }
  .touch .on { background:var(--key); border-color:var(--key); color:#111; }
  .dpad { display:flex; gap:10px; touch-action:none; }       /* one area: slide your thumb between left and right */
  .dpad .pad-btn { width:min(80px, 20vw); height:88px; font-size:34px; }
  .face { display:grid; grid-template-columns:min(80px, 20vw) min(92px, 23vw); grid-template-rows:48px min(92px, 23vw); gap:10px; }
  .face .small { font-size:13px; border-radius:12px; }
  .face .small.on { background:var(--boost); border-color:var(--boost); }
  .face .gas { font-size:17px; border-radius:50%; }
  .face .brake { font-size:14px; border-radius:50%; align-self:end; height:min(80px, 20vw); }
  @media (pointer:coarse) {
    body { gap:8px; padding:8px 8px 0; }
    .help { display:none; }
    .pad { transform:scale(.7); transform-origin:bottom right; }  /* the on-picture key display */
    .touch { display:flex; width:min(96vw, 640px); justify-content:space-between; align-items:flex-end;
             margin-top:auto; padding-bottom:max(16px, env(safe-area-inset-bottom)); }
  }
  @media (pointer:coarse) and (orientation:landscape) {
    body { justify-content:center; padding-top:4px; }
    .screen { width:min(54vw, 94vh); }
    /* settings move to the top-left corner, above the steering pad */
    .bar { position:fixed; top:max(8px, env(safe-area-inset-top)); left:max(16px, env(safe-area-inset-left));
           width:calc(23vw - 16px); flex-direction:column; align-items:flex-start; font-size:12px; gap:6px; }
    .bar button { padding:2px 8px; }
    .touch { position:fixed; left:0; right:0; bottom:0; width:auto; margin:0; pointer-events:none;
             padding:0 max(16px, env(safe-area-inset-right)) max(16px, env(safe-area-inset-bottom)) max(16px, env(safe-area-inset-left)); }
    .touch > * { pointer-events:auto; }
  }
  .help { color:var(--muted); font-size:12px; text-align:center; }
</style></head><body>
<div class="screen">
  <canvas id="c" width="512" height="512"></canvas>  <!-- 512 px so recordings aren't tiny -->
  <div class="pad" aria-hidden="true">
    <div></div><div id="k0">&#9650;</div><div></div>
    <div id="k2">&#9664;</div><div id="k1">&#9660;</div><div id="k3">&#9654;</div>
    <div class="wide"><span id="k4">DRIFT</span><span id="k5">NITRO</span></div>
  </div>
  <div class="recdot" id="recdot" hidden>&#9679; REC <span id="rectime">0:00</span></div>
  <div class="msg" id="msg">Connecting&hellip;</div>
</div>
<div class="bar">
  <span><b id="fps">0.0</b> fps &middot; checkpoint <b id="ck">?</b></span>
  <span>steps <button data-cmd="steps-">&minus;</button> <b id="steps">?</b> <button data-cmd="steps+">+</button></span>
  <span>guidance <button data-cmd="guidance-">&minus;</button> <b id="guid">?</b> <button data-cmd="guidance+">+</button></span>
  <span><button id="music" hidden>&#9835; Music on</button> <button id="rec">&#9679; Rec</button> <button data-cmd="restart">Restart</button></span>
</div>
<div class="touch">
  <div class="dpad" id="dpad"><div class="pad-btn" data-key="2">&#9664;</div><div class="pad-btn" data-key="3">&#9654;</div></div>
  <div class="face">
    <div class="pad-btn small" data-key="4">DRIFT</div><div class="pad-btn small" data-key="5">NITRO</div>
    <div class="pad-btn brake" data-key="1">BRAKE</div><div class="pad-btn gas" data-key="0">GAS</div>
  </div>
</div>
<div class="help">Arrows drive &middot; space drift &middot; N nitro &middot; Backspace restart &middot; M music &middot; R record. Every frame is drawn by the model, not the game.</div>
<script>
const keys = [0,0,0,0,0,0,0,0];
const KEYMAP = { ArrowUp:0, ArrowDown:1, ArrowLeft:2, ArrowRight:3, " ":4, n:5, N:5 };
const ctx = document.getElementById("c").getContext("2d");
const msg = document.getElementById("msg");
let ws, lastSent = "";

function send(obj) { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); }
function sendKeys() { const s = keys.join(""); if (s !== lastSent) { lastSent = s; send({ keys }); } }
function setKey(i, on) {
  keys[i] = on ? 1 : 0; sendKeys();
  const el = document.getElementById("k" + i); if (el) el.classList.toggle("on", !!on);
  document.querySelectorAll('[data-key="' + i + '"]').forEach(b => b.classList.toggle("on", !!on));
}

addEventListener("keydown", e => {
  if (e.key in KEYMAP) { e.preventDefault(); setKey(KEYMAP[e.key], 1); }
  else if (e.key === "Backspace") { e.preventDefault(); send({ cmd: "restart" }); }
  else if (e.key === "r" || e.key === "R") toggleRec();
  else if (e.key === "m" || e.key === "M") toggleMusic();
  else if (e.key === "[") send({ cmd: "guidance-" }); else if (e.key === "]") send({ cmd: "guidance+" });
  else if (e.key === "-") send({ cmd: "steps-" }); else if (e.key === "=") send({ cmd: "steps+" });
});
addEventListener("keyup", e => { if (e.key in KEYMAP) { e.preventDefault(); setKey(KEYMAP[e.key], 0); } });
addEventListener("blur", () => keys.forEach((_, i) => setKey(i, 0)));  // don't leave keys stuck down

// Gamepad buttons. Each finger is tracked on its own, so you can hold GAS and steer at once.
const buzz = () => navigator.vibrate && navigator.vibrate(8);  // small tap feedback (Android only)
document.querySelectorAll(".face [data-key]").forEach(b => {
  const i = +b.dataset.key;
  b.addEventListener("pointerdown", e => { e.preventDefault(); b.setPointerCapture(e.pointerId); setKey(i, 1); buzz(); });
  ["pointerup", "pointercancel", "lostpointercapture"].forEach(t => b.addEventListener(t, () => setKey(i, 0)));
});
// Steering pad: one touch area, so you can slide your thumb from left to right without lifting it.
const dpad = document.getElementById("dpad");
function steer(e) {
  const r = dpad.getBoundingClientRect(), left = e.clientX < r.left + r.width / 2;
  if (keys[left ? 2 : 3] === 0) buzz();
  setKey(2, left); setKey(3, !left);
}
dpad.addEventListener("pointerdown", e => { e.preventDefault(); dpad.setPointerCapture(e.pointerId); steer(e); });
dpad.addEventListener("pointermove", e => { if (dpad.hasPointerCapture(e.pointerId)) steer(e); });
["pointerup", "pointercancel", "lostpointercapture"].forEach(t => dpad.addEventListener(t, () => { setKey(2, 0); setKey(3, 0); }));
addEventListener("contextmenu", e => e.preventDefault());  // no long-press menu while holding a button
document.querySelectorAll("[data-cmd]").forEach(b => b.addEventListener("click", () => { send({ cmd: b.dataset.cmd }); b.blur(); }));

// ---- Recording ----
// The browser records the canvas itself (MediaRecorder), so nothing extra runs on the
// server. While recording, the held keys are drawn into the picture so they end up in the
// video. Stopping saves the file: .mp4 on Safari, .webm on Chrome/Firefox/Android.
const rec = { mr: null, chunks: [], t0: 0, timer: null };
const recBtn = document.getElementById("rec"), recDot = document.getElementById("recdot");
recBtn.addEventListener("click", () => { toggleRec(); recBtn.blur(); });

function drawRecKeys() {
  const s = 34, g = 5, x = 12, y = ctx.canvas.height - 2 * s - g - 12;   // bottom-left corner
  const cells = [["\u25B2", 0, s + g, 0], ["\u25C0", 2, 0, s + g], ["\u25BC", 1, s + g, s + g], ["\u25B6", 3, 2 * (s + g), s + g]];
  ctx.font = "bold 16px ui-monospace, monospace"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
  for (const [label, i, dx, dy] of cells) {
    ctx.fillStyle = keys[i] ? "rgba(242,194,48,.95)" : "rgba(0,0,0,.45)";
    ctx.fillRect(x + dx, y + dy, s, s);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect(x + dx, y + dy, s, s);
    ctx.fillStyle = keys[i] ? "#111" : "#fff"; ctx.fillText(label, x + dx + s / 2, y + dy + s / 2 + 1);
  }
  const extra = [keys[4] && "DRIFT", keys[5] && "NITRO"].filter(Boolean).join(" ");
  if (extra) { ctx.fillStyle = "#5aa9ff"; ctx.textAlign = "left"; ctx.fillText(extra, x + 3 * (s + g) + 6, y + s + g + s / 2); }
}

function toggleRec() {
  if (rec.mr) { rec.mr.stop(); return; }
  const types = ["video/mp4;codecs=avc1", "video/mp4", "video/webm;codecs=vp9", "video/webm"];
  const type = window.MediaRecorder && types.find(t => MediaRecorder.isTypeSupported(t));
  if (!type || !ctx.canvas.captureStream) { alert("Sorry, this browser can't record video."); return; }
  const mr = new MediaRecorder(ctx.canvas.captureStream(30), { mimeType: type, videoBitsPerSecond: 6e6 });
  rec.chunks = [];
  mr.ondataavailable = e => { if (e.data.size) rec.chunks.push(e.data); };
  mr.onstop = () => {
    clearInterval(rec.timer); rec.mr = null;
    recBtn.classList.remove("on"); recBtn.innerHTML = "&#9679; Rec"; recDot.hidden = true;
    const blob = new Blob(rec.chunks, { type: type.split(";")[0] });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    const d = new Date(), two = n => String(n).padStart(2, "0");  // local time, e.g. tuxkart-wm-2026-10-26-20-15-36
    const stamp = [d.getFullYear(), two(d.getMonth() + 1), two(d.getDate()), two(d.getHours()), two(d.getMinutes()), two(d.getSeconds())].join("-");
    a.download = "tuxkart-wm-" + stamp + (type.includes("mp4") ? ".mp4" : ".webm");
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  };
  mr.start(1000);  // hand over data every second, so a long recording isn't held in one piece
  rec.mr = mr; rec.t0 = Date.now();
  recBtn.classList.add("on"); recBtn.innerHTML = "&#9632; Stop"; recDot.hidden = false;
  const t = document.getElementById("rectime");
  rec.timer = setInterval(() => { const s = Math.floor((Date.now() - rec.t0) / 1000); t.textContent = Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0"); }, 500);
}

// ---- Music: the track's music, looped with Web Audio so the loop is gapless. Browsers
// only allow sound after a key press or tap, so it starts on the first one. On by
// default; the choice is remembered in this browser.
const music = { on: true, ctx: null, gain: null, started: false };
const musicBtn = document.getElementById("music");
try { music.on = localStorage.getItem("tuxkart-music") !== "off"; } catch (e) {}
function showMusic() { musicBtn.innerHTML = music.on ? "&#9835; Music on" : "&#9835; Music off"; musicBtn.classList.toggle("on", music.on); }
async function startMusic() {
  if (music.started) return;
  music.started = true;
  try {
    music.ctx = new AudioContext();
    const data = await (await fetch("music.m4a")).arrayBuffer();
    const src = music.ctx.createBufferSource();
    src.buffer = await music.ctx.decodeAudioData(data);
    src.loop = true;
    music.gain = music.ctx.createGain();
    music.gain.gain.value = music.on ? 0.5 : 0;
    src.connect(music.gain).connect(music.ctx.destination);
    src.start();
  } catch (e) { musicBtn.hidden = true; }
}
function toggleMusic() {
  music.on = !music.on; showMusic();
  try { localStorage.setItem("tuxkart-music", music.on ? "on" : "off"); } catch (e) {}
  if (music.gain) music.gain.gain.setTargetAtTime(music.on ? 0.5 : 0, music.ctx.currentTime, 0.05);
  if (music.on) startMusic();
}
musicBtn.addEventListener("click", e => { e.stopPropagation(); toggleMusic(); if (music.ctx) music.ctx.resume(); musicBtn.blur(); });
["keydown", "pointerdown"].forEach(t => addEventListener(t, () => {
  if (music.on) startMusic(); if (music.ctx) music.ctx.resume();  // iOS suspends audio until a gesture
}, true));
fetch("music.m4a", { method: "HEAD" }).then(r => { if (r.ok) { musicBtn.hidden = false; showMusic(); } }).catch(() => {});

function connect() {
  ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + location.pathname.replace(/\/$/, "") + "/ws");
  ws.binaryType = "blob";
  ws.onopen = () => { msg.hidden = true; lastSent = ""; sendKeys(); };
  ws.onmessage = async e => {
    if (typeof e.data === "string") {
      const s = JSON.parse(e.data);
      if (s.error) { msg.textContent = s.error; msg.hidden = false; return; }
      document.getElementById("fps").textContent = s.fps.toFixed(1);
      document.getElementById("ck").textContent = s.ckpt;
      document.getElementById("steps").textContent = s.steps;
      document.getElementById("guid").textContent = s.guidance.toFixed(1);
      return;
    }
    const img = await createImageBitmap(e.data);
    const W = ctx.canvas.width;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, W, W); img.close();  // 128 or 256 px frames, scaled up to the canvas
    if (rec.mr) drawRecKeys();
  };
  ws.onclose = () => { if (msg.hidden) msg.textContent = "Disconnected. Reconnecting…"; msg.hidden = false; setTimeout(connect, 2000); };
}
connect();
</script>
</body></html>
"""


class Server:
    def __init__(self, game, fps=15, page=PAGE):
        self.game, self.html = game, page
        self.frame_time = 1 / fps                      # never faster than the 15 fps the model was trained on
        self.gpu = ThreadPoolExecutor(max_workers=1)  # all model work happens on one thread
        self.current = None                            # the websocket currently playing

    async def page(self, request):
        return web.Response(text=self.html, content_type="text/html")

    async def gpu_call(self, fn, *args):
        return await asyncio.get_running_loop().run_in_executor(self.gpu, fn, *args)

    async def socket(self, request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        if self.current is not None and not self.current.closed:
            await self.current.send_str(json.dumps({"error": "Someone else started playing in another tab."}))
            await self.current.close()
        self.current = ws
        n_keys = self.game.n_keys
        held = [0] * n_keys
        commands = []

        async def receive():
            async for m in ws:
                if m.type != WSMsgType.TEXT:
                    continue
                # A malformed message is skipped; letting it end this task would freeze the held keys.
                try:
                    data = json.loads(m.data)
                    if not isinstance(data, dict):
                        continue
                    if isinstance(data.get("keys"), list):
                        keys = data["keys"][:n_keys]
                        held[:] = [1 if k else 0 for k in keys] + [0] * (n_keys - len(keys))
                    if isinstance(data.get("cmd"), str):
                        commands.append(data["cmd"])
                except ValueError:
                    continue

        reader = asyncio.create_task(receive())
        g, fps, n = self.game, 0.0, 0
        deadline = time.time()                         # when the next frame is due
        try:
            await self.gpu_call(g.restart)
            while not ws.closed and self.current is ws:
                while commands:
                    cmd = commands.pop(0)
                    if cmd == "restart":
                        await self.gpu_call(g.restart)
                    elif cmd == "guidance+":
                        g.guidance = round(g.guidance + 0.5, 1)
                    elif cmd == "guidance-":
                        g.guidance = max(1.0, round(g.guidance - 0.5, 1))
                    elif cmd == "steps+":
                        g.steps = min(20, g.steps + 1)
                    elif cmd == "steps-":
                        g.steps = max(1, g.steps - 1)
                    elif hasattr(g, "command"):  # game-specific commands, e.g. MKDS's kart choice
                        await self.gpu_call(g.command, cmd)
                t0 = time.time()
                frame = await self.gpu_call(g.step, list(held))
                buf = io.BytesIO()
                Image.fromarray(frame).save(buf, format="JPEG", quality=92)
                await ws.send_bytes(buf.getvalue())
                # Each frame is 1/15 s of game time. If the GPU is faster than that, wait, so
                # the game runs at real speed instead of fast-forward.
                # Keep a running schedule (rather than waiting 1/15 s after each frame) so small
                # delays don't add up; if we fall behind, start the schedule again from now.
                deadline = max(deadline + self.frame_time, time.time() - self.frame_time)
                await asyncio.sleep(max(0.0, deadline - time.time()))
                fps = 0.9 * fps + 0.1 / max(time.time() - t0, 1e-3)
                n += 1
                if n % 5 == 1:
                    await ws.send_str(json.dumps({"fps": fps, "ckpt": g.ckpt_step, "steps": g.steps,
                                                  "guidance": g.guidance}))
        except (ConnectionResetError, RuntimeError):
            pass  # the browser went away
        finally:
            reader.cancel()
        return ws


STK_DATA = Path("third_party/pystk-data/data")


def track_music(track, cache=Path("data/web_cache")):
    """The track's music from the SuperTuxKart data (track.xml names a .music file that
    names the .ogg), converted once to AAC in .m4a, which every browser can decode
    (Safari can't decode Ogg Vorbis). None if the track or file isn't there."""
    import imageio_ffmpeg

    try:
        music = ET.parse(STK_DATA / "tracks" / track / "track.xml").getroot().get("music", "").split()[0]
        ogg = STK_DATA / "music" / ET.parse(STK_DATA / "music" / music).getroot().get("file")
    except (OSError, ET.ParseError, IndexError):
        return None
    out = cache / f"{ogg.stem}.m4a"
    if not out.exists() and ogg.exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(ogg),
                        "-c:a", "aac", "-b:a", "160k", str(out)], check=True)
    return out if out.exists() else None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", help="checkpoint (default: newest in runs/base-100k)")
    p.add_argument("--data", default="data/lighthouse_latents")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--start", choices=["anywhere", "line"], default="anywhere",
                   help="where sessions begin: anywhere on the lap, or just after the start/finish line")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--window", type=int, default=None,
                   help="frames the model sees, new one included (16 = 1s); default: its training clip length")
    p.add_argument("--host", nargs="+", default=["127.0.0.1"],
                   help="addresses to listen on: 127.0.0.1 = this machine only; add the machine's "
                        "Tailscale IP (tailscale ip -4) to reach it from your tailnet, and only there")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--fps", type=float, default=15, help="frame-rate cap; 15 = real game speed")
    p.add_argument("--track", default="lighthouse", help="whose music to play (the dataset's track)")
    p.add_argument("--no-music", action="store_true")
    args = p.parse_args()

    game = Game(args.ckpt, args.data, args.steps, args.guidance, args.start, args.window)
    print(f"checkpoint step {game.ckpt_step}, {len(game.starts):,} possible starting points", flush=True)
    server = Server(game, args.fps)
    app = web.Application()
    app.router.add_get("/", server.page)
    app.router.add_get("/ws", server.socket)
    music = None if args.no_music else track_music(args.track)
    if music:
        app.router.add_get("/music.m4a", lambda request: web.FileResponse(music, headers={"Content-Type": "audio/mp4"}))
        print(f"music: {music}", flush=True)
    web.run_app(app, host=args.host, port=args.port, print=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
