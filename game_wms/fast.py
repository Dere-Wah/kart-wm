"""Real-time frame generation with CUDA graphs: the same result as sample.generate for one
new frame, several times faster at batch 1.

Playing, each frame is one pass over the past frames (prefill) and a few denoising steps
of the new frame's 64 tokens (step_cached). At that size every GPU kernel is tiny, so the
time goes into Python launching ~5,000 of them one by one, not into the GPU running
them. A CUDA graph records the whole sequence once and replays it with a single launch.

Graphs need fixed shapes and fixed memory, which suits the player: every session starts
from N_CONTEXT past frames and the window is the model's training clip length, so after
the start every frame sees the same number of past frames. Inputs are copied into static
buffers before each replay and the output is copied out after.

    frame = FrameGraph(net, n_past=15, n_keys=6, steps=5)
    new = frame(past, keys)          # past (1, 15, C, H, W), keys (1, 16, n_keys) -> (1, C, H, W)
    decode = DecodeGraph(vae)
    image = decode(latents)          # (1, 16, 16, 16) bf16 -> (1, 3, 128, 128)
"""
import torch


class FrameGraph:
    """One new frame from n_past past frames (sample.generate with cache=True, guidance 1)."""

    def __init__(self, net, n_past, n_keys, steps, context_noise=0.1, kart=False, warmup=3):
        self.net, self.n_past = net, n_past
        dev = next(net.parameters()).device
        C, S = net.latent_channels, net.grid * net.patch
        self.past = torch.zeros(1, n_past, C, S, S, device=dev)
        self.keys = torch.zeros(1, n_past + 1, n_keys, device=dev)
        self.noise_past = torch.zeros_like(self.past)
        self.noise_new = torch.zeros(1, 1, C, S, S, device=dev)
        self.kart = torch.zeros(1, dtype=torch.long, device=dev) if kart else None
        self.ts = torch.linspace(1.0, 0.0, steps + 1, device=dev)
        self.context_noise, self.steps = context_noise, steps

        # Warm up on a side stream (cuBLAS/attention pick their kernels and allocate their
        # workspaces here, outside the capture), then record one frame.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                self._run()
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = self._run()

    @torch.no_grad()
    def _run(self):
        # The autocast weight cache must be off: cached casts made outside the graph
        # would be freed memory inside it.
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            n, cn = self.n_past, self.context_noise
            past_noisy = (1 - cn) * self.past + cn * self.noise_past
            t_past = torch.full((1, n), cn, device=self.past.device)
            kv = self.net.prefill(past_noisy, t_past, self.keys[:, :n], kart=self.kart)
            x = self.noise_new
            for i in range(self.steps):
                v = self.net.step_cached(x, self.ts[i].expand(1, 1), self.keys[:, n:], kv, kart=self.kart)
                x = x + (self.ts[i + 1] - self.ts[i]) * v
            return x[:, 0].float()

    def __call__(self, past, keys, kart=None, generator=None):
        """past (1, n_past, C, H, W) normalized latents, keys (1, n_past + 1, n_keys): the keys
        that made each past frame and the new one. Returns the new frame (1, C, H, W)."""
        self.past.copy_(past)
        self.keys.copy_(keys)
        if self.kart is not None:
            self.kart.copy_(kart)
        # Same draws, in the same order, as sample.generate: the past's noise, then the new frame's.
        self.noise_past.copy_(torch.randn(self.past.shape, device=self.past.device, generator=generator))
        self.noise_new.copy_(torch.randn(self.noise_new.shape, device=self.past.device, generator=generator))
        self.graph.replay()
        return self.out.clone()


class DecodeGraph:
    """The VAE decoder for one latent frame, as a CUDA graph."""

    def __init__(self, vae, latent_shape=(1, 16, 16, 16), warmup=3):
        self.vae = vae
        self.z = torch.zeros(latent_shape, device=next(vae.parameters()).device, dtype=torch.bfloat16)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(warmup):
                vae.decode(self.z).sample
        torch.cuda.current_stream().wait_stream(side)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.out = vae.decode(self.z).sample

    def __call__(self, z):
        self.z.copy_(z)
        self.graph.replay()
        return self.out.clone()
