"""Scripted driver for collecting world-model data, with tunable noise.

pystk does not expose the actions its built-in AI takes, so to get action
labels for every frame we drive the player kart ourselves.

A world model rolled out autoregressively drifts into states a clean racing
line never visits, so the driver switches between behavior modes every few
seconds to cover them:
    race       follow the track centerline
    wrong_way  turn around and drive the track backwards
    wander     follow a randomly drifting heading wherever it leads
    edge       aim past the track edge to hit walls, trees and barriers
    idle       coast, brake or reverse for a moment
Random key bursts and stuck recovery (reverse out, then rescue) apply on top.

Actions are keyboard keys, so a trained model can be played with a keyboard.
The driver computes analog steering/throttle targets and taps keys to match
them on average (sigma-delta modulation), like a player feathering the arrows.
"""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

# Fixed action layout used throughout the dataset: one 0/1 entry per key.
ACTION_KEYS = ("up", "down", "left", "right", "drift", "nitro", "fire", "rescue")
UP, DOWN, LEFT, RIGHT, DRIFT, NITRO, FIRE, RESCUE = range(len(ACTION_KEYS))

MODES = ("race", "wrong_way", "wander", "edge", "idle")
RACE, WRONG_WAY, WANDER, EDGE, IDLE = range(len(MODES))
BASE_MODE_MIX = np.array([0.40, 0.20, 0.20, 0.13, 0.07])  # target fraction of time in each mode
MODE_SECONDS = {RACE: (5, 20), WRONG_WAY: (5, 15), WANDER: (3, 12), EDGE: (2, 6), IDLE: (0.5, 2)}
_MEAN_MODE_SECONDS = np.array([np.mean(MODE_SECONDS[m]) for m in range(len(MODES))])
# Stuck = moved less than STUCK_DISTANCE metres over the last STUCK_FRAMES steps.
STUCK_FRAMES = 20
STUCK_DISTANCE = 1.5


@dataclass
class Style:
    lookahead: float  # metres ahead along the centerline to aim at
    steer_gain: float
    throttle: float  # fraction of steps the up key is held once at speed
    steer_noise: float  # stddev of Ornstein-Uhlenbeck steering noise
    random_prob: float  # per-step chance of starting a random-key burst
    drift_prob: float  # chance of drifting while in a sharp turn
    nitro_prob: float
    fire_prob: float
    mode_mix: np.ndarray  # target fraction of time spent in each of MODES

    @classmethod
    def sample(cls, rng):
        return cls(
            lookahead=rng.uniform(6, 20),
            steer_gain=rng.uniform(1.5, 4.0),
            throttle=rng.choice([1.0, rng.uniform(0.6, 1.0)]),
            steer_noise=rng.choice([0.0, rng.uniform(0.05, 0.4)]),
            random_prob=rng.choice([0.0, rng.uniform(0.005, 0.03)]),
            drift_prob=rng.uniform(0.0, 0.5),
            nitro_prob=rng.uniform(0.0, 0.05),
            fire_prob=rng.uniform(0.0, 0.1),
            mode_mix=rng.dirichlet(20 * BASE_MODE_MIX),
        )

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else float(v) for k, v in asdict(self).items()}


class Driver:
    def __init__(self, track, style, rng, fps):
        self.style = style
        self.rng = rng
        self.fps = fps
        nodes = np.asarray(track.path_nodes, dtype=np.float32)  # (N, 2, 3) segment start/end
        self.seg_start = nodes[:, 0]
        self.seg_end = nodes[:, 1]
        self.seg_dist = np.asarray(track.path_distance, dtype=np.float32)  # (N, 2)
        self.seg_width = np.asarray(track.path_width, dtype=np.float32)[:, 0]
        self.track_length = float(track.length)
        self.ou = 0.0
        self.steer_acc = 0.0
        self.throttle_acc = 0.0
        self.burst_left = 0
        self.burst_keys = None
        self.history = deque(maxlen=STUCK_FRAMES)
        self.cooldown = 0
        self.reverse_left = 0
        self.reverse_tries = 0
        # Modes last different lengths, so pick short ones more often to hit mode_mix in time.
        p = style.mode_mix / _MEAN_MODE_SECONDS
        self.switch_probs = p / p.sum()
        # Every episode starts racing so the opening frames look like a normal start.
        self.mode = RACE
        self.mode_left = self._mode_steps(RACE)
        self.wander_heading = 0.0
        self.edge_side = 1.0
        self.edge_offset = 1.0
        self.idle_keys = None

    def act(self, kart, step):
        """Return the pressed keys as a uint8 vector in ACTION_KEYS order."""
        speed = float(np.linalg.norm(kart.velocity))
        self.mode_left -= 1
        if self.mode_left <= 0:
            self._start_mode(self.rng.choice(len(MODES), p=self.switch_probs), kart)
        if self.mode == IDLE:
            self.history.clear()
            return self.idle_keys.copy()

        # Stuck recovery, checked before bursts so a burst can't keep us pinned to a
        # wall: back away like a player would, and rescue if that keeps failing.
        if self.reverse_left > 0:
            self.reverse_left -= 1
            return self._reverse_keys(kart)
        # Judge "stuck" by lack of progress rather than speed: a kart grinding along a
        # fence can keep 1-3 m/s indefinitely without going anywhere.
        loc = np.asarray(kart.location, dtype=np.float32)
        self.history.append(loc)
        self.cooldown = max(self.cooldown - 1, 0)
        moved = np.linalg.norm(loc - self.history[0]) if len(self.history) == self.history.maxlen else np.inf
        if moved > 10.0:
            self.reverse_tries = 0
        if moved < STUCK_DISTANCE and step > 15 and self.cooldown == 0:
            self.history.clear()
            self.burst_left = 0
            if self.reverse_tries >= 3:
                self.reverse_tries = 0
                self.cooldown = 45  # the rescue animation leaves the kart still for ~3s
                keys = np.zeros(len(ACTION_KEYS), dtype=np.uint8)
                keys[RESCUE] = 1
                return keys
            self.reverse_tries += 1
            self.reverse_left = 19
            return self._reverse_keys(kart)

        if self.burst_left > 0:
            self.burst_left -= 1
            return self.burst_keys.copy()
        if self.rng.random() < self.style.random_prob:
            self.burst_left = int(self.rng.integers(5, 30))
            self.burst_keys = self._random_keys()
            return self.burst_keys.copy()

        keys = np.zeros(len(ACTION_KEYS), dtype=np.uint8)
        angle = self._heading_error(kart)
        self.ou += -0.15 * self.ou + self.style.steer_noise * self.rng.normal()
        steer = np.clip(self.style.steer_gain * angle + self.ou, -1, 1)

        self.steer_acc = np.clip(self.steer_acc + steer, -1, 1)
        if self.steer_acc >= 0.5:
            keys[RIGHT] = 1
            self.steer_acc -= 1
        elif self.steer_acc <= -0.5:
            keys[LEFT] = 1
            self.steer_acc += 1
        # Feathering up from a standstill never gets the kart moving (STK needs the key
        # held to launch), so floor it when slow and only feather once up to speed.
        self.throttle_acc += self.style.throttle
        if speed < 8.0:
            keys[UP] = 1
            self.throttle_acc = 0.0
        elif self.throttle_acc >= 0.5:
            keys[UP] = 1
            self.throttle_acc -= 1

        sharp = abs(angle) > 0.35
        keys[DRIFT] = sharp and self.rng.random() < self.style.drift_prob
        keys[NITRO] = self.rng.random() < self.style.nitro_prob
        keys[FIRE] = kart.powerup.type != kart.powerup.type.NOTHING and self.rng.random() < self.style.fire_prob
        return keys

    def track_relation(self, kart):
        """(angle, offset): kart heading relative to the track direction (0 = forward,
        +-pi = backwards) and lateral distance from the centerline in half-widths
        (|offset| > 1 is off the track)."""
        loc = np.asarray(kart.location, dtype=np.float32)
        i = self._segment(self.lap_distance(kart))
        tangent = self.seg_end[i] - self.seg_start[i]
        fwd = np.asarray(kart.front, dtype=np.float32) - loc
        rel = loc - self.seg_start[i]
        t = np.hypot(tangent[0], tangent[2]) + 1e-6
        offset = (tangent[2] * rel[0] - tangent[0] * rel[2]) / t / (self.seg_width[i] / 2 + 1e-6)
        return _ground_angle(fwd, tangent), float(offset)

    def lap_distance(self, kart):
        """Position along the lap. STK reports exactly 0 when it can't place the kart
        on the track (often when off-road), so fall back to the nearest centerline point."""
        d = float(kart.distance_down_track)
        if d != 0.0:
            return d
        loc = np.asarray(kart.location, dtype=np.float32)
        seg = self.seg_end - self.seg_start
        t = np.clip(np.einsum("ij,ij->i", loc - self.seg_start, seg) / (np.einsum("ij,ij->i", seg, seg) + 1e-6), 0, 1)
        dist = np.linalg.norm(self.seg_start + t[:, None] * seg - loc, axis=1)
        i = int(np.argmin(dist))
        return float(self.seg_dist[i, 0] + t[i] * (self.seg_dist[i, 1] - self.seg_dist[i, 0]))

    def _start_mode(self, mode, kart):
        self.mode = mode
        self.mode_left = self._mode_steps(mode)
        if mode == WANDER:
            fwd = np.asarray(kart.front, dtype=np.float32) - np.asarray(kart.location, dtype=np.float32)
            self.wander_heading = np.arctan2(fwd[0], fwd[2]) + self.rng.uniform(-np.pi / 2, np.pi / 2)
        elif mode == EDGE:
            self.edge_side = self.rng.choice([-1.0, 1.0])
            self.edge_offset = self.rng.uniform(1.2, 3.0)
        elif mode == IDLE:
            self.idle_keys = np.zeros(len(ACTION_KEYS), dtype=np.uint8)
            choice = self.rng.integers(3)  # 0 coast, 1 brake/reverse, 2 reverse while turning
            if choice >= 1:
                self.idle_keys[DOWN] = 1
            if choice == 2:
                self.idle_keys[self.rng.choice([LEFT, RIGHT])] = 1

    def _mode_steps(self, mode):
        lo, hi = MODE_SECONDS[mode]
        return max(1, int(self.rng.uniform(lo, hi) * self.fps))

    def _aim_point(self, kart):
        d = self.lap_distance(kart)
        if self.mode == WRONG_WAY:
            return self._point_at((d - self.style.lookahead) % self.track_length)
        if self.mode == WANDER:
            self.wander_heading += self.rng.normal(0, 0.05)
            if self.rng.random() < 0.02:
                self.wander_heading += self.rng.uniform(-np.pi, np.pi)
            loc = np.asarray(kart.location, dtype=np.float32)
            return loc + 20 * np.array([np.sin(self.wander_heading), 0, np.cos(self.wander_heading)], np.float32)
        target = self._point_at((d + self.style.lookahead) % self.track_length)
        if self.mode == EDGE:
            i = self._segment(d)
            tangent = self.seg_end[i] - self.seg_start[i]
            side = np.array([tangent[2], 0, -tangent[0]], np.float32)
            side /= np.linalg.norm(side) + 1e-6
            target = target + self.edge_side * self.edge_offset * self.seg_width[i] / 2 * side
        return target

    def _reverse_keys(self, kart):
        """Hold down to reverse, steering opposite so the nose swings toward the aim point."""
        keys = np.zeros(len(ACTION_KEYS), dtype=np.uint8)
        keys[DOWN] = 1
        angle = self._heading_error(kart)
        if abs(angle) > 0.1:
            keys[LEFT if angle > 0 else RIGHT] = 1
        return keys

    def _random_keys(self):
        keys = np.zeros(len(ACTION_KEYS), dtype=np.uint8)
        keys[UP] = self.rng.random() < 0.6
        keys[DOWN] = self.rng.random() < 0.2
        keys[self.rng.choice([LEFT, RIGHT])] = self.rng.random() < 0.7
        keys[DRIFT] = self.rng.random() < 0.2
        return keys

    def _heading_error(self, kart):
        """Signed angle in the ground plane from the kart's heading to the aim point."""
        loc = np.asarray(kart.location, dtype=np.float32)
        fwd = np.asarray(kart.front, dtype=np.float32) - loc
        return _ground_angle(fwd, self._aim_point(kart) - loc)

    def _segment(self, dist):
        return min(int(np.searchsorted(self.seg_dist[:, 1], dist)), len(self.seg_dist) - 1)

    def _point_at(self, dist):
        i = self._segment(dist)
        d0, d1 = self.seg_dist[i]
        t = np.clip((dist - d0) / max(d1 - d0, 1e-6), 0, 1)
        return self.seg_start[i] + t * (self.seg_end[i] - self.seg_start[i])


def _ground_angle(a, b):
    """Signed angle from a to b in the x-z plane (STK is y-up). Positive = b is to the right."""
    cross = a[2] * b[0] - a[0] * b[2]
    dot = a[0] * b[0] + a[2] * b[2]
    return float(np.arctan2(cross, dot))
