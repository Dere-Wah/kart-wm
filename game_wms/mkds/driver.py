"""Scripted driver for Mario Kart DS world-model data, modeled on game_wms.tuxkart.driver.

The driver switches between behavior modes every few seconds, so the data covers
states a clean racing line never visits:
    race       follow the CPU drivers' route, on one of its lanes
    wrong_way  turn around and drive the lap backwards
    wander     weave across the road, sometimes the wrong way
    edge       aim at the road edge: on Yoshi Falls scrape the outer wall, or the inner
               edge above the waterfall pool, where the kart sometimes drops in; on Moo
               Moo Farm scrape the fence on either side
    idle       coast, brake or reverse for a moment
    stop       brake to a standstill and sit there with nothing (or only steering)
               pressed for a few seconds; the base data never picks it, collect.py
               --focus does (FOCUS_MODE_MIX)
Random key bursts and stuck recovery (reverse out) apply on top. There is no rescue
key: when the kart falls off the course, Lakitu puts it back by himself. Where the
road edges and falls are depends on the track (TUNING).

Steering is the D-pad, so the driver computes an analog target and taps left/right
to match it on average (sigma-delta), like a player feathering the pad. Drifting
holds R through a sharp turn; item uses the Time Trial mushrooms.
"""
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from game_wms.mkds.track import ground_angle

# Dataset action layout, one 0/1 entry per key. up = A (accelerate), down = B
# (brake, reverse when stopped), drift = R, item = L.
ACTION_KEYS = ("up", "down", "left", "right", "drift", "item")
UP, DOWN, LEFT, RIGHT, DRIFT, ITEM = range(len(ACTION_KEYS))

MODES = ("race", "wrong_way", "wander", "edge", "idle", "stop")
RACE, WRONG_WAY, WANDER, EDGE, IDLE, STOP = range(len(MODES))
BASE_MODE_MIX = np.array([0.40, 0.20, 0.20, 0.13, 0.07, 0.0])
# The base data has the kart at rest with nothing pressed only 0.2% of the time (coasting
# from top speed takes over 3 s and idle rarely lasts that long), so a model trained on
# it creeps forward when you let go. Fine-tuning data for that: a third stopping.
FOCUS_MODE_MIX = np.array([0.30, 0.12, 0.12, 0.06, 0.05, 0.35])
# collect --focus shortcuts: mostly racing, so the kart is on a shortcut loop when it gets there.
SHORTCUT_MODE_MIX = np.array([0.75, 0.05, 0.10, 0.05, 0.05, 0.0])
MODE_SECONDS = {RACE: (5, 20), WRONG_WAY: (5, 15), WANDER: (3, 12), EDGE: (2, 6), IDLE: (0.5, 2), STOP: (3, 9)}
_MEAN_MODE_SECONDS = np.array([np.mean(MODE_SECONDS[m]) for m in range(len(MODES))])
STOPPED_SPEED = 0.3  # stop mode brakes until the kart is slower than this
# Per track (track.TRACKS):
#   race_lanes    route loops (track.Track.loops) the race mode picks from
#   road_offsets  sideways range wander keeps to, in track.Track half-widths (positive =
#                 right of the direction of the lap)
#   edge_offsets  {side: range} edge mode aims at
#   fallen_y      below this height the kart has fallen off the course
#   max_lookahead optional cap on Style.lookahead, for tracks with hairpins a long aim cuts
#                 into a rail
# Offsets were measured by driving the lap at fixed offsets.
TUNING = {
    # Loops 4-7 take the inner lane of the left hairpin (path 4), which drops a kart
    # without a mushroom into the water at the same spot every lap. The course circles
    # the waterfall pool: the inside (+) edge drops into the water past ~0.35, while the
    # outside (-) is a wall that a kart aiming 1.4 out only scrapes along. The road never
    # goes below y ~880; the river and the pool under the falls are ~520.
    "yoshi_falls": dict(race_lanes=(0, 1, 2, 3), road_offsets=(-0.9, 0.3),
                        edge_offsets={-1.0: (0.8, 1.5), 1.0: (0.35, 0.8)}, fallen_y=750.0),
    # A dirt road between fences at about +-0.5 (the checkpoint lines reach well past
    # them): aiming 0.9 out scrapes along a fence at a third of top speed, 1.6 out pins
    # the kart against it. Nothing to fall off; all four loops are fine.
    "moo_moo_farm": dict(race_lanes=(0, 1, 2, 3), road_offsets=(-0.4, 0.4),
                         edge_offsets={-1.0: (0.6, 1.2), 1.0: (0.6, 1.2)}, fallen_y=-np.inf),
    # Walled all the way round (no falls), with rails much closer than the checkpoint lines
    # suggest: driving at fixed offsets (game_wms.mkds.tune) the kart pins on the left rail
    # at ~-0.55 and the right at ~+0.8, and even 0.1 left of the route jams on the inner
    # rail of the hairpin at lap 0.45. Loops 2-3 take a line that jams at lap 0.37.
    # Aiming 375-500 ahead cuts that hairpin into its inner rail for good; 250 gets round.
    "waluigi_pinball": dict(race_lanes=(0, 1), road_offsets=(-0.15, 0.15),
                            edge_offsets={-1.0: (0.5, 1.0), 1.0: (0.7, 1.3)}, fallen_y=-np.inf,
                            max_lookahead=300.0),
    # Narrow streets and alleys: edge mode jams against walls beyond ~0.5 half-widths, and
    # lookahead past 300 cuts corners into them (and under ~200 misses the mud alley's gap).
    # Loops 2-3 are track.SHORTCUTS (mud alley, lawn-to-dock jump): they jam the bot often
    # enough that they're collected separately, with collect --focus shortcuts.
    "delfino_square": dict(race_lanes=(0, 1), road_offsets=(-0.2, 0.2),
                           edge_offsets={-1.0: (0.3, 0.5), 1.0: (0.3, 0.5)}, fallen_y=-np.inf,
                           max_lookahead=300.0),
}
# Stuck = moved less than STUCK_DISTANCE game units over the last STUCK_FRAMES steps.
# Top speed is about 7.5 units per game frame, 30 per step at 15 steps/s.
STUCK_FRAMES = 20
STUCK_DISTANCE = 60.0
# After a fall Lakitu holds the kart still for a few seconds, which must not count as
# stuck (reversing out of the respawn point drops the kart straight back in).
RESPAWN_STEPS = 60
TELEPORT_DISTANCE = 300.0
# Stuck again this soon after reversing out means the aim point is behind a wall (e.g. a
# hairpin's inner rail); then aim just ahead along the route for a while to get round it.
RESTUCK_STEPS = 60
ESCAPE_STEPS = 45
ESCAPE_LOOKAHEAD = 150.0


@dataclass
class Style:
    lookahead: float  # game units ahead along the route to aim at
    steer_gain: float
    throttle: float  # fraction of steps A is held once at speed
    steer_noise: float  # stddev of Ornstein-Uhlenbeck steering noise
    random_prob: float  # per-step chance of starting a random-key burst
    drift_prob: float  # chance of drifting into a sharp turn
    item_prob: float  # per-step chance of using a mushroom
    mode_mix: np.ndarray

    @classmethod
    def sample(cls, rng, mode_mix=BASE_MODE_MIX, items=False):
        """items: use the mushrooms often (2-8% of steps instead of 0-1%), so they're
        gone within seconds of the start, for targeted data on using them."""
        return cls(
            lookahead=rng.uniform(250, 500),
            steer_gain=rng.uniform(1.5, 4.0),
            throttle=rng.choice([1.0, rng.uniform(0.6, 1.0)]),
            steer_noise=rng.choice([0.0, rng.uniform(0.02, 0.15)]),
            random_prob=rng.choice([0.0, rng.uniform(0.002, 0.015)]),
            drift_prob=rng.uniform(0.0, 0.6),
            item_prob=rng.uniform(0.02, 0.08) if items else rng.uniform(0.0, 0.01),
            # Dirichlet needs positive weights; modes with zero weight stay at zero.
            mode_mix=np.where(mode_mix > 0, rng.dirichlet(20 * np.maximum(mode_mix, 1e-3)), 0.0),
        )

    def to_dict(self):
        return {k: v.tolist() if isinstance(v, np.ndarray) else float(v) for k, v in asdict(self).items()}


class Driver:
    def __init__(self, track, style, rng, fps, start_mode=None, lanes=None):
        """start_mode: the first mode (default race); STOP sits still where the kart is.
        lanes: the loops race mode picks from (default the track's race_lanes)."""
        self.track = track
        self.tune = TUNING[track.name]
        self.style = style
        self.rng = rng
        self.fps = fps
        self.race_lanes = tuple(lanes or self.tune["race_lanes"])
        self._pick_lane()
        self.ou = 0.0
        self.steer_acc = 0.0
        self.throttle_acc = 0.0
        self.burst_left = 0
        self.burst_keys = None
        self.drift_left = 0
        self.history = deque(maxlen=STUCK_FRAMES)
        self.cooldown = 0
        self.reverse_left = 0
        self.last_stuck = -10**9
        self.escape_left = 0
        self.lookahead = min(style.lookahead, self.tune.get("max_lookahead", np.inf))
        p = style.mode_mix / _MEAN_MODE_SECONDS
        self.switch_probs = p / p.sum()
        self.mode = RACE
        self.mode_left = self._mode_steps(RACE)
        self.wander_offset = 0.0
        self.wander_flip = False
        self.edge_side = 1.0
        self.edge_offset = 1.0
        self.idle_keys = None
        self.braking = False
        self.stop_steer = 0.0
        self.stopped_steps = self.stop_patience = 0
        if start_mode is not None:
            self._start_mode(start_mode, None)

    def _pick_lane(self):
        self.lane_index = int(self.rng.choice(self.race_lanes))
        self.lane = self.track.loops[self.lane_index]
        self.boosted = False

    def act(self, kart, step):
        keys = self._act(kart, step)
        # A shortcut that needs a mushroom: use one on reaching its boost point (once per pass).
        boost = self.track.boosts.get(self.lane_index) if self.mode == RACE else None
        if boost is not None:
            near = np.hypot(kart["location"][0] - boost[0], kart["location"][2] - boost[1]) < boost[2]
            if near and not self.boosted:
                keys[ITEM] = 1
                self.boosted = True
            elif not near and self.boosted and np.hypot(kart["location"][0] - boost[0], kart["location"][2] - boost[1]) > 3 * boost[2]:
                self.boosted = False  # left the area: arm it for the next lap
        return keys

    def _act(self, kart, step):
        """kart: Emulator.kart(). Returns the held keys as uint8 in ACTION_KEYS order."""
        self.mode_left -= 1
        if self.mode_left <= 0:
            self._start_mode(self.rng.choice(len(MODES), p=self.switch_probs), kart)
        if self.mode == IDLE:
            self.history.clear()
            return self.idle_keys.copy()
        if self.mode == STOP:
            self.history.clear()
            keys = np.zeros(len(ACTION_KEYS), np.uint8)
            if self.braking and kart["speed"] > STOPPED_SPEED:
                keys[DOWN] = 1  # B brakes; held at a standstill it would reverse, so let go then
            else:
                self.braking = False
                if self.rng.random() < self.stop_steer:
                    keys[self.rng.choice([LEFT, RIGHT])] = 1
                self.stopped_steps += 1
                # A mushroom launches the kart; sit still for a second or two first.
                keys[ITEM] = self.stopped_steps > self.stop_patience and self.rng.random() < self.style.item_prob
            return keys

        if self.reverse_left > 0:
            self.reverse_left -= 1
            return self._reverse_keys(kart)
        loc = kart["location"]
        if loc[1] < self.tune["fallen_y"] or (self.history and np.linalg.norm(loc - self.history[-1]) > TELEPORT_DISTANCE):
            self.history.clear()
            self.cooldown = RESPAWN_STEPS
        self.history.append(loc)
        self.cooldown = max(self.cooldown - 1, 0)
        full = len(self.history) == self.history.maxlen
        moved = np.linalg.norm(loc - self.history[0]) if full else np.inf
        if moved < STUCK_DISTANCE and step > 15 and self.cooldown == 0:
            if step - self.last_stuck < RESTUCK_STEPS:
                self.escape_left = ESCAPE_STEPS
            self.last_stuck = step
            self.history.clear()
            self.burst_left = self.drift_left = 0
            self.reverse_left = int(self.rng.integers(10, 25))
            self.cooldown = 30
            return self._reverse_keys(kart)

        if self.burst_left > 0:
            self.burst_left -= 1
            return self.burst_keys.copy()
        if self.rng.random() < self.style.random_prob:
            self.burst_left = int(self.rng.integers(4, 15))
            self.burst_keys = self._random_keys()
            return self.burst_keys.copy()

        keys = np.zeros(len(ACTION_KEYS), np.uint8)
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
        self.throttle_acc += self.style.throttle
        if kart["speed"] < 3.0:
            keys[UP] = 1
            self.throttle_acc = 0.0
        elif self.throttle_acc >= 0.5:
            keys[UP] = 1
            self.throttle_acc -= 1

        # A drift is a hop into the turn with R held until it straightens out.
        if self.drift_left == 0 and abs(angle) > 0.3 and kart["speed"] > 4 and self.rng.random() < self.style.drift_prob / 4:
            self.drift_left = int(self.rng.integers(8, 30))
        if self.drift_left > 0:
            self.drift_left -= 1
            keys[DRIFT] = 1
            keys[UP] = 1
            if abs(angle) < 0.05:
                self.drift_left = 0
        keys[ITEM] = self.rng.random() < self.style.item_prob
        return keys

    def _start_mode(self, mode, kart):
        self.mode = mode
        self.mode_left = self._mode_steps(mode)
        self.drift_left = 0
        if mode == RACE:
            self._pick_lane()
        elif mode == WANDER:
            self.wander_offset = self.rng.uniform(*self.tune["road_offsets"])
            self.wander_flip = self.rng.random() < 0.2
        elif mode == EDGE:
            self.edge_side = self.rng.choice([-1.0, 1.0])
            self.edge_offset = self.rng.uniform(*self.tune["edge_offsets"][self.edge_side])
        elif mode == STOP:
            self.braking = True
            self.stopped_steps = 0
            self.stop_patience = int(self.rng.integers(15, 45))
            self.stop_steer = self.rng.choice([0.0, 0.0, self.rng.uniform(0.05, 0.4)])
        elif mode == IDLE:
            self.idle_keys = np.zeros(len(ACTION_KEYS), np.uint8)
            choice = self.rng.integers(3)  # 0 coast, 1 brake/reverse, 2 reverse while turning
            if choice >= 1:
                self.idle_keys[DOWN] = 1
            if choice == 2:
                self.idle_keys[self.rng.choice([LEFT, RIGHT])] = 1

    def _mode_steps(self, mode):
        lo, hi = MODE_SECONDS[mode]
        return max(1, int(self.rng.uniform(lo, hi) * self.fps))

    def _aim_point(self, kart):
        """(x, z) the driver steers toward."""
        loc = kart["location"]
        if self.mode == WANDER:
            # Most of the course borders water, so wandering off anywhere means falling in
            # every few seconds. Wander across the road instead: aim beside the route at
            # a sideways offset that drifts between its edges, now and then turning back.
            self.wander_offset = np.clip(self.wander_offset + self.rng.normal(0, 0.08), *self.tune["road_offsets"])
            if self.rng.random() < 0.005:
                self.wander_flip = not self.wander_flip
        lane = self.lane if self.mode == RACE else self.track.main
        i, _, d = lane.nearest(loc)
        backwards = self.mode == WRONG_WAY or (self.mode == WANDER and self.wander_flip)
        escaping = self.escape_left > 0 and self.reverse_left == 0
        if escaping:
            self.escape_left -= 1
        target = lane.point_at(d + (-1 if backwards else 1) * (ESCAPE_LOOKAHEAD if escaping else self.lookahead))[[0, 2]]
        side = None if escaping else {EDGE: self.edge_side * self.edge_offset, WANDER: self.wander_offset}.get(self.mode)
        if side is not None:
            tan = lane.tangent(i)
            right = np.array([-tan[1], tan[0]])  # cross(tan, right) > 0
            target = target + side * self.track.half_width[i] * right
        return target

    def _reverse_keys(self, kart):
        """Hold B to reverse, steering opposite so the nose swings toward the aim point."""
        keys = np.zeros(len(ACTION_KEYS), np.uint8)
        keys[DOWN] = 1
        angle = self._heading_error(kart)
        if abs(angle) > 0.1:
            keys[LEFT if angle > 0 else RIGHT] = 1
        return keys

    def _random_keys(self):
        keys = np.zeros(len(ACTION_KEYS), np.uint8)
        keys[UP] = self.rng.random() < 0.6
        keys[DOWN] = self.rng.random() < 0.2
        keys[self.rng.choice([LEFT, RIGHT])] = self.rng.random() < 0.7
        keys[DRIFT] = self.rng.random() < 0.2
        return keys

    def _heading_error(self, kart):
        to = self._aim_point(kart) - kart["location"][[0, 2]]
        return ground_angle(kart["forward"][[0, 2]], to)

