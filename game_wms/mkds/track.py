"""A course's racing line and checkpoints, read from its file in the ROM.

The course archive (data/Course/<course>.carc, LZ10-compressed NARC; TRACKS) holds
course_map.nkm, whose sections include:
    EPOI/EPAT  the CPU drivers' route: points (x, y, z, radius) split into paths,
               each with up to 3 next/previous paths where the route forks
    CPOI       checkpoints: lines across the road, (x1, z1)-(x2, z2), in lap order
    KTPS       the start position

Yoshi Falls' route has two lanes for most of the lap, Moo Moo Farm's two short forks.
Track.loops lists the loops you get from picking one lane at each fork; distance along the lap is measured on
the first (main) loop. Coordinates are game units (fx32 / 4096), y up.
"""
import struct

import ndspy.lz10
import ndspy.narc
import ndspy.rom
import numpy as np

# Tracks with data collection: the course file, and the D-pad moves on the cup screen
# (from the Mushroom Cup; retro cups are the second row) and in the cup's track list.
TRACKS = {
    "yoshi_falls": dict(course="bank_course", cup=[], track=["DOWN"]),
    "moo_moo_farm": dict(course="old_momo_64", cup=["DOWN"], track=["DOWN"]),  # N64, Shell Cup
    "waluigi_pinball": dict(course="pinball_course", cup=["RIGHT"], track=["DOWN", "DOWN"]),  # Flower Cup
    "luigis_mansion": dict(course="mansion_course", cup=[], track=["DOWN", "DOWN", "DOWN"]),  # Mushroom Cup
    "delfino_square": dict(course="town_course", cup=["RIGHT"], track=["DOWN"]),  # Flower Cup
}


def _sections(nkm):
    hdr = struct.unpack_from("<H", nkm, 6)[0]
    offs = struct.unpack_from(f"<{(hdr - 8) // 4}I", nkm, 8)
    starts = [hdr + o for o in offs] + [len(nkm)]
    out = {}
    for a, b in zip(starts, starts[1:]):
        count = struct.unpack_from("<I", nkm, a + 4)[0]
        out[nkm[a:a + 4].decode()] = (nkm[a + 8:b], count, (b - a - 8) // max(count, 1))
    return out


def read_nkm(rom_path, track="yoshi_falls"):
    rom = ndspy.rom.NintendoDSRom.fromFile(str(rom_path))
    data = rom.getFileByName(f"data/Course/{TRACKS[track]['course']}.carc")
    narc = ndspy.narc.NARC(ndspy.lz10.decompress(data) if data[0] == 0x10 else data)
    return narc.getFileByName("course_map.nkm")


def extract(rom_path, track="yoshi_falls"):
    """Arrays describing the course: points (N, 4) x/y/z/radius, paths (P, 8) start,
    length, next x3, prev x3 (255 = none), checkpoints (C, 4) x1/z1/x2/z2, start (3,)."""
    sec = _sections(read_nkm(rom_path, track))
    raw, n, stride = sec["EPOI"]
    points = np.array([struct.unpack_from("<4i", raw, i * stride) for i in range(n)]) / 4096
    raw, n, stride = sec["EPAT"]
    paths = np.array([struct.unpack_from("<HH3B3B", raw, i * stride) for i in range(n)])
    raw, n, stride = sec["CPOI"]
    checkpoints = np.array([struct.unpack_from("<4i", raw, i * stride) for i in range(n)]) / 4096
    start = np.array(struct.unpack_from("<3i", sec["KTPS"][0], 0)) / 4096
    return dict(points=points.astype(np.float32), paths=paths.astype(np.int32),
                checkpoints=checkpoints.astype(np.float32), start=start.astype(np.float32))


class Loop:
    """A closed polyline of route points (N, 3), with distance along it."""

    def __init__(self, pts):
        self.pts = np.asarray(pts, np.float32)
        nxt = np.roll(self.pts, -1, 0)
        self.seg = (nxt - self.pts)[:, [0, 2]]
        self.seg_len = np.hypot(self.seg[:, 0], self.seg[:, 1])
        self.cum = np.concatenate([[0], np.cumsum(self.seg_len)]).astype(np.float32)
        self.length = float(self.cum[-1])

    def nearest(self, pos, height_weight=2.0):
        """(segment index, fraction along it, distance along the loop) of the point
        nearest pos in the ground plane. Height differences count height_weight times
        as much, so a point on a road above or below doesn't win."""
        p = np.asarray(pos, np.float32)
        a = self.pts[:, [0, 2]]
        t = np.clip(np.einsum("ij,ij->i", p[[0, 2]] - a, self.seg) / (self.seg_len ** 2 + 1e-6), 0, 1)
        q = a + t[:, None] * self.seg
        dist = np.linalg.norm(q - p[[0, 2]], axis=1) + height_weight * np.abs(self.pts[:, 1] - p[1])
        i = int(dist.argmin())
        return i, float(t[i]), float(self.cum[i] + t[i] * self.seg_len[i])

    def point_at(self, dist):
        d = dist % self.length
        i = min(int(np.searchsorted(self.cum, d, side="right")) - 1, len(self.pts) - 1)
        t = (d - self.cum[i]) / max(self.seg_len[i], 1e-6)
        return self.pts[i] + t * (np.roll(self.pts, -1, 0)[i] - self.pts[i])

    def tangent(self, i):
        return self.seg[i] / (self.seg_len[i] + 1e-6)


# Shortcuts the CPU routes never take, as extra loops: the main loop up to point `leave`,
# then these (x, y, z) waypoints, then the main loop again from point `rejoin`. Found on the
# course's collision map (course_collision.kcl): surfaces by type, heights by lookup.
# boost (x, z, radius): the driver uses a mushroom when it gets there on that loop.
SHORTCUTS = {
    "delfino_square": [
        # The mud alley across the pier's east loop (hidden by crates): pier road, grass,
        # heavy-offroad mud, grass, back onto the road heading west.
        # The gap in the pier wall is ~100 units wide, so come at it diagonally down its centre.
        dict(leave=44, rejoin=56, via=[(2150, 280, 1270), (2240, 280, 1350), (2300, 280, 1430), (2300, 280, 1540),
                                       (2254, 280, 1673), (2059, 280, 1881), (2010, 280, 1990), (2010, 280, 2140),
                                       (1990, 276, 2230)]),
        # Before the stone bridge: across the upper lawn (y 310), jump the water onto the
        # lower dock (y 260) and along it to the pier's east end.
        # Needs a mushroom fired on the lawn to clear the water onto the dock.
        dict(leave=36, rejoin=48, boost=(1737, 631, 200), via=[(1500, 310, 526), (1737, 310, 631), (1895, 310, 710), (2027, 260, 1015),
                                       (2290, 260, 1105), (2553, 270, 1142), (2764, 280, 1247)]),
    ],
}


class Track:
    def __init__(self, points, paths, checkpoints, start, name="yoshi_falls"):
        self.points, self.paths, self.checkpoints, self.start = points, paths, checkpoints, start
        self.name = name
        loops = self._loops()
        self.shortcuts, self.boosts = [], {}  # loop indices; loop index -> boost
        for sc in SHORTCUTS.get(name, []):
            m = loops[0]
            if "boost" in sc:
                self.boosts[len(loops)] = sc["boost"]
            self.shortcuts.append(len(loops))
            loops.append(np.vstack([m[:sc["leave"]], np.array(sc["via"], np.float64), m[sc["rejoin"]:]]))
        self.loops = [Loop(p) for p in loops]
        self.main = self.loops[0]
        self.length = self.main.length
        # Road half-width along the main loop, from the nearest checkpoint line (they
        # span the road, a little past its edges).
        mid = (self.checkpoints[:, :2] + self.checkpoints[:, 2:]) / 2
        half = np.hypot(*(self.checkpoints[:, :2] - self.checkpoints[:, 2:]).T) / 2
        d = np.linalg.norm(self.main.pts[:, None, [0, 2]] - mid[None], axis=2)
        self.half_width = half[d.argmin(1)].astype(np.float32)

    @classmethod
    def from_rom(cls, rom_path, track="yoshi_falls"):
        return cls(**extract(rom_path, track), name=track)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        return cls(d["points"], d["paths"], d["checkpoints"], d["start"], str(d["name"]) if "name" in d else "yoshi_falls")

    def save(self, path):
        np.savez(path, points=self.points, paths=self.paths, checkpoints=self.checkpoints, start=self.start, name=self.name)

    def _loops(self):
        """Every loop through the route graph from path 0, first choices first."""
        routes = []

        def walk(route):
            for j in (int(j) for j in self.paths[route[-1]][2:5] if j != 255):
                if j == 0:
                    routes.append(route)
                elif j not in route:
                    walk(route + [j])

        walk([0])
        return [np.vstack([self.points[s:s + n, :3] for s, n in (self.paths[p][:2] for p in route)])
                for route in routes]

    def relation(self, location, forward):
        """(lap distance, track_angle, track_offset) on the main loop: heading vs the
        direction of the lap (0 forward, +-pi backwards, positive = turned right) and
        signed distance from the line in road half-widths (positive = right)."""
        i, t, dist = self.main.nearest(location)
        tan = self.main.tangent(i)
        q = self.main.pts[i, [0, 2]] + t * self.main.seg[i]
        rel = np.asarray(location, np.float32)[[0, 2]] - q
        return dist, ground_angle(tan, np.asarray(forward)[[0, 2]]), float(cross(tan, rel) / self.half_width[i])


def cross(a, b):
    """Ground-plane cross product of (x, z) vectors, positive when b is to the right of
    a (checked by steering in the game: right turns from +x toward +z)."""
    return a[0] * b[1] - a[1] * b[0]


def ground_angle(a, b):
    """Signed angle from (x, z) vector a to b; positive = b is to the right."""
    return float(np.arctan2(cross(a, b), a[0] * b[0] + a[1] * b[1]))
