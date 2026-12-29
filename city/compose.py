"""Draws everything that moves over the Blender plate and writes the frames.

    python compose.py PLATE_DIR BIRD_DIR FRAMES_DIR [--width 1200] [--only 0,40]

Everything is a function of the loop phase (0..1), so the animation repeats
without a seam. The data in the picture: one tower per active day (already in
the plate), one tail plume and one firework per merged pull request, one rising
ember per contribution.
"""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import flight as fl
from flight import smooth

ap = argparse.ArgumentParser()
ap.add_argument("plate")
ap.add_argument("bird")
ap.add_argument("out")
ap.add_argument("--width", type=int, default=1200)
ap.add_argument("--only", default="")
args = ap.parse_args()

HERE = Path(__file__).resolve().parent
PLATE, OUT = Path(args.plate), Path(args.out)
(OUT / "full").mkdir(parents=True, exist_ok=True)
(OUT / "small").mkdir(parents=True, exist_ok=True)
BIRD = Path(args.bird)
N = fl.FRAMES
TAU = 2 * math.pi

meta = json.loads((PLATE / "meta.json").read_text())

# ------------------------------------------------------------------ the plate
parts = {}
for part in OpenEXR.File(str(PLATE / "plate.exr")).parts:
    for name, channel in part.channels.items():
        parts[name] = np.asarray(channel.pixels)
plate = np.nan_to_num(parts["ViewLayer.Combined"][..., :3].astype(np.float32))
position = np.dstack([parts[f"ViewLayer.Position.{a}"] for a in "XYZ"]).astype(np.float32)
normal = np.dstack([parts[f"ViewLayer.Normal.{a}"] for a in "XYZ"]).astype(np.float32)
zpass = parts["ViewLayer.Depth.Z"]
H, W = zpass.shape
S = W / 1920.0  # pixel sizes below are written for a 1920 wide plate

cam = fl.Camera(meta, W)
CX, CY, CZ, F, HY = cam.CX, cam.CY, cam.CZ, cam.F, cam.HY
project, unproject = cam.project, cam.unproject

sky = zpass > 1e8
depth = np.where(sky, 1e9, position[..., 1] - CY).astype(np.float32)
water = (~sky) & (np.abs(position[..., 2]) < 0.012) & (position[..., 1] < -0.37)
shore_row = HY + F * CZ / (-CY)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)


# ------------------------------------------------------------------ drawing
def splat(buf, u, v, colour):
    """Adds points into buf with sub-pixel accuracy. colour is (N, C)."""
    h, w = buf.shape[:2]
    x0, y0 = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    ok = (x0 >= 0) & (x0 < w - 1) & (y0 >= 0) & (y0 < h - 1)
    if not ok.any():
        return
    x0, y0 = x0[ok], y0[ok]
    fx, fy = (u[ok] - x0).astype(np.float32), (v[ok] - y0).astype(np.float32)
    colour = colour[ok]
    i = y0 * w + x0
    index = np.concatenate([i, i + 1, i + w, i + w + 1])
    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    flat = buf.reshape(h * w, -1)
    for c in range(flat.shape[1]):
        flat[:, c] += np.bincount(index, weights=np.concatenate([colour[:, c] * k for k in weights]), minlength=h * w)


def visible(u, v, d, margin=0.3):
    iu, iv = np.clip(u.astype(np.int64), 0, W - 1), np.clip(v.astype(np.int64), 0, H - 1)
    return d < depth[iv, iu] + margin


def on_water(u, v):
    iu, iv = np.clip(u.astype(np.int64), 0, W - 1), np.clip(v.astype(np.int64), 0, H - 1)
    return water[iv, iu]


class Lights:
    """Additive points in the world, with their reflections in the river."""

    def __init__(self):
        self.sharp = np.zeros((H, W, 3), np.float32)
        self.mirror = np.zeros((H, W, 3), np.float32)

    def add(self, pts, colour, occlude=True, reflect=True):
        u, v, d = project(pts)
        colour = np.broadcast_to(colour, (len(pts), 3)).astype(np.float32)
        ok = d > 1
        if occlude:
            ok &= visible(u, v, d)
        splat(self.sharp, u[ok], v[ok], colour[ok])
        if reflect:
            u, v, d = project(pts * np.array([1, 1, -1.0]))
            ok = (d > 1) & on_water(u, v)
            splat(self.mirror, u[ok], v[ok], colour[ok])


def blur(img, sigma, down=1):
    if down > 1:
        small = cv2.resize(img, (img.shape[1] // down, img.shape[0] // down), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigma / down)
        return cv2.resize(small, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(img, (0, 0), sigma)


def bloom(img, threshold=0.0):
    b = np.maximum(img - threshold, 0)
    return (0.20 * blur(b, 2.5 * S) + 0.18 * blur(b, 8 * S, 2) + 0.15 * blur(b, 22 * S, 4)
            + 0.14 * blur(b, 60 * S, 8))


def star_glints(img):
    """Six-pointed glints on the brightest lamps, like a long exposure."""
    small = cv2.resize(np.maximum(img - 6.0, 0), (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    size = int(61 * S) | 1
    mid = size // 2
    acc = np.zeros_like(small)
    for angle in (8, 68, 128):
        k = np.zeros((size, size), np.float32)
        dx, dy = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for t in np.linspace(-mid, mid, size * 3):
            k[int(round(mid + dy * t * 0.98)), int(round(mid + dx * t * 0.98))] = math.exp(-abs(t) / (mid * 0.28))
        acc += cv2.filter2D(small, -1, k / k.sum())
    return cv2.resize(acc, (W, H), interpolation=cv2.INTER_LINEAR)


# ------------------------------------------------------------------ the still part of the picture
fog = ((1 - np.exp(-np.maximum(depth - 55, 0) / 160)) * (~sky) * (~water)).astype(np.float32)[..., None] * 0.8
base = plate * (1 - fog) + np.array([0.105, 0.052, 0.056], np.float32) * fog
base = base * 0.84  # the city sits back a little so the bird leads
base = base + bloom(base, 1.0) * 0.62 + star_glints(base) * 0.20

rs = np.random.default_rng(3)
stars_u, stars_v = rs.uniform(0, W - 1, 900), rs.uniform(0, HY * 0.58, 900)
keep = sky[stars_v.astype(int), stars_u.astype(int)]
stars_u, stars_v = stars_u[keep], stars_v[keep]
star_level = (rs.random(len(stars_u)) ** 4 * 0.42 + 0.025) * (1 - stars_v / (HY * 0.62))
star_off = rs.random(len(stars_u))

# half-size copies for lighting that only needs to be soft
pos_h = cv2.resize(position, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
nrm_h = cv2.resize(normal, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
solid_h = cv2.resize(((~sky) & (~water)).astype(np.uint8), (W // 2, H // 2), interpolation=cv2.INTER_NEAREST).astype(bool)
depth_h = cv2.resize(depth, (W // 2, H // 2), interpolation=cv2.INTER_NEAREST)
yh, xh = np.mgrid[0:H // 2, 0:W // 2].astype(np.float32) * 2

# ------------------------------------------------------------------ the phoenix (rendered by bird.py)
BITS = [np.load(BIRD / f"b{i:03d}.npz") for i in range(N)]
POINTS = np.stack([b["points"] for b in BITS]).astype(float)  # (frames, points, 3)
HEAT = BITS[0]["heat"].astype(float)
DEPTH = np.array([float(b["depth"]) for b in BITS])
COUNT = POINTS.shape[1]


def bird_layer(i):
    """Colour (premultiplied) and coverage of the bird, hidden where buildings stand in front of it."""
    rgba = np.asarray(OpenEXR.File(str(BIRD / f"b{i:03d}.exr")).channels()["RGBA"].pixels, np.float32)
    front = ((depth >= DEPTH[i] - 1.0) | water).astype(np.float32)
    rgba = rgba * cv2.GaussianBlur(front, (0, 0), 0.7)[..., None]
    return rgba[..., :3], rgba[..., 3]


FIRE_STOPS = [(0.0, (0.05, 0.004, 0.001)), (0.15, (0.20, 0.006, 0.001)), (0.36, (0.62, 0.022, 0.002)),
              (0.56, (1.25, 0.13, 0.004)), (0.76, (1.9, 0.48, 0.015)), (0.96, (2.6, 1.15, 0.12)), (1.2, (3.4, 2.5, 1.0))]
FIRE_X = np.array([s[0] for s in FIRE_STOPS])
FIRE_C = np.array([s[1] for s in FIRE_STOPS])


def fire(h):
    return np.stack([np.interp(h, FIRE_X, FIRE_C[:, i]) for i in range(3)], axis=-1)


def life_level(phase):
    """How brightly the bird shines on the world, 0..~3."""
    alive = 1 - smooth(0.61, 0.72, phase) + smooth(0.80, 0.955, phase)
    flare = math.exp(-((phase - 0.945) * 32) ** 2) + math.exp(-((phase - 0.615) * 40) ** 2)
    return float(np.clip(alive, 0, 1) + 1.6 * flare)


rng = np.random.default_rng(8)
R1, R2, R3 = rng.random(COUNT), rng.random(COUNT), rng.random(COUNT)
burst_dir = rng.normal(size=(COUNT, 3))
burst_dir /= np.linalg.norm(burst_dir, axis=1, keepdims=True)
newest = next((t for t in meta["towers"] if t["newest"]), {"x": 0, "y": 8, "top": 10})
CRADLE = np.array([newest["x"], newest["y"], newest["top"]], float)


def ash(lights, i):
    """The myth: burst, fall as ash, gather above today's tower, spiral up and be whole again."""
    phase = i / N
    burn = 0.600 + 0.085 * R1
    land = burn + 0.075 + 0.030 * R2
    lift = 0.772 + 0.045 * R3 + 0.020 * R1
    home = lift + 0.085
    live = (phase > burn) & (phase < home + 0.03)
    if not live.any():
        return
    pos = POINTS[i]
    s = cam.unit(DEPTH[i])
    colour = np.zeros((COUNT, 3))
    out = pos.copy()

    fall = live & (phase <= land)
    kf = np.clip((phase - burn) / (land - burn), 0, 1)
    spread = s * (0.5 + 2.2 * R2)
    drop = s * (1.3 + 2.1 * R3)
    fallen = pos + burst_dir * spread[:, None]
    fallen[:, 2] -= drop
    moving = pos + burst_dir * (spread * (1 - (1 - kf) ** 3))[:, None]
    moving[:, 2] -= drop * kf ** 2
    out[fall] = moving[fall]
    grey = smooth(0.2, 0.85, kf)[:, None]
    ember = fire(HEAT + 0.25 - 0.75 * kf) * (1 - grey) + np.array([0.20, 0.17, 0.16]) * (0.4 + R3)[:, None] * grey
    colour[fall] = (ember * (1 - 0.5 * kf)[:, None])[fall]

    cradle = CRADLE + burst_dir * np.array([0.3, 0.3, 0.18]) * (0.3 + R1)[:, None]
    wait = live & (phase > land) & (phase <= lift)
    kw = smooth(0, 1, (phase - land) / np.maximum(lift - land, 1e-3))
    drifting = fallen + (cradle - fallen) * kw[:, None]
    drifting[:, 0] += np.sin(kw * 6 + R1 * TAU) * s * 0.6 * np.sin(math.pi * kw)
    out[wait] = drifting[wait]
    colour[wait] = (fire(0.32 + 0.5 * kw) * np.where(R2 < 0.22, 0.55, 0.05)[:, None])[wait]

    rise = live & (phase > lift)
    kr = smooth(0, 1, (phase - lift) / (home - lift))
    spiral = cradle + (pos - cradle) * kr[:, None]
    centre = cam.centre(phase)
    axis = cradle[:, :2] + (centre[:2] - cradle[:, :2]) * kr[:, None]
    arm = spiral[:, :2] - axis
    angle = (1 - kr) ** 2 * 8.5
    swell = 1 + 0.45 * np.sin(math.pi * kr)
    spiral[:, 0] = axis[:, 0] + (np.cos(angle) * arm[:, 0] - np.sin(angle) * arm[:, 1]) * swell
    spiral[:, 1] = axis[:, 1] + (np.sin(angle) * arm[:, 0] + np.cos(angle) * arm[:, 1]) * swell
    out[rise] = spiral[rise]
    fade = (1 - smooth(home, home + 0.03, phase)) * (0.25 + 0.75 * kr)
    colour[rise] = (fire(1.15 - (1.15 - HEAT) * kr ** 2) * fade[:, None])[rise]

    jitter = burst_dir[::-1] * s * 0.09
    for offset, level in ((0.0, 0.95), (1.0, 0.55)):
        lights.add(out[live] + jitter[live] * offset, colour[live] * level, reflect=offset == 0.0)


# ------------------------------------------------------------------ flame trail (a picture that keeps flowing)
h2, w2 = H // 2, W // 2
gx, gy = np.meshgrid(np.arange(w2, dtype=np.float32), np.arange(h2, dtype=np.float32))


def curl(seed):
    r = np.random.default_rng(seed)
    n = cv2.resize(r.random((h2 // 24 + 2, w2 // 24 + 2)).astype(np.float32), (w2, h2), interpolation=cv2.INTER_CUBIC)
    dy, dx = np.gradient(cv2.GaussianBlur(n, (0, 0), 5 * S))
    peak = max(np.abs(dx).max(), np.abs(dy).max())
    return (dy / peak).astype(np.float32), (-dx / peak).astype(np.float32)


CURL_A, CURL_B = curl(21), curl(34)
COOLING = np.array([0.64, 0.47, 0.34], np.float32)  # a short wake that reddens as it ages


def step_flame(flame, phase, bird_rgb):
    ca, sa = math.cos(TAU * phase * 4), math.sin(TAU * phase * 4)
    flow_x = (CURL_A[0] * ca + CURL_B[0] * sa) * 2.0 * S
    flow_y = (CURL_A[1] * ca + CURL_B[1] * sa) * 2.0 * S
    v = fl.velocity(phase)
    drift_x = float(-v[0] * S / 2 / N * 0.22)
    drift_y = float(-v[1] * S / 2 / N * 0.22 - 2.5 * S)
    moved = cv2.remap(flame, gx - drift_x - flow_x, gy - drift_y - flow_y, cv2.INTER_LINEAR, borderValue=0)
    emit = cv2.resize(bird_rgb, (w2, h2), interpolation=cv2.INTER_AREA)
    return moved * COOLING + cv2.GaussianBlur(emit, (0, 0), 2.0 * S) * 0.15


# ------------------------------------------------------------------ one ember for every contribution
TOTAL = max(1, min(4000, meta["total"]))
em_off, em_r, em_q = rng.random(TOTAL), rng.random(TOTAL), rng.random(TOTAL)
em_rate = rng.integers(2, 5, TOTAL)
em_pick = rng.integers(0, COUNT, TOTAL)


def embers(lights, phase):
    for back, fade in ((0.0, 1.0), (0.006, 0.55), (0.012, 0.3)):  # a short streak
        p = phase - back
        age = np.mod(p * em_rate + em_off, 1.0)
        born = np.mod(p - age / em_rate, 1.0)
        living = (born < 0.61) | (born > 0.93)
        frame = np.floor(born * N).astype(int) % N
        pts = POINTS[frame, em_pick].copy()
        s = cam.unit(DEPTH[frame])
        pts[:, 0] += s * ((em_r - 0.5) * 2.8 * age + 0.35 * np.sin(age * 7 + em_q * TAU))
        pts[:, 2] += s * age * (0.8 + 2.4 * em_q)
        a = smooth(0, 0.08, age) * (1 - smooth(0.5, 1.0, age)) * living * fade
        lights.add(pts, fire(1.05 - age * 0.55) * (a * (0.9 + 1.3 * (em_q > 0.94)))[:, None])


# ------------------------------------------------------------------ city life
def wheel(lights, phase):
    w = meta["wheel"]
    turn = TAU * phase * 2 / 18
    centre = np.array([w["x"], w["y"], w["z"]])
    palette = np.array([(2.6, 1.0, 0.10), (2.4, 0.06, 0.10), (0.06, 1.1, 2.6), (2.6, 1.0, 0.10)])

    def ring_points(angles, radius):
        return centre + np.stack([radius * np.cos(angles), np.zeros_like(angles), radius * np.sin(angles)], axis=1)

    def tint(angles):
        m = np.mod(angles * 3 / TAU + phase * 3, 1.0) * 3
        i = m.astype(int)
        fr = (m - i)[:, None]
        return palette[i] * (1 - fr) + palette[i + 1] * fr

    for radius, count, level in ((w["r"], 1500, 1.15), (w["r"] * 0.93, 1100, 0.6), (w["r"] * 0.32, 300, 0.7)):
        a = np.linspace(0, TAU, count, endpoint=False) + turn
        lights.add(ring_points(a, radius), tint(a) * level)
    spokes = np.arange(18) * TAU / 18 + turn
    radii = np.linspace(0.06, 1.0, 130) * w["r"]
    a = np.repeat(spokes, len(radii))
    rr = np.tile(radii, len(spokes))
    lights.add(centre + np.stack([rr * np.cos(a), np.zeros_like(a), rr * np.sin(a)], axis=1), tint(a) * 0.20)
    jitter = np.random.default_rng(4).normal(0, 0.055, (18 * 70, 3)) * np.array([1, 0, 1])
    cars = ring_points(np.repeat(spokes, 70), w["r"] * 1.04) + jitter
    lights.add(cars, np.array([2.2, 1.7, 1.0]) * 0.55)
    lights.add(centre + jitter[:200] * 2.2, np.array([3.0, 2.2, 1.2]))


B = meta["bridge"]
B0, B1 = np.array(B["from"]), np.array(B["to"])
ACROSS = np.array([-(B1 - B0)[1], (B1 - B0)[0]]) / np.linalg.norm(B1 - B0)


def traffic(lights, phase):
    for lane, direction, colour in ((-0.38, 1, (3.2, 0.10, 0.04)), (0.38, -1, (3.0, 2.6, 1.9))):
        n = 17
        t = np.mod((np.arange(n) + np.random.default_rng(direction + 3).random(n) * 0.5 + direction * phase * 3) / n, 1.0) * 1.1
        for k in range(7):
            tt = t - direction * k * 0.0018
            xy = B0 + (B1 - B0) * tt[:, None] + ACROSS * lane
            z = 0.35 + (B["deck"] - 0.35) * np.minimum(1, tt / 0.13) + 0.13
            lights.add(np.column_stack([xy, z]), np.array(colour) * (1 - k / 8) * 0.7)


def boats(lights, phase):
    r = np.random.default_rng(12)
    for y, direction, spacing, start, tint in ((-6.5, 1, 34.0, 4.0, (2.8, 0.7, 0.12)), (-15.0, -1, 30.0, 17.0, (0.10, 1.3, 2.6))):
        hull = r.uniform(-1, 1, 220)
        level = r.uniform(0, 1, 220)
        wake = r.random(500) ** 1.5
        spread = r.normal(0, 1, 500)
        for i in range(-2, 3):
            x = start + i * spacing + direction * spacing * phase
            if abs(x) > 34:
                continue
            body = np.column_stack([x + hull * 1.05, np.full(220, y), 0.13 + 0.04 * (level > 0.5)])
            lights.add(body, np.array(tint) * 0.45)
            cabin = np.column_stack([x - direction * 0.15 + hull[:120] * 0.5, np.full(120, y), 0.30 + 0.16 * (level[:120] > 0.6)])
            lights.add(cabin, np.array([2.6, 2.0, 1.1]) * (level[:120] > 0.25)[:, None] * 0.55)
            lights.add(np.array([[x + direction * 0.3, y, 0.72]] * 6) + r.normal(0, 0.02, (6, 3)), np.array([3.0, 3.0, 3.0]))
            trail = np.column_stack([x - direction * (1.05 + wake * 4.5), y + spread * 0.10 * (0.4 + wake * 2), np.full(500, 0.012)])
            lights.add(trail, np.array([0.30, 0.42, 0.62]) * ((1 - wake) * 0.7)[:, None], reflect=False)


def beacons(lights, phase):
    pts = np.array(meta["beacons"])
    off = np.random.default_rng(6).random(len(pts))
    on = np.clip(np.sin(TAU * (phase * 6 + off)) * 3, 0, 1)
    for dx, dz in ((0, 0), (0.035, 0), (-0.035, 0), (0, 0.035), (0, -0.035)):
        lights.add(pts + np.array([dx, -0.05, dz]), np.array([3.2, 0.09, 0.05]) * on[:, None], reflect=False)


SPOTS = [(1560, 175), (940, 135), (1790, 330), (760, 265), (1340, 95), (1690, 80),
         (1010, 320), (1260, 215), (620, 330), (1470, 265), (1860, 190), (840, 120)]
BURSTS = [(2.6, 1.15, 0.12), (2.6, 0.08, 0.10), (0.10, 1.4, 2.7), (2.2, 2.0, 1.6), (0.08, 2.2, 0.9), (2.5, 0.12, 0.9)]


def fireworks(lights, phase):
    count = min(len(SPOTS), meta["merged"])
    for i in range(count):
        r = np.random.default_rng(100 + i)
        start = (0.03 + i / max(count, 1)) % 1.0
        age = (phase - start) % 1.0
        d = 108.0
        target = unproject(SPOTS[i][0], SPOTS[i][1], d)
        size = 135 * S * d / F
        colour = np.array(BURSTS[i % len(BURSTS)])
        lead = 0.055
        if age < lead:  # the rocket going up
            k = age / lead
            tail_k = np.clip(k - r.random(90) * 0.3, 0, 1)
            pts = np.tile(target, (90, 1))
            pts[:, 2] = 1.0 + (target[2] - 1.0) * (1 - (1 - tail_k) ** 2)
            # dims as it climbs, or the sparks pile up into a white ball at the top
            lights.add(pts, np.array([1.6, 0.9, 0.35]) * ((tail_k / max(k, 1e-3)) ** 6)[:, None] * 0.3 * (1.04 - k), reflect=False)
            continue
        a = (age - lead) / 0.23
        if a >= 1:
            continue
        dirs = r.normal(size=(330, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        speed = 0.82 + 0.25 * r.random((330, 1))
        for k in range(11):  # streaks behind each spark
            b = max(0.0, a - k * 0.022)
            reach = size * (1 - math.exp(-4.2 * b))
            pts = target + dirs * speed * reach
            pts[:, 2] -= size * 0.55 * b * b
            glitter = np.where(r.random(330) < 0.2 * a, 2.0, 1.0)[:, None]
            hot = max(0.0, 1 - a * 4)
            level = (1 - a) ** 1.4 * (1 - k / 11) ** 1.6 * 1.15 * min(1.0, 0.05 + a * 9)
            lights.add(pts, (colour * (1 - hot) + np.array([3.2, 2.9, 2.4]) * hot) * level * glitter, reflect=(k < 4))


SEARCH = [((-9.0, 27.0, 3.0), -0.42, 0.30, 0.0), ((7.0, 33.0, 3.0), 0.10, 0.36, 0.37), ((27.0, 24.0, 3.0), 0.46, 0.28, 0.71)]


def searchlights(phase):
    acc = np.zeros((h2, w2), np.float32)
    for src, lean, swing, off in SEARCH:
        u, v, d = project(np.array([src]))
        dx, dy = xh - u[0], v[0] - yh
        angle = np.arctan2(dx, np.maximum(dy, 1))
        r = np.hypot(dx, dy)
        diff = angle - (lean + swing * math.sin(TAU * (phase + off)))
        width = 0.016 + 6.0 * S / np.maximum(r, 30)
        beam = np.exp(-(diff / width) ** 2) * np.exp(-r / (760 * S)) * (dy > 0) * (depth_h > d[0])
        acc += beam.astype(np.float32)
    return cv2.resize(acc, (W, H))[..., None] * np.array([0.050, 0.070, 0.115], np.float32)


def relight(pos, level):
    """The bird's own light falling on the buildings near it."""
    diff = pos.astype(np.float32) - pos_h
    d2 = np.sum(diff * diff, axis=2)
    facing = np.clip(np.sum(diff * nrm_h, axis=2) / np.sqrt(d2 + 1e-3), 0, 1)
    add = level * 3.6 / (1 + d2 / 34.0) * (0.12 + 0.88 * facing) * 0.085 * solid_h
    add = cv2.resize(add.astype(np.float32), (W, H))
    return add[..., None] * np.array([1.0, 0.38, 0.07], np.float32)


# ------------------------------------------------------------------ reflections that move
wd = np.where(water, depth, 60).astype(np.float32)
wx = np.where(water, position[..., 0], 0).astype(np.float32)
near = np.clip((yy - shore_row) / (H - shore_row), 0, 1).astype(np.float32)


def ripple(phase):
    wave = (np.sin(wd * 2.1 - TAU * phase * 6 + wx * 0.45) + 0.6 * np.sin(wd * 5.3 + TAU * phase * 9 + wx * 1.7)
            + 0.4 * np.sin(wd * 1.1 + TAU * phase * 4 - wx * 1.1))
    amp = (0.6 + 2.6 * near) * S
    map_x = xx + wave * amp
    map_y = yy + amp * 0.75 * np.sin(wd * 3.4 - TAU * phase * 7 + wx * 0.9)
    return map_x.astype(np.float32), map_y.astype(np.float32), wave


# ------------------------------------------------------------------ words
def font_file(weight):
    return str(HERE / "fonts" / f"Archivo-{weight}.ttf")


def words(width, height, name_px, left, top):
    k = 2  # draw large, then shrink, for clean edges
    img = Image.new("RGBA", (width * k, height * k), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    name_font = ImageFont.truetype(font_file(800), name_px * k)
    draw.text((left * k, (top + name_px) * k), "Ashish Vegesna", font=name_font, fill=(248, 243, 235, 255), anchor="ls")
    img = img.resize((width, height), Image.LANCZOS)
    alpha = img.split()[3]
    shade = alpha.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(name_px * 0.22))
    under = Image.new("RGBA", img.size, (2, 5, 18, 0))
    under.putalpha(shade.point(lambda a: int(min(255, a * 1.25))))
    under.alpha_composite(img)
    arr = np.asarray(under).astype(np.float32) / 255
    return arr[..., :3][..., ::-1], arr[..., 3:]


OW, OH = args.width, args.width * 9 // 16
TEXT = words(OW, OH, round(OW * 0.042), round(OW * 0.032), round(OW * 0.028))
SW, SH = 900, 506
TEXT_SMALL = words(SW, SH, 54, 28, 24)

vign = 1 - 0.30 * np.clip(np.hypot((xx - W * 0.52) / (W * 0.62), (yy - H * 0.55) / (H * 0.70)) - 0.45, 0, 1) ** 1.6
vign = vign.astype(np.float32)[..., None]


def develop(hdr):
    x = np.maximum(hdr * 1.04, 0)
    y = np.clip((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    y = np.power(y, 1 / 2.2, dtype=np.float32) * vign
    lum = (y @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    return np.clip((lum + (y - lum) * 1.10 - 0.5) * 1.07 + 0.49, 0, 1)


# ------------------------------------------------------------------ frames
def render(i, flame, bird_rgb, cover):
    phase = i / N
    level = life_level(phase)
    mx, my, wave = ripple(phase)
    centre = cam.centre(phase)

    still = base.copy()
    splat(still, stars_u, stars_v, (star_level * (0.65 + 0.35 * np.sin(TAU * (phase * 5 + star_off))))[:, None]
          * np.array([0.8, 0.9, 1.1]))
    still += searchlights(phase)
    wet = cv2.remap(still, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    wet = cv2.blur(wet, (1, 3))
    hdr = np.where(water[..., None], wet, still)
    hdr += relight(centre, level)

    # the bird, with a little shade behind it so that it stands off the bright city
    soft = blur(cover, 26 * S, 4)
    hdr *= (1 - 0.42 * np.clip(soft * 1.4, 0, 1))[..., None]
    trail = cv2.resize(flame, (W, H), interpolation=cv2.INTER_LINEAR)
    hdr = hdr * (1 - cover[..., None] * 0.96) + bird_rgb * 0.96 + trail * (1 - cover[..., None]) * 0.46

    lights = Lights()
    wheel(lights, phase)
    traffic(lights, phase)
    boats(lights, phase)
    beacons(lights, phase)
    fireworks(lights, phase)
    ash(lights, i)
    embers(lights, phase)
    sharp = cv2.GaussianBlur(lights.sharp, (0, 0), 0.6 * S)
    hdr += sharp

    # reflections: the bird flipped about the waterline below it, and the small lights
    waterline = HY + F * CZ / DEPTH[i]
    shine = bird_rgb + trail * 0.6
    mirrored = cv2.remap(shine, xx, (2 * waterline - yy).astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    mirrored *= (yy > waterline)[..., None]
    reflected = lights.mirror + mirrored * 0.52
    reflected = cv2.blur(reflected, (3, max(3, int(9 * S)))) * 0.8 + blur(reflected, 5 * S) * 0.5
    reflected = cv2.remap(reflected, mx, my, cv2.INTER_LINEAR)
    hdr += reflected * water[..., None]

    # the glow of the bird in the hazy air, and its long streak on the river
    u_b, v_b, _ = project(centre[None, :])
    halo = np.exp(-(((xx - u_b[0]) / (330 * S)) ** 2 + ((yy - v_b[0]) / (270 * S)) ** 2))
    hdr += (halo * level * 0.028).astype(np.float32)[..., None] * np.array([1.0, 0.30, 0.05], np.float32)
    pillar = np.exp(-((xx - u_b[0] + wave * 14 * S) / (130 * S)) ** 2) * np.clip(1.15 - near, 0, 1) * water
    pillar *= np.clip(0.55 + 0.45 * np.sin(wd * 6.5 - TAU * phase * 8 + wx * 2.2), 0, 1)
    hdr += (pillar * level * 0.22).astype(np.float32)[..., None] * np.array([1.0, 0.33, 0.04], np.float32)

    hdr += bloom(sharp + reflected * 0.5 * water[..., None]) * 0.95 + bloom(np.maximum(bird_rgb - 0.30, 0)) * 0.9
    return develop(hdr.astype(np.float32))


def save(path, img, size, text):
    out = cv2.resize(img, size, interpolation=cv2.INTER_AREA)[..., ::-1]  # OpenCV writes blue first
    rgb, a = text
    out = out * (1 - a) + rgb * a
    cv2.imwrite(str(path), (out * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])


wanted = [int(x) for x in args.only.split(",")] if args.only else list(range(N))
last = max(wanted)
flame = np.zeros((h2, w2, 3), np.float32)
for i in range(-16, last + 1):  # a few frames of run-up, so the trail already flows at frame 0
    k = i % N
    bird_rgb, cover = bird_layer(k)
    flame = step_flame(flame, k / N, bird_rgb)
    if i >= 0 and i in wanted:
        img = render(i, flame, bird_rgb, cover)
        save(OUT / "full" / f"f{i:03d}.png", img, (OW, OH), TEXT)
        save(OUT / "small" / f"f{i:03d}.png", img, (SW, SH), TEXT_SMALL)
print("frames written to", OUT)
