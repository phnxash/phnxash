"""The flight loop, shared by the bird renderer (bird.py) and the compositor (compose.py)."""
import numpy as np

PERIOD = 9.0
FPS = 12
FRAMES = int(PERIOD * FPS)
FLAPS = 8
PX_PER_UNIT = 80.0  # size of the bird on a 1920 wide frame

# (phase, u, v, distance) on a 1920x1080 frame
KEYS = [(0.00, 1330, 345, 40), (0.13, 1110, 385, 46), (0.25, 640, 420, 57), (0.36, 740, 440, 68),
        (0.47, 1150, 470, 58), (0.56, 1440, 350, 42), (0.63, 1220, 340, 40), (0.80, 1200, 340, 40),
        (0.90, 1240, 335, 40)]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def flight(phase):
    """Screen position and distance along the loop, as (..., 3)."""
    phase = np.mod(np.asarray(phase, float), 1.0)
    n = len(KEYS)
    times = np.array([k[0] for k in KEYS])
    vals = np.array([k[1:] for k in KEYS], float)
    i = np.searchsorted(times, phase, side="right") - 1
    t0, t1 = times[i], np.where(i + 1 < n, times[(i + 1) % n], 1.0)
    tm = np.where(i > 0, times[i - 1], times[-1] - 1)
    t2 = np.where(i + 2 < n, times[(i + 2) % n], times[(i + 2) % n] + 1)
    p0, p1 = vals[i - 1], vals[i]
    p2, p3 = vals[(i + 1) % n], vals[(i + 2) % n]
    h = t1 - t0
    s = ((phase - t0) / h)[..., None]
    m1 = (p2 - p0) / (t1 - tm)[..., None] * h[..., None]
    m2 = (p3 - p1) / (t2 - t0)[..., None] * h[..., None]
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * p1 + (s3 - 2 * s2 + s) * m1 + (-2 * s3 + 3 * s2) * p2 + (s3 - s2) * m2


def velocity(phase):
    a, b = flight(np.asarray(phase) - 0.012), flight(np.asarray(phase) + 0.012)
    return (b - a) / 0.024  # pixels (1920 frame) per loop


def burnt(phase):
    """How much of the bird's body has burnt away, 0..1."""
    return float(smooth(0.600, 0.695, phase) - smooth(0.855, 0.950, phase))


class Camera:
    def __init__(self, meta, width):
        self.W, self.H = width, width * 9 // 16
        self.S = width / 1920.0
        self.CX, self.CY, self.CZ = meta["camera"]["pos"]
        self.F = meta["camera"]["focal"] * width
        self.HY = meta["camera"]["horizon"] * self.H

    def project(self, p):
        d = p[:, 1] - self.CY
        return self.W / 2 + self.F * (p[:, 0] - self.CX) / d, self.HY - self.F * (p[:, 2] - self.CZ) / d, d

    def unproject(self, u, v, d):
        """u, v given on a 1920x1080 frame."""
        u, v, d = np.broadcast_arrays(np.asarray(u, float) * self.S, np.asarray(v, float) * self.S, np.asarray(d, float))
        return np.stack([self.CX + (u - self.W / 2) * d / self.F, self.CY + d,
                         self.CZ - (v - self.HY) * d / self.F], axis=-1)

    def centre(self, phase):
        f = flight(phase)
        return self.unproject(f[..., 0], f[..., 1], f[..., 2])

    def unit(self, d):
        """World units per unit of the bird, so it keeps its size on screen."""
        return PX_PER_UNIT * self.S * d / self.F
