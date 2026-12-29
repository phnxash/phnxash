"""The phoenix: a three dimensional bird of layered fire feathers, rendered in Blender.

It is rendered alone, on a transparent background, with the same camera as the
city plate. compose.py lays it over the city.

    python bird.py PLATE_DIR OUT_DIR [--start 0] [--end 108] [--samples 14]

For every frame: bNNN.exr (colour and coverage) and bNNN.npz (points on the
bird, used for its sparks and ash).
"""
import argparse
import json
import math
from pathlib import Path

import bpy  # must be imported before the rest of Blender
import numpy as np

import flight as fl

ap = argparse.ArgumentParser()
ap.add_argument("plate")
ap.add_argument("out")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--end", type=int, default=fl.FRAMES)
ap.add_argument("--only", default="")
ap.add_argument("--samples", type=int, default=14)
args = ap.parse_args()

meta = json.loads((Path(args.plate) / "meta.json").read_text())
out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
cam = fl.Camera(meta, meta["width"])
TAU = 2 * math.pi
RIBBONS = max(3, min(9, meta["merged"]))


# ------------------------------------------------------------------ geometry
class Mesh:
    """Collects strips of quads. Topology is the same every frame."""

    def __init__(self):
        self.verts, self.uvs, self.heats, self.faces = [], [], [], []
        self.count = 0

    def grid(self, pts, u, v, seed, heat, wrap=False):
        """pts is (rows, cols, 3); u, v, heat are (rows, cols)."""
        rows, cols = pts.shape[:2]
        self.verts.append(pts.reshape(-1, 3))
        self.uvs.append(np.stack([u, v, np.full_like(u, seed)], axis=-1).reshape(-1, 3))
        self.heats.append(heat.reshape(-1))
        if self.faces is not None:
            base = self.count
            last = cols if wrap else cols - 1
            for r in range(rows - 1):
                for c in range(last):
                    d = (c + 1) % cols
                    self.faces.append((base + r * cols + c, base + r * cols + d,
                                       base + (r + 1) * cols + d, base + (r + 1) * cols + c))
        self.count += rows * cols

    def arrays(self):
        return np.concatenate(self.verts), np.concatenate(self.uvs), np.concatenate(self.heats)


def norm(a):
    return a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-9)


def feather(mesh, seed, root, d, side, length, width, heat0, heat1, curl=0.0, flex=(0, 0, 0),
            cup=0.35, normal=(0.0, -1.0, 0.0), rows=20, cols=7, point=0.6):
    v = np.linspace(0, 1, rows)[:, None]
    u = np.linspace(-1, 1, cols)[None, :]
    root, d, side, n = (np.asarray(a, float) for a in (root, d, side, normal))
    centre = root + d * (length * v) + side * (curl * length * v ** 2) + np.asarray(flex, float) * v ** 2
    w = width * np.sin(np.pi * np.clip(0.10 + 0.88 * v, 0, 0.999)) ** 0.55 * (1 - point * v ** 4)
    pts = centre[:, None, :] + side * (w * u)[..., None] + n * (cup * w * (1 - u ** 2))[..., None]
    uu, vv = np.broadcast_to(u, (rows, cols)), np.broadcast_to(v, (rows, cols))
    heat = heat0 + (heat1 - heat0) * vv ** 1.25 - 0.10 * np.abs(uu)
    mesh.grid(pts, uu.copy(), vv.copy(), seed, heat)


def plane(phi, sx):
    """A direction in the picture plane, and the direction across it."""
    return (sx * math.cos(phi), 0.0, math.sin(phi)), (-sx * math.sin(phi), 0.0, math.cos(phi))


def wing(mesh, sx, phase):
    rnd = np.random.default_rng(40 + (sx > 0))
    th = TAU * phase * fl.FLAPS + 1.35
    s, c = math.sin(th), math.cos(th)
    fold = max(0.0, c)  # the wrist folds on the way up
    a1 = 0.10 + 0.40 * s
    a2 = 0.26 + 0.22 * math.sin(th - 0.8)
    a3 = -0.06 + 0.30 * math.sin(th - 1.5) - 0.38 * fold
    joints = [np.array([0.26 * sx, -0.05, 0.28])]
    for length, angle in ((1.0, a1), (1.3, a1 + a2), (1.05, a1 + a2 + a3)):
        joints.append(joints[-1] + np.array([sx * math.cos(angle) * length, 0.0, math.sin(angle) * length]))
    for j, share in zip(joints, (0.0, 0.25, 0.6, 1.0)):
        j[1] += 0.55 * c * share ** 2  # back on the way up, toward us on the way down
    S, E, W, T = joints
    wrist_angle = a1 + a2 + a3

    def lag(f):
        return np.array([0.0, 0.0, -0.34 * math.cos(th - 1.1 - f * 0.9)])

    # the long feathers, three groups that blend into one another
    primaries, secondaries, tertials = 12, 13, 8
    for i in range(primaries):
        f = i / (primaries - 1)
        phi = 0.55 * wrist_angle - 1.30 + 1.65 * f ** 0.9
        length = 1.55 + 1.15 * math.sin(math.pi * (0.12 + 0.68 * f))
        d, side = plane(phi, sx)
        root = W + (T - W) * f + np.array([0, 0.004 * i, 0])
        feather(mesh, rnd.random(), root, d, side, length, 0.185 - 0.05 * f, 0.92, 0.30,
                curl=0.10, flex=lag(f) * (0.6 + f), rows=24, point=0.9)
    for i in range(secondaries):
        f = i / (secondaries - 1)
        phi = -1.78 + 0.46 * f + 0.34 * (a1 + a2)
        d, side = plane(phi, sx)
        root = E + (W - E) * f + np.array([0, 0.03 + 0.003 * i, 0])
        feather(mesh, rnd.random(), root, d, side, 1.50 + 0.30 * f, 0.19, 0.88, 0.30,
                curl=0.05, flex=lag(f) * 0.5, rows=20, point=0.7)
    for i in range(tertials):
        f = i / (tertials - 1)
        phi = -1.95 + 0.20 * f + 0.25 * a1
        d, side = plane(phi, sx)
        root = S + (E - S) * f + np.array([0, 0.06 + 0.003 * i, 0])
        feather(mesh, rnd.random(), root, d, side, 1.10 + 0.40 * f, 0.18, 0.86, 0.32, flex=lag(f) * 0.35, point=0.7)

    # coverts: rows of shorter feathers lying over the roots, each row hotter
    path = np.array([S, E, W, T])
    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])

    def along(p):
        x = p * cum[-1]
        return np.array([np.interp(x, cum, path[:, k]) for k in range(3)])

    def lie(p):
        return float(np.interp(p * cum[-1], cum, [-1.88 + 0.25 * a1, -1.72 + 0.3 * (a1 + a2), -1.25 + 0.5 * wrist_angle,
                                                  0.55 * wrist_angle + 0.30]))

    for count, length, width, depth, h0, h1, reach in ((24, 0.92, 0.125, -0.08, 0.98, 0.50, 0.95),
                                                       (30, 0.56, 0.095, -0.15, 1.04, 0.62, 0.92),
                                                       (38, 0.30, 0.060, -0.21, 1.10, 0.74, 0.90)):
        for i in range(count):
            p = 0.01 + reach * i / (count - 1)
            d, side = plane(lie(p) + rnd.uniform(-0.05, 0.05), sx)
            root = along(p) + np.array([0, depth - 0.001 * i, 0.03])
            feather(mesh, rnd.random(), root, d, side, length * (1 - 0.35 * max(0, p - 0.7)), width, h0, h1,
                    flex=lag(p) * 0.12, rows=10, cols=5, point=0.8)


def catmull(points, t):
    n = len(points) - 1
    i = np.minimum((t * n).astype(int), n - 1)
    u = (t * n - i)[:, None]
    p0, p1 = points[np.maximum(i - 1, 0)], points[i]
    p2, p3 = points[i + 1], points[np.minimum(i + 2, n)]
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * u ** 3)


def body(mesh, phase, facing):
    rnd = np.random.default_rng(7)
    th = TAU * phase * fl.FLAPS + 1.35
    f = facing
    spine = np.array([(0, 0.06, -1.25), (0, -0.04, -0.82), (0, -0.20, -0.22), (0, -0.26, 0.28), (0, -0.20, 0.70),
                      (-0.10 * f, -0.18, 1.06), (0.04 * f, -0.20, 1.36), (0.30 * f, -0.21, 1.42)], float)
    radii = np.array([0.05, 0.22, 0.37, 0.38, 0.20, 0.135, 0.215, 0.125])
    rows, cols = 56, 26
    t = np.linspace(0, 1, rows)
    centre = catmull(spine, t)
    r = np.interp(t, np.linspace(0, 1, len(radii)), radii)
    tangent = norm(np.gradient(centre, axis=0))
    front = np.array([0.0, -1.0, 0.0])
    nrm = norm(front - tangent * (tangent @ front)[:, None])
    bi = np.cross(tangent, nrm)
    a = np.linspace(0, TAU, cols, endpoint=False)

    def surface(centre_, nrm_, bi_, r_, angle):
        return centre_ + (nrm_ * np.cos(angle)[..., None] + bi_ * np.sin(angle)[..., None]) * r_[..., None]

    pts = surface(centre[:, None, :], nrm[:, None, :], bi[:, None, :], np.broadcast_to(r[:, None], (rows, cols)),
                  np.broadcast_to(a, (rows, cols)))
    u = np.broadcast_to(0.3 * np.sin(a), (rows, cols)).copy()
    v = np.broadcast_to((0.18 + 0.3 * np.abs(t - 0.4))[:, None], (rows, cols)).copy()
    heat = np.broadcast_to((0.56 + 0.34 * np.exp(-((t - 0.40) / 0.22) ** 2))[:, None], (rows, cols)) + 0.0 * u
    mesh.grid(pts, u, v, 0.37, heat.copy(), wrap=True)

    # a coat of small pointed feathers, chest and neck
    for i in range(230):
        k = int(rnd.uniform(0.08, 0.84) * (rows - 1))
        angle = rnd.uniform(-1.9, 1.9)
        out_dir = nrm[k] * math.cos(angle) + bi[k] * math.sin(angle)
        root = centre[k] + out_dir * r[k] * 1.04
        d = norm(-tangent[k] + out_dir * 0.16)
        side = norm(np.cross(out_dir, d))
        length = 0.46 if t[k] < 0.58 else 0.27
        hot = 0.66 + 0.40 * math.exp(-((t[k] - 0.42) / 0.2) ** 2) * max(0, math.cos(angle))
        feather(mesh, rnd.random(), root, d, side, length, length * 0.17, hot + 0.12, hot - 0.22,
                normal=out_dir, rows=8, cols=5, point=0.95)

    head = np.array([0.20 * f, -0.21, 1.41])
    turned = 1 - abs(f)
    # beak: a hooked upper jaw and a short lower one
    for direction, length, width, curl, h in (((f, -0.55 * turned, -0.10), 0.62, 0.105, -0.20, 1.18),
                                              ((f, -0.55 * turned, -0.42), 0.38, 0.055, 0.05, 0.86)):
        d = norm(np.array(direction, float))
        side = norm(np.cross(np.array([0.0, -1.0, 0.0]), d))
        side = side if side[2] >= 0 else -side
        feather(mesh, 0.11, head + d * 0.10 + np.array([0, -0.06, 0]), d, side, length, width, h, h - 0.12,
                curl=curl * (1 if f >= 0 else 1), cup=0.7, rows=12, cols=5, point=1.0)
    # eye: a white spark in a dark red socket
    for radius, heat_, depth in ((0.062, 0.22, -0.215), (0.030, 1.35, -0.235)):
        eye = head + np.array([0.075 * f, depth, 0.05])
        ang = np.linspace(0, TAU, 14, endpoint=False)
        rr = np.linspace(0.02, 1, 4)[:, None]
        pts = eye + np.stack([rr * radius * np.cos(ang) * 1.25, np.zeros((4, 14)), rr * radius * np.sin(ang) * 0.8], axis=-1)
        zero = np.zeros((4, 14))
        mesh.grid(pts, zero.copy(), zero + 0.3, 0.5, zero + heat_, wrap=True)
    # crest: long streaming plumes
    for i, (angle, length) in enumerate(((0.10, 1.55), (0.33, 1.75), (0.58, 1.55), (0.85, 1.20), (1.12, 0.85), (-0.12, 1.05))):
        d = norm(np.array([-f * math.cos(angle), 0.02 * i, math.sin(angle)]))
        side = norm(np.cross(np.array([0.0, -1.0, 0.0]), d))
        wave = side * 0.20 * math.sin(th * 0.75 + i * 1.4)
        feather(mesh, rnd.random(), head + np.array([-0.06 * f, -0.04, 0.10]), d, side, length, 0.062, 1.05, 0.40,
                curl=-0.16 * (1 if f >= 0 else -1), flex=wave, rows=22, cols=5, point=1.0)


def tail_fan(mesh, phase):
    rnd = np.random.default_rng(9)
    th = TAU * phase * fl.FLAPS + 1.35
    for i in range(11):
        k = i / 10 * 2 - 1
        phi = -math.pi / 2 + k * 0.72 + 0.05 * math.sin(th - 1.5)
        d, side = plane(phi, 1)
        feather(mesh, rnd.random(), (0.10 * k, 0.10 + 0.004 * i, -0.95), d, side, 2.0 - 0.5 * k * k, 0.17, 0.90, 0.32,
                curl=0.04 * k, flex=(0.18 * math.sin(th * 0.5 + k * 2), 0, 0), rows=20, point=0.85)


def ribbons(mesh, phase, to_world, centre, scale):
    """The long tail: one plume per merged pull request, trailing along the flight path."""
    th = TAU * phase * fl.FLAPS
    rows, cols = 80, 7
    t = np.linspace(0, 1, rows)
    lag = cam.centre(phase - 0.095 * t) - centre
    u = np.linspace(-1, 1, cols)
    for n in range(RIBBONS):
        k = n / (RIBBONS - 1) * 2 - 1
        length = 4.0 - 0.9 * k * k
        local = np.stack([k * (0.14 + 1.45 * t ** 1.5) + 0.34 * np.sin(4.4 * t - th * 0.5 + 2.3 * k) * t,
                          0.14 + 0.25 * np.sin(3 * t + k * 2) * t + 0.01 * n,
                          -1.0 - length * t + 0.65 * abs(k) * t * t], axis=1)
        path = to_world(local) + lag
        tangent = norm(np.gradient(path, axis=0))
        side = norm(np.cross(tangent, np.array([0.0, 1.0, 0.0])))
        plume = np.exp(-((t - 0.88) / 0.072) ** 2)
        width = (0.040 + 0.055 * np.sin(np.pi * t ** 0.8) + 0.26 * plume) * (1 - fl.smooth(0.93, 1.0, t) * 0.96)
        pts = path[:, None, :] + side[:, None, :] * (width[:, None] * scale * u)[..., None]
        uu, vv = np.broadcast_to(u, (rows, cols)).copy(), np.broadcast_to(t[:, None], (rows, cols)).copy()
        heat = 0.90 - 0.30 * vv + 0.34 * plume[:, None] - 0.12 * np.abs(uu)
        heat = heat - 0.55 * np.exp(-((vv - 0.885) / 0.028) ** 2) * (np.abs(uu) < 0.4) + 0.75 * np.exp(-((vv - 0.885) / 0.012) ** 2) * (np.abs(uu) < 0.1)
        mesh.grid(pts, uu, vv * 0.62, 0.05 + n * 0.13, heat)


def build(phase, mesh):
    centre = cam.centre(phase)
    depth = float(centre[1] - cam.CY)
    scale = float(cam.unit(depth))
    vx = float(fl.velocity(phase)[0])
    speed = math.tanh(vx / 1500.0)
    facing = math.tanh(vx / 450.0 + 0.75)
    th = TAU * phase * fl.FLAPS + 1.35
    yaw, roll = 0.42 * speed, -0.20 * speed
    rz = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    ry = np.array([[math.cos(roll), 0, -math.sin(roll)], [0, 1, 0], [math.sin(roll), 0, math.cos(roll)]])
    rot = rz @ ry
    bob = np.array([0, 0, -0.11 * math.sin(th + 0.5)])

    def to_world(local):
        return centre + (local + bob) @ rot.T * scale

    wing(mesh, -1, phase)
    wing(mesh, 1, phase)
    body(mesh, phase, facing)
    tail_fan(mesh, phase)
    local_parts = len(mesh.verts)
    for i in range(local_parts):
        mesh.verts[i] = to_world(mesh.verts[i])
    ribbons(mesh, phase, to_world, centre, scale)
    return depth


# ------------------------------------------------------------------ the fire material
def set_stops(ramp, stops):
    """Fills a colour ramp. Stops are added at their own places, so they never reorder."""
    els = ramp.elements
    els[0].position, els[1].position = stops[0][0], stops[-1][0]
    els[0].color, els[1].color = (*stops[0][1], 1.0), (*stops[-1][1], 1.0)
    for pos, colour in stops[1:-1]:
        els.new(pos).color = (*colour, 1.0)


def fire_material():
    mat = bpy.data.materials.new("fire")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()

    def node(kind, **props):
        n = tree.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math_(op, a, b=None, clamp=False):
        n = node("ShaderNodeMath", operation=op, use_clamp=clamp)
        put(n.inputs[0], a)
        if b is not None:
            put(n.inputs[1], b)
        return n.outputs[0]

    add = lambda a, b: math_("ADD", a, b)
    sub = lambda a, b: math_("SUBTRACT", a, b)
    mul = lambda a, b: math_("MULTIPLY", a, b)

    def span(x, a, b, c=0.0, d=1.0):
        n = node("ShaderNodeMapRange", interpolation_type="SMOOTHSTEP", clamp=True)
        for i, value in enumerate((x, a, b, c, d)):
            put(n.inputs[i], value)
        return n.outputs[0]

    def vec(x, y, z):
        n = node("ShaderNodeCombineXYZ")
        for i, value in enumerate((x, y, z)):
            put(n.inputs[i], value)
        return n.outputs[0]

    def noise(v, scale, detail):
        n = node("ShaderNodeTexNoise")
        put(n.inputs["Vector"], v)
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        return n.outputs["Fac"]

    def value(name):
        n = node("ShaderNodeValue")
        n.name = name
        return n.outputs[0]

    fuv = node("ShaderNodeAttribute", attribute_name="fuv").outputs["Vector"]
    heat = node("ShaderNodeAttribute", attribute_name="glowing").outputs["Fac"]
    sep = node("ShaderNodeSeparateXYZ")
    put(sep.inputs[0], fuv)
    u, v, seed = sep.outputs
    au = math_("ABSOLUTE", u)
    loop_x, loop_y, threshold = value("loop_x"), value("loop_y"), value("threshold")

    ragged = sub(noise(vec(add(mul(u, 2.4), mul(seed, 13.0)), mul(v, 20.0), mul(seed, 7.0)), 1.0, 2.0), 0.5)
    edge = sub(1.0, span(add(au, mul(ragged, 1.1)), 0.66, 1.02))
    barb = math_("FRACT", add(sub(mul(v, 30.0), mul(au, 3.4)), mul(seed, 7.0)))
    groove = math_("LESS_THAN", barb, 0.30)
    gap = mul(groove, span(au, 0.30, 0.95))
    tip = sub(1.0, span(add(v, mul(ragged, 0.35)), 0.86, 1.01))
    rachis = mul(math_("POWER", 2.718, mul(math_("POWER", mul(au, 11.0), 2.0), -1.0)), sub(1.0, mul(v, 0.55)))

    flame = noise(vec(add(add(mul(u, 0.9), mul(seed, 9.0)), loop_x), add(mul(v, 3.4), loop_y), mul(seed, 3.0)), 1.0, 3.0)
    h = add(add(heat, mul(sub(flame, 0.5), 0.62)), sub(mul(rachis, 0.24), mul(groove, 0.13)))

    ramp = node("ShaderNodeValToRGB")
    stops = [(0.0, (0.045, 0.0, 0.003)), (0.20, (0.22, 0.002, 0.004)), (0.36, (0.70, 0.008, 0.002)),
             (0.50, (1.0, 0.055, 0.001)), (0.64, (1.0, 0.20, 0.002)), (0.78, (1.0, 0.46, 0.015)), (1.0, (1.0, 0.86, 0.45))]
    set_stops(ramp.color_ramp, stops)
    put(ramp.inputs["Fac"], math_("DIVIDE", h, 1.3, clamp=True))
    power = add(span(h, 0.25, 1.35, 0.55, 3.1), mul(rachis, 0.35))

    # burning away: noise in the air eats the bird, leaving a thin hot rim
    geo = node("ShaderNodeNewGeometry")
    grain = noise(geo.outputs["Position"], 0.75, 3.0)
    there = math_("GREATER_THAN", grain, threshold)
    rim = mul(math_("LESS_THAN", grain, add(threshold, 0.011)), there)
    colour = node("ShaderNodeMix", data_type="RGBA")
    put(colour.inputs["Factor"], rim)
    put(colour.inputs["A"], ramp.outputs["Color"])
    colour.inputs["B"].default_value = (1.0, 0.50, 0.05, 1.0)
    power = add(power, mul(rim, 1.2))

    alpha = mul(mul(mul(edge, tip), sub(1.0, mul(gap, 0.92))), there)
    emit = node("ShaderNodeEmission")
    put(emit.inputs["Color"], colour.outputs["Result"])
    put(emit.inputs["Strength"], power)
    clear = node("ShaderNodeBsdfTransparent")
    mix = node("ShaderNodeMixShader")
    put(mix.inputs[0], alpha)
    put(mix.inputs[1], clear.outputs[0])
    put(mix.inputs[2], emit.outputs[0])
    o = node("ShaderNodeOutputMaterial")
    put(o.inputs["Surface"], mix.outputs[0])
    return mat


# ------------------------------------------------------------------ scene
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
material = fire_material()

first = Mesh()
build(0.0, first)
verts, uvs, heats = first.arrays()
me = bpy.data.meshes.new("phoenix")
me.from_pydata(verts.tolist(), [], first.faces)
me.materials.append(material)
me.attributes.new("fuv", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", uvs.astype(np.float32).ravel())
me.attributes.new("glowing", "FLOAT", "POINT").data.foreach_set("value", heats.astype(np.float32))
scene.collection.objects.link(bpy.data.objects.new("phoenix", me))

camera_data = bpy.data.cameras.new("cam")
camera_data.lens, camera_data.sensor_width, camera_data.sensor_fit = meta["camera"]["focal"] * 36.0, 36.0, "HORIZONTAL"
camera_data.shift_y = (meta["camera"]["horizon"] - 0.5) * 9 / 16
camera_data.clip_end = 2000
camera = bpy.data.objects.new("cam", camera_data)
camera.location = meta["camera"]["pos"]
camera.rotation_euler = (math.pi / 2, 0, 0)
scene.collection.objects.link(camera)
scene.camera = camera

r = scene.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y, r.resolution_percentage = cam.W, cam.H, 100
r.film_transparent = True
r.use_persistent_data = True
c = scene.cycles
c.device = "CPU"
c.samples = args.samples
c.use_adaptive_sampling = False
c.use_denoising = False
c.max_bounces = 0
c.transparent_max_bounces = 40
c.filter_width = 1.3
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_mode = "RGBA"
r.image_settings.color_depth = "16"
r.image_settings.exr_codec = "ZIP"

# points on the bird, the same vertices in every frame
picks = np.random.default_rng(5).choice(len(verts), 9000, replace=False)
nodes = material.node_tree.nodes

wanted = [int(x) for x in args.only.split(",")] if args.only else range(args.start, args.end)
for i in wanted:
    phase = i / fl.FRAMES
    mesh = Mesh()
    mesh.faces = None
    depth = build(phase, mesh)
    verts = mesh.arrays()[0]
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.update()

    gone = fl.burnt(phase)
    nodes["threshold"].outputs[0].default_value = -1.0 if gone <= 0.001 else 0.27 + 0.47 * gone
    nodes["loop_x"].outputs[0].default_value = 0.85 * math.cos(TAU * phase * 7)
    nodes["loop_y"].outputs[0].default_value = 0.85 * math.sin(TAU * phase * 7)

    # only trace the part of the frame the bird is in
    px, py, _ = cam.project(verts)
    r.use_border, r.use_crop_to_border = True, False
    r.border_min_x = float(np.clip((px.min() - 8) / cam.W, 0, 0.98))
    r.border_max_x = float(np.clip((px.max() + 8) / cam.W, r.border_min_x + 0.02, 1))
    r.border_min_y = float(np.clip(1 - (py.max() + 8) / cam.H, 0, 0.98))
    r.border_max_y = float(np.clip(1 - (py.min() - 8) / cam.H, r.border_min_y + 0.02, 1))

    r.filepath = str(out / f"b{i:03d}.exr")
    bpy.ops.render.render(write_still=True)
    np.savez(out / f"b{i:03d}.npz", points=verts[picks].astype(np.float32), heat=heats[picks].astype(np.float32),
             depth=depth)
    print("bird frame", i, flush=True)
