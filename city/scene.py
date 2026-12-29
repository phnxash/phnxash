"""Builds the night city in Blender and renders one still plate with depth passes.

The camera never moves, so this runs once per day. Everything that moves is drawn
over the plate by compose.py.

    python scene.py DATA.json OUT_DIR [--width 1920] [--samples 96]
"""
import argparse
import json
import math
import random
from pathlib import Path

import bpy  # must come before bmesh
import bmesh

ap = argparse.ArgumentParser()
ap.add_argument("data")
ap.add_argument("out")
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--samples", type=int, default=96)
args = ap.parse_args()
out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)

CAM = (0.0, -46.0, 2.4)
LENS, SENSOR = 35.0, 36.0
HORIZON = 0.56  # fraction of the frame height, from the top

rnd = random.Random(11)

# ---------------------------------------------------------------- scene basics
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def link(obj):
    scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------- node helpers
class Graph:
    def __init__(self, tree):
        self.tree = tree
        tree.nodes.clear()

    def node(self, kind, **props):
        n = self.tree.nodes.new(kind)
        for k, v in props.items():
            setattr(n, k, v)
        return n

    def put(self, socket, value):
        if isinstance(value, bpy.types.NodeSocket):
            self.tree.links.new(value, socket)
        else:
            socket.default_value = value

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None:
                self.put(n.inputs[i], v)
        return n.outputs[0]

    def mul(self, *items):
        acc = items[0]
        for item in items[1:]:
            acc = self.math("MULTIPLY", acc, item)
        return acc

    def add(self, a, b):
        return self.math("ADD", a, b)

    def less(self, a, b):
        return self.math("LESS_THAN", a, b)

    def more(self, a, b):
        return self.math("GREATER_THAN", a, b)

    def vec(self, x, y, z):
        n = self.node("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.put(n.inputs[i], v)
        return n.outputs[0]

    def split(self, v):
        n = self.node("ShaderNodeSeparateXYZ")
        self.put(n.inputs[0], v)
        return n.outputs

    def white(self, v):
        n = self.node("ShaderNodeTexWhiteNoise", noise_dimensions="3D")
        self.put(n.inputs["Vector"], v)
        return n.outputs["Value"], n.outputs["Color"]

    def noise(self, v, scale, detail=2.0, rough=0.5):
        n = self.node("ShaderNodeTexNoise")
        self.put(n.inputs["Vector"], v)
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        n.inputs["Roughness"].default_value = rough
        return n.outputs["Fac"]

    def ramp(self, fac, stops, mode="LINEAR"):
        n = self.node("ShaderNodeValToRGB")
        cr = n.color_ramp
        cr.interpolation = mode
        # add each stop at its own place, so that they never reorder while being set
        els = cr.elements
        els[0].position, els[1].position = stops[0][0], stops[-1][0]
        els[0].color, els[1].color = (*stops[0][1], 1.0), (*stops[-1][1], 1.0)
        for pos, col in stops[1:-1]:
            els.new(pos).color = (*col, 1.0)
        self.put(n.inputs["Fac"], fac)
        return n.outputs["Color"]

    def principled(self, **inputs):
        n = self.node("ShaderNodeBsdfPrincipled")
        for name, value in inputs.items():
            self.put(n.inputs[name.replace("_", " ")], value)
        o = self.node("ShaderNodeOutputMaterial")
        self.tree.links.new(n.outputs[0], o.inputs["Surface"])
        return n


def new_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    return mat, Graph(mat.node_tree)


# ---------------------------------------------------------------- materials
def facade_material():
    """Dark glass with a procedural grid of windows.

    Object colour carries (lit fraction, warmth, strength).
    """
    mat, g = new_material("facade")
    geo = g.node("ShaderNodeNewGeometry")
    info = g.node("ShaderNodeObjectInfo")
    px, py, pz = g.split(geo.outputs["Position"])
    nx, ny, nz = g.split(geo.outputs["Normal"])
    lit, warmth, strength = g.split(info.outputs["Color"])
    r = info.outputs["Random"]

    u = g.add(g.mul(px, g.mul(ny, -1.0)), g.mul(py, nx))
    su, sv = g.math("DIVIDE", u, 0.15), g.math("DIVIDE", pz, 0.21)
    cu, cv = g.math("FLOOR", su), g.math("FLOOR", sv)
    fu, fv = g.math("FRACT", su), g.math("FRACT", sv)
    mask = g.mul(g.more(fu, 0.18), g.less(fu, 0.84), g.more(fv, 0.28), g.less(fv, 0.80),
                 g.less(g.math("ABSOLUTE", nz), 0.5))

    n1, colour_noise = g.white(g.vec(g.add(cu, g.mul(r, 517.0)), cv, g.mul(r, 131.0)))
    n2, n3, _ = g.split(colour_noise)
    zone, _ = g.white(g.vec(g.add(g.math("FLOOR", g.math("DIVIDE", cu, 3.0)), g.mul(r, 91.0)), cv, g.mul(r, 7.0)))
    floor, _ = g.white(g.vec(0.5, cv, g.mul(r, 253.0)))
    on = g.math("MAXIMUM", g.mul(g.less(zone, lit), g.less(n1, 0.8)), g.less(floor, g.mul(lit, 0.16)))

    temp = g.add(warmth, g.mul(g.math("SUBTRACT", n2, 0.5), 0.6))
    colour = g.ramp(temp, [(0.0, (1.0, 0.30, 0.055)), (0.28, (1.0, 0.47, 0.13)), (0.48, (1.0, 0.68, 0.34)),
                           (0.66, (1.0, 0.87, 0.68)), (0.80, (0.72, 0.86, 1.0)), (0.93, (0.30, 0.62, 1.0))], "CONSTANT")
    power = g.mul(mask, on, strength, g.add(0.14, g.mul(n3, n3, 1.25)))
    # blinds and furniture: brightness varies inside a window
    power = g.mul(power, g.add(0.45, g.noise(geo.outputs["Position"], 14.0, 1.0)))

    g.principled(Base_Color=(0.014, 0.022, 0.036, 1.0), Metallic=0.55, Roughness=0.2,
                 Emission_Color=colour, Emission_Strength=power)
    return mat


def light_material():
    """Plain glow. Object colour is the colour, object alpha the strength."""
    mat, g = new_material("glow")
    info = g.node("ShaderNodeObjectInfo")
    e = g.node("ShaderNodeEmission")
    g.put(e.inputs["Color"], info.outputs["Color"])
    g.put(e.inputs["Strength"], info.outputs["Alpha"])
    o = g.node("ShaderNodeOutputMaterial")
    g.tree.links.new(e.outputs[0], o.inputs["Surface"])
    return mat


def solid_material(name, colour, metallic=0.0, rough=0.6):
    mat, g = new_material(name)
    g.principled(Base_Color=(*colour, 1.0), Metallic=metallic, Roughness=rough)
    return mat


def water_material():
    """A calm river: close to a mirror, with a slow swell."""
    mat, g = new_material("water")
    geo = g.node("ShaderNodeNewGeometry")
    px, py, _ = g.split(geo.outputs["Position"])
    long = g.noise(g.vec(g.mul(px, 0.12), g.mul(py, 0.55), 0.0), 1.0, 2.0, 0.5)
    fine = g.noise(g.vec(g.mul(px, 0.7), g.mul(py, 2.8), 3.0), 1.0, 1.0, 0.5)
    bump = g.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.15
    bump.inputs["Distance"].default_value = 0.2
    g.put(bump.inputs["Height"], g.add(long, g.mul(fine, 0.14)))
    g.principled(Base_Color=(0.50, 0.57, 0.72, 1.0), Metallic=1.0, Roughness=0.012, Normal=bump.outputs["Normal"])
    return mat


def ground_material():
    mat, g = new_material("ground")
    geo = g.node("ShaderNodeNewGeometry")
    px, py, _ = g.split(geo.outputs["Position"])

    def street(c, spacing, width):
        f = g.math("FRACT", g.math("DIVIDE", c, spacing))
        return g.less(g.math("ABSOLUTE", g.math("SUBTRACT", f, 0.5)), width)

    line = g.math("MAXIMUM", street(px, 5.4, 0.035), street(py, 4.1, 0.045))
    patchy = g.noise(geo.outputs["Position"], 0.35, 3.0, 0.7)
    dots = g.more(g.noise(geo.outputs["Position"], 7.0, 0.0), 0.62)
    power = g.add(g.mul(line, g.add(0.35, g.mul(dots, 6.0)), patchy, 1.6), g.mul(patchy, 0.02))
    g.principled(Base_Color=(0.008, 0.008, 0.01, 1.0), Roughness=0.8,
                 Emission_Color=(1.0, 0.40, 0.085, 1.0), Emission_Strength=power)
    return mat


def hill_material():
    mat, g = new_material("hill")
    geo = g.node("ShaderNodeNewGeometry")
    cell = g.node("ShaderNodeVectorMath", operation="SCALE")
    g.put(cell.inputs[0], geo.outputs["Position"])
    cell.inputs["Scale"].default_value = 1.6
    snap = g.node("ShaderNodeVectorMath", operation="FLOOR")
    g.put(snap.inputs[0], cell.outputs[0])
    n, _ = g.white(snap.outputs[0])
    _, _, z = g.split(geo.outputs["Position"])
    low = g.math("SUBTRACT", 1.0, g.math("DIVIDE", z, 9.0), clamp=True)
    power = g.mul(g.more(n, 0.985), low, 2.2)
    g.principled(Base_Color=(0.004, 0.006, 0.01, 1.0), Roughness=1.0,
                 Emission_Color=(1.0, 0.55, 0.2, 1.0), Emission_Strength=power)
    return mat


FACADE = facade_material()
GLOW = light_material()
DARK = solid_material("dark", (0.012, 0.014, 0.02), 0.2, 0.45)
STONE = solid_material("stone", (0.035, 0.035, 0.042), 0.0, 0.7)


# ---------------------------------------------------------------- meshes
def mesh_from(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.materials.append(mat)
    me.update()
    return me


def prism(name, sides, mat, top_scale=1.0, turn=0.0, slant=0.0):
    """A unit prism standing on z=0. slant raises one side of the roof."""
    verts = []
    radius = 0.5 / math.cos(math.pi / sides)
    for level, scale in ((0.0, 1.0), (1.0, top_scale)):
        for i in range(sides):
            a = turn + math.pi / sides + 2 * math.pi * i / sides
            x, y = radius * scale * math.cos(a), radius * scale * math.sin(a)
            z = level + (slant * (x + 0.5) if level else 0.0)
            verts.append((x, y, z))
    faces = [tuple(range(sides - 1, -1, -1)), tuple(range(sides, sides * 2))]
    faces += [(i, (i + 1) % sides, (i + 1) % sides + sides, i + sides) for i in range(sides)]
    return mesh_from(name, verts, faces, mat)


CACHE = {}


def shape(kind, mat, **kw):
    key = (kind, mat.name, tuple(sorted(kw.items())))
    if key not in CACHE:
        CACHE[key] = prism(f"{kind}-{mat.name}-{len(CACHE)}", kind, mat, **kw)
    return CACHE[key]


def ball_mesh():
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0)
    me = bpy.data.meshes.new("ball")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(GLOW)
    return me


BALL = ball_mesh()


def place(me, loc, scale=(1, 1, 1), rot=(0, 0, 0), colour=(1, 1, 1, 1)):
    ob = bpy.data.objects.new("o", me)
    ob.location, ob.scale, ob.rotation_euler = loc, scale, rot
    ob.color = colour
    return link(ob)


def box(mat, x, y, z, w, d, h, colour=(1, 1, 1, 1), rot=0.0, sides=4, **kw):
    return place(shape(sides, mat, **kw), (x, y, z), (w, d, h), (0, 0, rot), colour)


def lamp(x, y, z, r, colour, power):
    return place(BALL, (x, y, z), (r, r, r), colour=(*colour, power))


def strut(mat, a, b, thick, colour=(1, 1, 1, 1)):
    """A thin box running from point a to point b."""
    ax, ay, az = a
    bx, by, bz = b
    dx, dy, dz = bx - ax, by - ay, bz - az
    length = math.sqrt(dx * dx + dy * dy + dz * dz)
    tilt = math.acos(dz / length)
    spin = math.atan2(dy, dx)
    return place(shape(4, mat), a, (thick, thick, length), (0, tilt, spin), colour)


# ---------------------------------------------------------------- data
data = json.loads(Path(args.data).read_text())
days = []
for wi, week in enumerate(data["weeks"]):
    for di, count in enumerate(week):
        if count:
            days.append({"week": wi, "day": di, "count": count})

# fixed places for towers, middle of the city first, so a new day adds a tower
# without moving the others
slot_rnd = random.Random(29)
slots = []
tries = 0
while len(slots) < 64 and tries < 20000:
    tries += 1
    x, y = slot_rnd.uniform(-17, 14), slot_rnd.uniform(2.6, 18)
    if all(math.hypot((x - a) * 1.0, (y - b) * 0.55) > 2.35 for a, b in slots):
        slots.append((x, y))
slots.sort(key=lambda s: ((s[0] + 2.0) / 1.5) ** 2 + (s[1] - 8.0) ** 2)
days = days[-len(slots):]
peak = max((d["count"] for d in days), default=1)

CROWNS = [(1.0, 0.46, 0.04), (0.01, 0.45, 1.0), (1.0, 0.015, 0.025), (0.01, 0.80, 0.50), (1.0, 0.035, 0.30)]
towers, beacons = [], []


def ring(x, y, z, w, d, colour, power, sides=4, rot=0.0, t=0.07):
    box(GLOW, x, y, z, w, d, t, (*colour, power), rot=rot, sides=sides)


def edges(x, y, z0, z1, w, d, colour, power, thick=0.055):
    """Light strips up the four corners of a block."""
    for sx in (-1, 1):
        for sy in (-1, 1):
            strut(GLOW, (x + sx * w * 0.505, y + sy * d * 0.505, z0), (x + sx * w * 0.505, y + sy * d * 0.505, z1), thick, (*colour, power))


def tower(i, x, y, h, newest):
    style = [0, 1, 2, 3, 4][(i * 3 + 1) % 5]
    w = rnd.uniform(1.6, 2.05)
    crown = CROWNS[0] if newest else CROWNS[(i * 2 + 1) % len(CROWNS)]
    warmth = rnd.choice([0.32, 0.45, 0.62, 0.78])
    skin = (rnd.uniform(0.6, 0.82), warmth, rnd.uniform(3.4, 5.0), 1.0)
    bright = 10.0 if newest else 6.5
    line = bright * 0.6
    top = h
    if style == 0:  # stepped art deco with a spire
        z = 0.0
        for share, width in ((0.62, 1.0), (0.24, 0.74), (0.14, 0.5)):
            box(FACADE, x, y, z, w * width, w * width, h * share, skin)
            edges(x, y, z, z + h * share, w * width, w * width, crown, line)
            z += h * share
            ring(x, y, z - 0.02, w * width * 1.05, w * width * 1.05, crown, bright, t=0.09)
        strut(GLOW, (x, y, h), (x, y, h * 1.17), 0.06, (*crown, bright))
        top = h * 1.17
    elif style == 1:  # twisting glass with light spiralling up it
        n = 34
        corners = None
        for k in range(n + 1):
            f = k / n
            width = w * (1.02 - 0.34 * f)
            turn = f * 1.35 + 0.3
            if k < n:
                box(FACADE, x, y, h * f, width, width, h / n * 0.985, skin, rot=turn)
            r = width * 0.715
            here = [(x + r * math.cos(turn + math.pi / 4 + j * math.pi / 2),
                     y + r * math.sin(turn + math.pi / 4 + j * math.pi / 2), h * f) for j in range(4)]
            if corners:
                for a_, b_ in zip(corners, here):
                    strut(GLOW, a_, b_, 0.055, (*crown, line))
            corners = here
        ring(x, y, h, w * 0.72, w * 0.72, crown, bright, rot=1.65, t=0.2)
        top = h + 0.2
    elif style == 2:  # round, banded with light
        box(FACADE, x, y, 0, w, w, h, skin, sides=20)
        z = h * 0.16
        while z < h:
            ring(x, y, z, w * 1.04, w * 1.04, crown, bright * 0.55, sides=20, t=0.05)
            z += h * 0.14
        ring(x, y, h, w * 1.1, w * 1.1, crown, bright, sides=20, t=0.2)
        box(GLOW, x, y, h + 0.2, w * 0.7, w * 0.7, 0.55, (*crown, bright * 0.09), sides=20, top_scale=0.2)
        top = h + 0.78
    elif style == 3:  # slab with a slanted roof and edge lights
        body = h * 0.9
        place(shape(4, FACADE, slant=0.0), (x, y, 0), (w * 1.15, w * 0.8, body), colour=skin)
        place(shape(4, FACADE, slant=1.0), (x, y, body), (w * 1.15, w * 0.8, h * 0.11), colour=skin)
        for side in (-1, 1):
            strut(GLOW, (x + side * w * 0.585, y - w * 0.41, 0.1),
                  (x + side * w * 0.585, y - w * 0.41, body + (h * 0.11 if side > 0 else 0)), 0.075, (*crown, line * 1.2))
        strut(GLOW, (x, y - w * 0.41, 0.1), (x, y - w * 0.41, body + h * 0.055), 0.035, (*crown, line * 0.8))
        strut(GLOW, (x - w * 0.585, y - w * 0.41, body), (x + w * 0.585, y - w * 0.41, body + h * 0.11), 0.09, (*crown, bright))
        top = h * 1.01
    else:  # eight-sided with a lantern on top
        box(FACADE, x, y, 0, w, w, h * 0.86, skin, sides=8)
        for j in range(8):
            a_ = math.pi / 8 + j * math.pi / 4
            r = 0.5 * w / math.cos(math.pi / 8) * 1.01
            strut(GLOW, (x + r * math.cos(a_), y + r * math.sin(a_), 0.1), (x + r * math.cos(a_), y + r * math.sin(a_), h * 0.86), 0.045, (*crown, line))
        ring(x, y, h * 0.86, w * 1.12, w * 1.12, crown, bright, sides=8, t=0.14)
        box(GLOW, x, y, h * 0.86 + 0.14, w * 0.74, w * 0.74, h * 0.11, (*crown, bright * 0.05), sides=8)
        box(GLOW, x, y, h * 0.97 + 0.14, w * 0.8, w * 0.8, 0.4, (*crown, bright * 0.2), sides=8, top_scale=0.1)
        top = h * 0.97 + 0.56
    # lit lobby
    box(GLOW, x, y, 0.05, w * 1.16, w * 1.16, 0.12, (1.0, 0.62, 0.28, 4.0))
    if newest:
        strut(DARK, (x, y, top), (x, y, top + 1.0), 0.06)
        lamp(x, y, top + 1.06, 0.13, (1.0, 0.75, 0.35), 60.0)
        top += 1.1
    else:
        beacons.append((x, y, top + 0.08))
    return top


for i, day in enumerate(days):
    x, y = slots[i]
    h = 4.0 + 7.4 * math.sqrt(day["count"] / peak)
    newest = i == len(days) - 1
    top = tower(i, x, y, h, newest)
    towers.append({"x": x, "y": y, "h": h, "top": top, "count": day["count"], "newest": newest})


# ---------------------------------------------------------------- the rest of the city
def near_tower(x, y, pad):
    return any(math.hypot(x - t["x"], y - t["y"]) < pad for t in towers)


NEON = [(1.0, 0.06, 0.05), (0.04, 0.9, 0.85), (1.0, 0.42, 0.03), (0.9, 0.93, 1.0), (0.08, 0.35, 1.0)]


def block(x, y, cell, h, far):
    w, d = cell * rnd.uniform(0.55, 0.86), cell * rnd.uniform(0.55, 0.86)
    office = rnd.random() < 0.4
    skin = (rnd.uniform(0.12, 0.42) if rnd.random() < 0.9 else rnd.uniform(0.55, 0.8),
            rnd.uniform(0.6, 0.92) if office else rnd.uniform(0.1, 0.55),
            rnd.uniform(0.55, 1.9), 1.0)
    sides = 4 if rnd.random() < 0.9 else 8
    box(FACADE, x, y, 0, w, d, h, skin, sides=sides)
    if h > 1.4 and rnd.random() < 0.45:
        box(FACADE, x, y, h, w * 0.6, d * 0.6, h * rnd.uniform(0.12, 0.3), skin)
    elif rnd.random() < 0.35:
        box(DARK, x + rnd.uniform(-0.2, 0.2) * w, y, h, w * 0.3, d * 0.3, rnd.uniform(0.08, 0.22))
    if h > 3.4 and rnd.random() < 0.5:
        beacons.append((x, y, h * 1.25))
    if not far and rnd.random() < (0.16 if y < 9 else 0.06):  # rooftop or wall sign
        colour = rnd.choice(NEON)
        box(GLOW, x, y - d * 0.5 - 0.02, h * rnd.uniform(0.62, 0.9), w * rnd.uniform(0.5, 0.95), 0.03,
            rnd.uniform(0.09, 0.2), (*colour, rnd.uniform(3.0, 6.0)))
    if rnd.random() < 0.05:  # roof edge light
        ring(x, y, h, w * 1.02, d * 1.02, rnd.choice(NEON), 2.0, t=0.035)


for y0, y1, cell, xmax in ((1.3, 24.0, 1.3, 46), (24.0, 52.0, 2.0, 66), (52.0, 112.0, 3.3, 96)):
    y = y0
    while y < y1:
        x = -xmax + rnd.uniform(0, cell)
        while x < xmax:
            jx, jy = x + rnd.uniform(-0.15, 0.15) * cell, y + rnd.uniform(-0.15, 0.15) * cell
            far = y > 24
            if not near_tower(jx, jy, 1.75) and rnd.random() > 0.07:
                centre = math.exp(-((jx - 1) / 30.0) ** 2)
                ceiling = 0.8 + 2.0 * centre if y < 24 else 1.4 + 2.8 * centre
                if y < 3.4:
                    ceiling = 1.25
                h = 0.3 + (ceiling - 0.3) * rnd.random() ** 1.7
                if far and rnd.random() < 0.035:
                    h = rnd.uniform(4.2, 6.8)
                block(jx, jy, cell, h, far)
            x += cell
        y += cell

# ---------------------------------------------------------------- ground, water, quay, hills
def sheet(mat, x0, x1, y0, y1, z):
    me = mesh_from("sheet", [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)], mat)
    return place(me, (0, 0, 0))


sheet(water_material(), -220, 220, -120, 0.0, 0.0)
sheet(ground_material(), -220, 220, 0.4, 190, 0.02)
box(STONE, 0, 0.05, -0.2, 200, 0.85, 0.45)
box(GLOW, 0, -0.385, 0.16, 200, 0.012, 0.035, (1.0, 0.55, 0.2, 2.2))
x = -44.0
while x < 44:
    strut(DARK, (x, -0.28, 0.25), (x, -0.28, 0.74), 0.035)
    lamp(x, -0.28, 0.79, 0.062, (1.0, 0.56, 0.2), 34.0)
    x += 1.55

hill_rnd = random.Random(5)
verts, faces = [], []
xs = [-260 + i * 4 for i in range(131)]
for i, hx in enumerate(xs):
    top = 7.5 + 4.2 * math.sin(hx * 0.031 + 1.2) + 2.6 * math.sin(hx * 0.083) + hill_rnd.uniform(-0.5, 0.5)
    verts += [(hx, 165, 0), (hx, 172, max(1.5, top))]
    if i:
        a = (i - 1) * 2
        faces.append((a, a + 2, a + 3, a + 1))
place(mesh_from("hills", verts, faces, hill_material()), (0, 0, 0))

# ---------------------------------------------------------------- bridge: lands on the quay, runs out toward the right
B0, B1 = (3.0, 0.25), (28.0, -13.0)
DECK = 1.3
blen = math.hypot(B1[0] - B0[0], B1[1] - B0[1])
along = ((B1[0] - B0[0]) / blen, (B1[1] - B0[1]) / blen)
across = (-along[1], along[0])
angle = math.atan2(along[1], along[0])
PYLONS, PYLON_H = (0.21, 0.52), 7.6


def bp(t, side=0.0, z=DECK):
    return (B0[0] + (B1[0] - B0[0]) * t + across[0] * side, B0[1] + (B1[1] - B0[1]) * t + across[1] * side, z)


def deck_z(t):
    return 0.35 + (DECK - 0.35) * min(1.0, t / 0.13)


RED = (1.0, 0.10, 0.05)
AMBER = (1.0, 0.58, 0.18)
steps = 60
for i in range(steps):
    t0, t1 = i / steps * 1.12, (i + 1) / steps * 1.12
    strut(STONE, bp(t0, 0, deck_z(t0) - 0.12), bp(t1, 0, deck_z(t1) - 0.12), 0.001)
    for side in (-0.55, -0.28, 0.0, 0.28, 0.55):
        strut(STONE, bp(t0, side, deck_z(t0) - 0.16), bp(t1, side, deck_z(t1) - 0.16), 0.29)
    for side in (-0.72, 0.72):
        strut(GLOW, bp(t0, side, deck_z(t0) - 0.02), bp(t1, side, deck_z(t1) - 0.02), 0.07, (*AMBER, 3.6))
        lamp(*bp(t0, side, deck_z(t0) + 0.30), 0.038, (1.0, 0.82, 0.55), 15.0)
# the ramp onto the quay and a few piers under the approach
box(STONE, B0[0], B0[1], 0.0, 1.5, 1.6, 0.36, rot=angle)
for t in (0.07, 0.15):
    for side in (-0.45, 0.45):
        strut(STONE, bp(t, side, 0.0), bp(t, side, deck_z(t) - 0.2), 0.2)
for t in PYLONS:
    foot = bp(t, 0, 0)
    box(STONE, foot[0], foot[1], 0.0, 0.9, 2.3, 0.5, rot=angle)
    for side in (-0.86, 0.86):
        strut(STONE, bp(t, side, 0.3), bp(t, side * 0.74, PYLON_H), 0.34)
        strut(GLOW, bp(t, side * 1.2, 0.5), bp(t, side * 0.98, PYLON_H - 0.2), 0.07, (*AMBER, 3.6))
        lamp(*bp(t, side * 0.74, PYLON_H + 0.16), 0.1, RED, 60.0)
    for z in (DECK + 1.9, PYLON_H - 0.3):
        strut(STONE, bp(t, -0.7, z), bp(t, 0.7, z), 0.2)
        strut(GLOW, bp(t - 0.006, -0.66, z - 0.1), bp(t - 0.006, 0.66, z - 0.1), 0.05, (*AMBER, 6.0))


def cable(t0, z0, t1, z1, sag, n=40):
    """One continuous lit cable on each side, with hangers down to the deck."""
    for side in (-0.64, 0.64):
        prev = None
        for i in range(n + 1):
            f = i / n
            t = t0 + (t1 - t0) * f
            z = z0 + (z1 - z0) * f - sag * 4 * f * (1 - f)
            here = bp(t, side, z)
            if prev:
                strut(GLOW, prev, here, 0.045, (1.0, 0.74, 0.40, 1.5))
            lamp(*here, 0.042, (1.0, 0.84, 0.55), 11.0)
            if i % 2 == 0 and z > deck_z(t) + 0.15:
                strut(GLOW, bp(t, side, deck_z(t)), here, 0.016, (0.9, 0.7, 0.5, 0.6))
            prev = here


cable(0.015, deck_z(0.015), PYLONS[0], PYLON_H, 0.55)
cable(PYLONS[0], PYLON_H, PYLONS[1], PYLON_H, PYLON_H - DECK - 0.55)
cable(PYLONS[1], PYLON_H, 1.04, DECK, 0.7)

# ---------------------------------------------------------------- the legs of the big wheel (the wheel turns in compose.py)
WHEEL = {"x": -18.6, "y": -0.35, "z": 4.25, "r": 3.35}
for side in (-1, 1):
    for depth in (-0.3, 0.3):
        strut(STONE, (WHEEL["x"] + side * 1.55, WHEEL["y"] + depth, 0.1), (WHEEL["x"], WHEEL["y"] + depth, WHEEL["z"]), 0.09)


# ---------------------------------------------------------------- sky
def build_world():
    world = bpy.data.worlds.new("sky")
    scene.world = world
    world.use_nodes = True
    g = Graph(world.node_tree)
    co = g.node("ShaderNodeTexCoord").outputs["Generated"]
    x, y, z = g.split(co)
    base = g.ramp(g.math("MAXIMUM", z, 0.0), [
        (0.0, (0.235, 0.105, 0.062)), (0.035, (0.150, 0.082, 0.082)), (0.085, (0.052, 0.062, 0.115)),
        (0.17, (0.017, 0.042, 0.108)), (0.30, (0.0055, 0.016, 0.052)), (0.65, (0.0014, 0.004, 0.016))])
    wisps = g.noise(g.vec(g.mul(x, 1.6), g.mul(y, 1.6), g.mul(z, 9.0)), 1.7, 7.0, 0.62)
    cover = g.math("MULTIPLY", g.math("SUBTRACT", wisps, 0.47, clamp=True), 4.2, clamp=True)
    lit = g.ramp(g.math("MAXIMUM", z, 0.0), [(0.02, (0.20, 0.085, 0.062)), (0.13, (0.085, 0.055, 0.085)),
                                             (0.32, (0.020, 0.030, 0.066))])
    mix = g.node("ShaderNodeMix", data_type="RGBA")
    g.put(mix.inputs["Factor"], g.mul(cover, 0.82))
    g.put(mix.inputs["A"], base)
    g.put(mix.inputs["B"], lit)
    bg = g.node("ShaderNodeBackground")
    g.put(bg.inputs["Color"], mix.outputs["Result"])
    bg.inputs["Strength"].default_value = 1.0
    o = g.node("ShaderNodeOutputWorld")
    g.tree.links.new(bg.outputs[0], o.inputs["Surface"])


build_world()

# ---------------------------------------------------------------- camera and render
cam = bpy.data.cameras.new("cam")
cam.lens, cam.sensor_width, cam.sensor_fit = LENS, SENSOR, "HORIZONTAL"
cam.shift_y = (HORIZON - 0.5) * 9 / 16
cam.clip_end = 2000
camera = link(bpy.data.objects.new("cam", cam))
camera.location = CAM
camera.rotation_euler = (math.pi / 2, 0, 0)
scene.camera = camera

r = scene.render
r.engine = "CYCLES"
r.resolution_x, r.resolution_y = args.width, args.width * 9 // 16
r.resolution_percentage = 100
c = scene.cycles
c.device = "CPU"
c.samples = args.samples
c.use_adaptive_sampling = True
c.adaptive_threshold = 0.025
c.use_denoising = True
c.denoiser = "OPENIMAGEDENOISE"
c.max_bounces = 4
c.diffuse_bounces = 1
c.glossy_bounces = 3
c.sample_clamp_indirect = 8.0
c.filter_width = 1.25
layer = scene.view_layers[0]
layer.use_pass_z = True
layer.use_pass_position = True
layer.use_pass_normal = True
try:
    r.image_settings.media_type = "MULTI_LAYER_IMAGE"
except (AttributeError, TypeError):
    pass
r.image_settings.file_format = "OPEN_EXR_MULTILAYER"
r.image_settings.color_depth = "32"
r.filepath = str(out / "plate.exr")

meta = {
    "width": args.width,
    "camera": {"pos": CAM, "focal": LENS / SENSOR, "horizon": HORIZON},
    "towers": towers,
    "beacons": beacons,
    "wheel": WHEEL,
    "bridge": {"from": B0, "to": B1, "deck": DECK},
    "total": data.get("total", 0),
    "merged": data.get("merged", 0),
}
(out / "meta.json").write_text(json.dumps(meta))
bpy.ops.render.render(write_still=True)
print("rendered", r.filepath)
