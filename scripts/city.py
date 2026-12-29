#!/usr/bin/env python3
"""Draw an animated 3D city from a year of GitHub contributions.

Every building is one day: the busier the day, the taller the tower.
Usage: city.py OUT.svg            (needs GITHUB_TOKEN)
       city.py OUT.svg data.json  (offline preview)
"""
import json
import os
import random
import sys
import urllib.request

USER = os.environ.get("CITY_USER", "phnxash")
NAME = "Ashish Vegesna"
TAGLINE = "CS student · Open-source contributor · Aspiring AI engineer"

W, H = 1200, 740
# Set by frame(): half width and height of one ground tile, origin and scale.
HW, HH, X0, Y0, K = 18, 9, 190, 150, 1.0

QUERY = """query($u:String!,$q:String!){
  user(login:$u){contributionsCollection{contributionCalendar{
    totalContributions weeks{contributionDays{contributionCount weekday}}}}}
  search(query:$q,type:ISSUE){issueCount}}"""


def fetch():
    """Return (weeks, total, merged pull requests in other people's projects)."""
    variables = {"u": USER, "q": f"is:pr is:merged is:public author:{USER} -user:{USER}"}
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": QUERY, "variables": variables}).encode(),
        headers={"Authorization": "bearer " + os.environ["GITHUB_TOKEN"]},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        reply = json.load(response)
    if reply.get("errors"):
        sys.exit(f"GitHub API error: {reply['errors']}")
    calendar = reply["data"]["user"]["contributionsCollection"]["contributionCalendar"]
    weeks = [
        [[day["weekday"], day["contributionCount"]] for day in week["contributionDays"]]
        for week in calendar["weeks"]
    ]
    return weeks, calendar["totalContributions"], reply["data"]["search"]["issueCount"]


def active_weeks(weeks):
    """The most recent stretch holding 90% of the year's work (at least 10 weeks)."""
    weekly = [sum(count for _, count in week) for week in weeks]
    wanted = 0.9 * sum(weekly)
    n = next((n for n in range(1, len(weeks) + 1) if sum(weekly[-n:]) >= wanted), len(weeks))
    return weeks[-max(10, n):]


def frame(n):
    """Size the city so that n weeks fill the picture."""
    global HW, HH, X0, Y0, K
    HW = min(44.0, 1000 / (n + 10))
    HH = HW / 2
    K = HW / 18
    X0 = W / 2 - (n - 9) * HW / 2
    Y0 = 205


def pt(i, j, z=0):
    """Ground position (week i, weekday j, height z) to screen position."""
    return X0 + (i - j) * HW, Y0 + (i + j) * HH - z


def poly(points, fill, extra=""):
    coords = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{coords}" fill="{fill}"{extra}/>'


def shade(colour, factor):
    return "#" + "".join(f"{min(255, int(int(colour[k:k + 2], 16) * factor)):02x}" for k in (1, 3, 5))


def box(i, j, di, dj, z, h, colour):
    """A block: top face plus the two faces the viewer can see."""
    top = [pt(i, j, z + h), pt(i + di, j, z + h), pt(i + di, j + dj, z + h), pt(i, j + dj, z + h)]
    left = [pt(i, j + dj, z + h), pt(i + di, j + dj, z + h), pt(i + di, j + dj, z), pt(i, j + dj, z)]
    right = [pt(i + di, j + dj, z + h), pt(i + di, j, z + h), pt(i + di, j, z), pt(i + di, j + dj, z)]
    return poly(left, shade(colour, 0.68)) + poly(right, shade(colour, 0.48)) + poly(top, colour)


def windows(i, j, size, h, rng):
    """Lit windows on both visible faces of a tall building."""
    out = []
    floor = 7 * K
    while floor + 5 * K < h - 3 * K:
        for face in ("left", "right"):
            for u in (0.18, 0.6):
                if rng.random() > 0.55:
                    continue
                if face == "left":
                    a, b = (i + u * size, j + size), (i + (u + 0.22) * size, j + size)
                else:
                    a, b = (i + size, j + u * size), (i + size, j + (u + 0.22) * size)
                quad = [pt(*a, floor + 5 * K), pt(*b, floor + 5 * K), pt(*b, floor), pt(*a, floor)]
                blink = ""
                if rng.random() < 0.18:
                    blink = (f'><animate attributeName="opacity" values=".9;.15;.9" '
                             f'dur="{rng.uniform(2.5, 6):.1f}s" begin="-{rng.uniform(0, 6):.1f}s" '
                             f'repeatCount="indefinite"/></polygon')
                window = poly(quad, "#ffeab5", ' opacity=".8"')
                out.append(window.replace("/>", blink + ">") if blink else window)
        floor += 10 * K
    return "".join(out)


def city(weeks, rng):
    counts = sorted(c for week in weeks for _, c in week if c)
    cap = counts[int(len(counts) * 0.95)] if counts else 1
    cuts = [counts[int(len(counts) * q)] for q in (0.25, 0.5, 0.75)] if counts else [1, 2, 3]
    colours = ["#8a55a6", "#c0628f", "#ee8272", "#ffc98a"]
    cells = [(i, day, count) for i, week in enumerate(weeks) for day, count in week]
    cells.sort(key=lambda cell: cell[0] + cell[1])  # back to front
    out = [box(-0.5, -0.5, len(weeks) + 1, 8, -16 * K, 16 * K, "#2b2150")]
    for i, j, count in cells:
        if not count:
            out.append(box(i + 0.09, j + 0.09, 0.82, 0.82, 0, 3 * K, "#3d2f6b"))
            continue
        height = (10 + 68 * (min(count, cap) / cap) ** 0.6) * K
        colour = colours[sum(count > cut for cut in cuts)]
        out.append(box(i + 0.09, j + 0.09, 0.82, 0.82, 0, height, colour))
        if height > 24 * K:
            out.append(windows(i + 0.09, j + 0.09, 0.82, height, rng))
    return "".join(out)


def railway(length):
    """An elevated line in front of the city, with a train looping along it."""
    out = [box(i, 8.75, 0.22, 0.22, -16 * K, 22 * K, "#4a3a78") for i in range(-1, length + 2, 3)]
    out.append(box(-2, 8.4, length + 4, 0.9, 6 * K, 3 * K, "#6a558f"))
    for edge in (8.55, 9.15):
        (x1, y1), (x2, y2) = pt(-2, edge, 9 * K), pt(length + 2, edge, 9 * K)
        out.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="#d9c6ee" stroke-width="1.2"/>')

    cars = []
    for n in range(4):
        i, engine = n * 1.65, n == 3
        colour = "#ffb36b" if engine else "#f4ecff"
        cars.append(box(i, 8.45, 1.5, 0.8, 10 * K, 17 * K, colour))
        cars.append(box(i + 0.1, 8.55, 1.3, 0.6, 27 * K, 3 * K, "#e56f7d"))
        for u in (0.12, 0.45, 0.78) if not engine else (0.55,):
            a, b = i + u * 1.5, i + (u + (0.2 if not engine else 0.32)) * 1.5
            cars.append(poly([pt(a, 9.25, 23 * K), pt(b, 9.25, 23 * K), pt(b, 9.25, 16 * K), pt(a, 9.25, 16 * K)], "#453a7a"))
    hx, hy = pt(4 * 1.65 - 0.1, 8.85, 17 * K)
    cars.append(f'<circle cx="{hx}" cy="{hy}" r="15" fill="url(#lamp)"/>'
                f'<circle cx="{hx}" cy="{hy}" r="2.6" fill="#fffbe6"/>')

    start, run = -9, length + 13
    sx, sy = start * HW, start * HH
    ex, ey = (start + run) * HW, (start + run) * HH
    out.append(
        f'<g>{"".join(cars)}<animateTransform attributeName="transform" type="translate" '
        f'from="{sx} {sy}" to="{ex} {ey}" dur="15s" repeatCount="indefinite"/></g>'
    )
    return "".join(out)


def phoenix(rng):
    """A bird of fire crossing the sky, trailing embers."""
    path = "M-140 470C60 240 330 205 520 245C720 290 900 310 1360 200"
    dur = 13
    motion = (f'<animateMotion dur="{dur}s" repeatCount="indefinite" path="{path}" '
              'rotate="auto" begin="{begin}s"/>')
    out = []
    for k in range(34):
        lag = 0.07 + k * 0.045
        radius = max(0.8, 3.6 - k * 0.08)
        colour = rng.choice(["#ffd27a", "#ff9a5c", "#ff6b6b", "#ffe9a8"])
        out.append(
            f'<circle cx="{-46 - rng.uniform(0, 14):.0f}" cy="{rng.uniform(-9, 9):.0f}" r="{radius:.1f}" '
            f'fill="{colour}" opacity="{max(0.12, 0.95 - k * 0.025):.2f}">'
            + motion.format(begin=f"-{dur - lag:.3f}") + "</circle>"
        )

    def morph(a, b, extra="", seconds=0.9):
        return (f'<path d="{a}" {extra}><animate attributeName="d" values="{a};{b};{a}" '
                f'dur="{seconds}s" repeatCount="indefinite"/></path>')

    up = ("M8-3C4-26-10-52-46-66C-36-52-36-46-42-42C-30-42-28-36-34-30"
          "C-22-32-20-24-26-18C-16-18-12-8-14 1Z")
    down = ("M8-3C4 14-10 34-46 50C-36 36-36 32-42 28C-30 28-28 24-34 18"
            "C-22 20-20 14-26 10C-16 10-12 6-14 1Z")
    far_up = ("M12-4C12-24 4-44-20-58C-14-44-14-40-18-36C-10-36-8-30-12-26"
              "C-4-26-2-20-6-14C0-12 0-8-2-2Z")
    far_down = ("M12-4C12 10 4 26-20 40C-14 28-14 24-18 22C-10 22-8 18-12 14"
                "C-4 14-2 10-6 8C0 6 0 4-2-2Z")
    tail_a = ("M-12 0C-34-4-52-18-88-14C-66-8-60-2-48 0C-64 2-82 4-104 16C-74 12-56 12-44 6"
              "C-52 14-62 24-80 30C-52 28-30 14-12 5Z")
    tail_b = ("M-12 0C-34-2-52-4-92-24C-72-10-62-4-48 0C-64 6-84 14-102 8C-76 18-56 10-44 6"
              "C-52 10-66 16-86 20C-52 28-30 12-12 5Z")
    bird = [
        '<circle r="52" fill="url(#lamp)" opacity=".7"/>',
        morph(far_up, far_down, 'fill="#e2485a"'),
        morph(tail_a, tail_b, 'fill="url(#fire)"', 1.3),
        '<path d="M-16 2C-6-9 12-10 22-5C25-10 33-11 36-6L45-3L35-1C31 7 14 11-2 8Z" fill="url(#fire)"/>',
        '<path d="M28-9C24-19 16-21 9-20C17-17 19-13 21-7Z" fill="#ffd27a"/>',
        '<circle cx="32" cy="-5" r="1.5" fill="#2a1440"/>',
        morph(up, down, 'fill="url(#fire)"'),
    ]
    out.append(f'<g>{"".join(bird)}' + motion.format(begin=0) + "</g>")
    return "".join(out)


def longest_streak(weeks):
    best = run = 0
    for week in weeks:
        for _, count in week:
            run = run + 1 if count else 0
            best = max(best, run)
    return best


def render(weeks, total, merged):
    rng = random.Random(7)
    stars = "".join(
        f'<circle cx="{rng.randint(10, W - 10)}" cy="{rng.randint(10, 330)}" r="{rng.choice([0.9, 1.2, 1.7])}" '
        f'fill="#fff" opacity=".7"><animate attributeName="opacity" values=".15;.95;.15" '
        f'dur="{rng.uniform(2.5, 5.5):.1f}s" begin="-{rng.uniform(0, 5):.1f}s" repeatCount="indefinite"/></circle>'
        for _ in range(80)
    )
    stats = [(total, "contributions in the last year"),
             (merged, "merged PRs in other projects"),
             (longest_streak(weeks), "day longest streak")]
    shown = active_weeks(weeks)
    frame(len(shown))
    panel = "".join(
        f'<text x="1152" y="{548 + 76 * n}" text-anchor="end" font-size="50" font-weight="700" '
        f'style="fill:{colour}">{value}</text>'
        f'<text x="1152" y="{574 + 76 * n}" text-anchor="end" font-size="23" opacity=".9">{label}</text>'
        for n, ((value, label), colour) in enumerate(zip(stats, ["#ffc98a", "#ee8272", "#d9a7ff"]))
    )
    length = len(shown)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="{NAME}: a 3D city built from {total} contributions, with a train running past and a phoenix flying over">
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#120d2b"/><stop offset=".6" stop-color="#2a1b4d"/><stop offset="1" stop-color="#5b2d62"/></linearGradient>
<linearGradient id="fire" gradientUnits="userSpaceOnUse" x1="44" y1="0" x2="-100" y2="0"><stop offset="0" stop-color="#fff1b8"/><stop offset=".35" stop-color="#ffa24f"/><stop offset=".75" stop-color="#ff5f63"/><stop offset="1" stop-color="#b9408f"/></linearGradient>
<radialGradient id="lamp"><stop offset="0" stop-color="#ffd9a0" stop-opacity=".75"/><stop offset="1" stop-color="#ffd9a0" stop-opacity="0"/></radialGradient>
<clipPath id="frame"><rect width="{W}" height="{H}" rx="20"/></clipPath>
</defs>
<style>text{{font-family:'Segoe UI',Ubuntu,Helvetica,Arial,sans-serif;fill:#fff}}</style>
<g clip-path="url(#frame)">
<rect width="{W}" height="{H}" fill="url(#sky)"/>
{stars}
<circle cx="128" cy="96" r="96" fill="url(#lamp)"/>
<circle cx="128" cy="96" r="38" fill="#ffe3bd"/>
<text x="1152" y="74" text-anchor="end" font-size="64" font-weight="700">{NAME}</text>
<text x="1152" y="116" text-anchor="end" font-size="27" opacity=".92">{TAGLINE}</text>
<text x="1152" y="152" text-anchor="end" font-size="22" opacity=".65">Each tower is one day · my last {length} weeks</text>
{city(shown, rng)}
{railway(length)}
{phoenix(rng)}
{panel}
</g>
</svg>
"""


def main():
    if len(sys.argv) > 2:
        with open(sys.argv[2]) as handle:
            weeks, total, merged = json.load(handle)
    else:
        weeks, total, merged = fetch()
    with open(sys.argv[1], "w", encoding="utf-8") as handle:
        handle.write(render(weeks, total, merged))


if __name__ == "__main__":
    main()
