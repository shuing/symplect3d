"""The theory plates. Curves and contours come from examples/figure_data.rs."""

import re
from math import cos, pi, sin

import numpy as np

from svg import Plate, mix, num, panels, polyline, region, rgb

MINUS = "\u2212"


def pairs(values, n=2):
    return np.asarray(values, float).reshape(-1, n)


def frame(x, y, box):
    """Map from the ranges x and y to the box (left, top, width, height)."""
    left, top, w, h = box
    return lambda a, b: (left + (a - x[0]) / (x[1] - x[0]) * w,
                         top + h - (b - y[0]) / (y[1] - y[0]) * h)


def cells(shape, box):
    """Map from the columns and rows of a grid to the box."""
    left, top, w, h = box
    return lambda a, b: (left + a * w / (shape[1] - 1), top + b * h / (shape[0] - 1))


def curve(to, x, y):
    return [to(a, b) for a, b in zip(x, y)]


def arrow(p, a, b, color, width=1.8, size=8):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.hypot(*(b - a))
    side = np.array([-d[1], d[0]])
    p.line([a, b - d * size * 0.6], color, width)
    p.path(polyline([b, b - d * size + side * size * 0.42, b - d * size - side * size * 0.42],
                    closed=True), fill=color)


def march(data, theme, narrow):
    d = data["march"]
    grid = np.reshape(d["field"], (111, 211))
    if narrow:
        views = [((-0.35, 4.4), 400 / 4.75, 0, ("hit",)), ((-0.35, 7.95), 400 / 8.3, 376, ("miss",))]
        p = Plate(400, 376 + 400 / 8.3 * 4.3, theme, "Two rays march through a distance field")
    else:
        views = [((-0.35, 7.95), 1000 / 8.3, 0, ("miss", "hit"))]
        p = Plate(1000, 1000 / 8.3 * 4.3, theme, "Two rays march through a distance field")
    for x, scale, top, rays in views:
        def to(a, b):
            return (a - x[0]) * scale, top + (3.95 - b) * scale

        def cell(a, b):
            return to(-0.4 + a * 0.04, 4.0 - b * 0.04)

        for i in range(1, 9):
            p.path(region(grid, i * 0.25, cell), "hair", 0.9)
        p.path(region(-grid, 0, cell), fill="solid")
        for name in rays:
            steps = pairs(d[name], 3)
            color = "ember" if name == "hit" else "slate"
            for a, b, r in steps:
                p.circle(*to(a, b), r * scale, color, opacity=0.07)
                p.circle(*to(a, b), r * scale, stroke=color, width=1.3)
            end = steps[-1]
            tail = steps[0] + (end - steps[0]) * (1.0 if name == "hit" else 1.12)
            p.line([to(*steps[0][:2]), to(*tail[:2])], color, 2.2)
            for a, b, r in steps:
                p.circle(*to(a, b), 3 if r > 0.05 else 2.2, color)
        first = d[rays[-1]][2]
        eye = np.array(to(0.0, 1.9))
        rim = to(first * cos(1.15), 1.9 + first * sin(1.15))
        p.line([eye, rim], "ink", 1.2, dash="4 4")
        mid = (eye + rim) / 2
        p.text(mid[0] + 9, mid[1] + 4, "d", 19, font="serif", italic=True, halo=True)
        p.circle(*eye, 5, "ink")
        p.text(eye[0] + (6 if narrow else -4), eye[1] + 24, "eye", 15, halo=True)
        if "hit" in rays:
            hit, n = np.array(d["hit"][-3:-1]), np.array(d["hit_normal"][:2])
            arrow(p, to(*hit), to(*(hit + n * 0.62)), "ink")
            at = to(*(hit + n * 0.62))
            p.text(at[0] - 8, at[1] - 4, "n", 19, "ink", "end", "serif", italic=True, halo=True)
            at = to(2.0, 0.3)
            p.text(*at, "hit", 16, weight=600, halo=True, anchor="middle")
        if "miss" in rays:
            p.text(*to(7.25 if narrow else 7.62, 1.0 if narrow else 1.42), "miss", 16, "ink", "middle", weight=600, halo=True)
    return p


def union(data, theme, narrow):
    boxes, w, h = panels(3, narrow, 2.0 / 3.2)
    p = Plate(w, h, theme, "A smooth union of two spheres for three values of k")
    base = np.reshape(data["union"]["k0"], (97, 145))[8:-8, 8:-8]
    for name, k, box in zip(("k0", "k1", "k2"), ("0", "0.5", "1.0"), boxes):
        grid = np.reshape(data["union"][name], (97, 145))[8:-8, 8:-8]
        to = cells(grid.shape, box)
        for i in range(1, 7):
            p.path(region(grid, i * 0.12, to), "hair", 1)
        p.path(region(-grid, 0, to), fill="solid")
        for i in range(1, 5):
            p.path(region(-grid, i * 0.12, to), "muted", 0.8, opacity=0.6)
        if name != "k0":
            p.path(region(-base, 0, to), "ember", 1.8, dash="5 5")
        # Clean edges where the open contours were closed along the frame.
        edge(p, box)
        p.text(box[0], box[1] + box[3] + 24, "k", 19, font="serif", italic=True)
        p.text(box[0] + 15, box[1] + box[3] + 24, f"= {k}", 16)
    return p


def edge(p, box, thick=5):
    x, y, w, h = box
    outer = f"M{num(x - thick)} {num(y - thick)}h{num(w + 2 * thick)}v{num(h + 2 * thick)}"
    inner = f"M{num(x + 2)} {num(y + 2)}v{num(h - 4)}h{num(w - 4)}v{num(4 - h)}Z"
    p.path(f"{outer}h{num(-w - 2 * thick)}Z{inner}", fill="paper", rule="evenodd")


def shadow(data, theme, narrow):
    boxes, w, h = panels(3, narrow, 0.86)
    p = Plate(w, h, theme, "The shadow of a ball for three values of k")
    sun = np.array([-0.55, 1.0]) / np.hypot(0.55, 1.0)
    side = np.array([sun[1], -sun[0]])
    for name, box in zip(("k4", "k12", "k64"), boxes):
        x, y, bw, bh = box
        scale = bw / 3.6
        ground = y + 1.95 * scale

        def to(q):
            return x + (q[0] + 1.0) * scale, ground - q[1] * scale

        ball = np.array([0.0, 1.2])
        for s in (-1, 1):
            touch = ball + side * 0.5 * s
            p.line([to(touch + sun * min(0.9, (1.93 - touch[1]) / sun[1])),
                    to(touch - sun * touch[1] / sun[1])], "muted", 1, dash="3 5")
        p.circle(*to(ball), 0.5 * scale, "solid")
        light = np.asarray(data["shadow"][name])
        cw = bw / len(light)
        strip = 0.2 * scale
        for i, v in enumerate(light):
            shade = mix("#23253A", "#E9DCC6", v)
            p.rect(x + i * cw, ground, cw + 1, strip, shade)
        low, high = ground + strip + bh * 0.24 + 12, ground + strip + 16
        p.line([(x, low), (x + bw, low)], "hair", 1)
        p.line([(x, high), (x + bw, high)], "hair", 1)
        plot = frame((0, len(light) - 1), (0, 1), (x, high, bw, low - high))
        p.line(curve(plot, range(len(light)), light), "ember", 2.4)
        p.text(x + bw, high + 17, "1", 14, "muted", "end")
        p.text(x + bw, low - 6, "0", 14, "muted", "end")
        p.text(x, y + bh + 26, "k", 19, font="serif", italic=True)
        p.text(x + 15, y + bh + 26, f"= {name[1:]}", 16)
    return p


def clouds(data, theme, narrow):
    boxes, w, h = panels(4, narrow, 0.5, columns=2)
    p = Plate(w, h, theme, "Four steps from noise to a cloud")
    c = data["clouds"]
    steps = [("noise", "noise", 0.24, 0.66), ("shaped", "× height profile", 0.0, 0.66),
             ("body", f"{MINUS} (1 {MINUS} coverage)", 0.0, 0.232),
             ("detail", f"{MINUS} fine detail", 0.0, 0.196)]
    for i, ((key, label, low, high), box) in enumerate(zip(steps, boxes)):
        grid = np.reshape(c[key], (81, 161))
        to = cells(grid.shape, box)
        sky = mix(p.c["slate"], p.c["paper"], 0.35 if theme == "light" else 0.6)
        p.rect(*box, sky)
        for j in range(8):
            level = low + (high - low) * (j + 0.02) / 8
            cloud = "#FFFFFF" if theme == "light" else "#E8E2D8"
            tone = mix(sky, cloud, (j + 1) / 8)
            p.path(region(grid, level, to), fill=tone)
        if i >= 2:
            p.path(region(grid, 0, to), "ember", 1.8)
        edge(p, box)
        p.text(box[0], box[1] + box[3] + 23, f"{i + 1}", 16, weight=600)
        p.text(box[0] + 18, box[1] + box[3] + 23, label, 16)
    return p


def waves(data, theme, narrow):
    d = data["waves"]
    width, side = (400, 20) if narrow else (1000, 28)
    n = 281 if narrow else 641
    span = width - 2 * side
    scale = span / ((n - 1) * 0.025)
    x = side + np.arange(n) * 0.025 * scale
    if narrow:
        scale *= 0.85
    p = Plate(width, 0, theme, "Three waves add up to the sea")
    y = 20
    for key, label, room in (("main", "swell", 0.65), ("side", "crossing swell", 0.25),
                             ("ripple", "ripples", 0.13)):
        p.text(side, y + 15, label, 16)
        y += 30 + room * scale
        p.line([(side, y), (width - side, y)], "hair", 1)
        p.line(np.c_[x, y - np.asarray(d[key][:n]) * scale], "slate", 2)
        y += room * scale + 14
    p.line([(side, y), (width - side, y)], "ink", 1)
    y += 14
    p.text(side, y + 15, "sum", 16, weight=600)
    y += 34 + 0.9 * scale
    top = np.c_[x, y - np.asarray(d["height"][:n]) * scale]
    floor = y + 1.15 * scale
    p.path(polyline(np.r_[top, [[x[-1], floor], [x[0], floor]]], closed=True), fill="band")
    p.line(top, "slate", 2.4)
    foam = np.asarray(d["foam"][:n])
    # A ribbon above the surface, as thick as the foam is dense.
    slope = np.gradient(top, axis=0)
    up = np.c_[slope[:, 1], -slope[:, 0]] / np.hypot(*slope.T)[:, None]
    crust = top + up * (foam * (9 if narrow else 13))[:, None]
    p.path(polyline(np.r_[top, crust[::-1]], closed=True), "ember", 0.6, fill="ember")
    late = np.arange(n) > n * 0.3
    crest = int(np.argmax(np.where(foam * late > 0.7, np.asarray(d["height"][:n]), -9)))
    if narrow:
        p.text(side + 82, top[60][1] - 26, "foam", 16)
    else:
        p.text(top[crest][0], top[crest][1] - 24, "foam", 16, "ink", "middle")
    p.h = floor
    return p


def phase(data, theme, narrow):
    kept, lost = pairs(data["oscillator"]["semi_implicit"]), pairs(data["oscillator"]["explicit"])
    if narrow:
        left, right, w, h = (20, 20, 360, 360), (44, 432, 336, 230), 400, 716
    else:
        left, right, w, h = (28, 24, 440, 440), (556, 52, 416, 366), 1000, 488
    p = Plate(w, h, theme, "Phase space and energy of two Euler methods")
    to = frame((-3.15, 3.15), (-3.15, 3.15), left)
    p.line([to(-3.1, 0), to(3.1, 0)], "hair", 1)
    p.line([to(0, -3.1), to(0, 3.1)], "hair", 1)
    p.text(*np.add(to(3.1, 0), (0, 22)), "position", 15, "muted", "end")
    p.text(*np.add(to(0, -3.1), (10, 0)), "velocity", 15, "muted")
    p.line([to(a, b) for a, b in lost], "ember", 1.6)
    for a, b in lost:
        p.circle(*to(a, b), 3, "ember")
    for a, b in kept[:32]:
        p.circle(*to(a, b), 3.4, "slate")
    p.line([to(a, b) for a, b in kept[:33]], "slate", 1.6)
    p.circle(*to(1, 0), 5.5, "paper", "ink", 2)
    p.text(*np.add(to(1, 0), (12, -10)), "start", 15, halo=True)

    energy = [(q ** 2).sum(1) for q in (lost, kept[:61])]
    plot = frame((0, 60), (0, 11), right)
    for v in (0, 5, 10):
        p.line([plot(0, v), plot(60, v)], "hair", 1)
        p.text(*np.add(plot(0, v), (-8, 5)), str(v), 14, "muted", "end")
    for v in (0, 20, 40, 60):
        p.text(*np.add(plot(v, 0), (0, 22)), str(v), 14, "muted", "middle")
    p.text(*np.add(plot(60, 0), (0, 42)), "steps", 15, "muted", "end")
    p.text(right[0] - 20, right[1] - 14, "energy", 15, "muted")
    p.line(curve(plot, range(61), energy[0]), "ember", 2.4)
    p.line(curve(plot, range(61), energy[1]), "slate", 2.4)
    p.text(*np.add(plot(43, energy[0][43]), (-12, -8)), "explicit Euler", 16, "ink", "end")
    p.text(*np.add(plot(60, 1), (0, -12)), "semi-implicit Euler", 16, "ink", "end", halo=True)
    return p


def tone(data, theme, narrow):
    d = data["tone"]
    if narrow:
        left, right, w, h = (44, 40, 336, 250), (20, 372, 360, 0), 400, 582
    else:
        left, right, w, h = (62, 44, 420, 300), (548, 44, 424, 0), 1000, 408
    p = Plate(w, h, theme, "Tone curve and a brightening orange light")
    plot = frame((-8, 5), (0, 1), left)
    for v in (0, 0.5, 1):
        p.line([plot(-8, v), plot(5, v)], "hair", 1)
        p.text(*np.add(plot(-8, v), (-8, 5)), f"{v:g}", 14, "muted", "end")
    for v in (-8, -4, 0, 4):
        label = f"+{v}" if v > 0 else str(v).replace("-", MINUS)
        p.text(*np.add(plot(v, 0), (0, 22)), label, 14, "muted", "middle")
    p.text(*np.add(plot(5, 0), (0, 42)), "stops from middle gray", 15, "muted", "end")
    p.text(left[0] - (24 if narrow else 34), left[1] - 16, "pixel value", 15, "muted")
    x = np.linspace(-8, 5, 131)
    p.line(curve(plot, x, d["clip"]), "clay", 2.2, dash="6 5")
    p.line(curve(plot, x, d["gray"]), "ember", 2.8)
    p.text(*np.add(plot(-0.2, 0.62), (-14, -6)), "tonemap_agx", 15, "ink", "end", "mono", halo=True)
    p.text(*np.add(plot(1.4, 0.62), (14, 6)), "clipped", 16, "ink", halo=True)
    x0, y0, rw, _ = right
    tall = 62 if narrow else 118
    for key, label in (("orange_clip", "clipped"), ("orange", "tonemap_agx")):
        colors = pairs(d[key], 3)
        cw = rw / len(colors)
        for i, color in enumerate(colors):
            p.rect(x0 + i * cw, y0, cw + 1, tall, rgb(color))
        p.text(x0, y0 + tall + 22, label, 15, font="mono" if key == "orange" else "sans")
        y0 += tall + 40
    p.text(x0 + rw, y0 - 18, "brighter →", 15, "muted", "end")
    return p


def dither(data, theme, narrow):
    d = data["dither"]
    if narrow:
        strip, box, w, h = (20, 20, 360), (20, 368, 360, 150), 400, 560
    else:
        strip, box, w, h = (28, 28, 560), (650, 62, 322, 282), 1000, 410
    p = Plate(w, h, theme, "A gradient of three 8-bit levels, plain and dithered")
    columns, rows = 96, 16
    x0, y0, sw = strip
    size = sw / columns
    shades = [mix("#22242C", "#F5E9D8", t) for t in (0.08, 0.34, 0.6, 0.86)]
    for key, label in (("plain", "rounded"), ("dithered", "dithered, then rounded")):
        grid = np.reshape(d[key], (40, 192))[:rows, :columns].astype(int)
        for level in range(4):
            path = []
            for y, row in enumerate(grid):
                x = 0
                while x < columns:
                    run = x
                    while run < columns and row[run] == row[x]:
                        run += 1
                    if row[x] == level:
                        path.append(f"M{x} {y}h{run - x}v1h{x - run}z")
                    x = run
            p.body.append(f'<path transform="translate({num(x0)} {num(y0)}) scale({size:.4f})" '
                          f'd="{"".join(path)}" fill="{shades[level]}" shape-rendering="crispEdges"/>')
        y0 += rows * size
        if narrow:
            p.text(x0, y0 + 21, label, 16)
            y0 += 36
        else:
            p.text(x0, y0 + 22, label, 16)
            y0 += 40
    if narrow:
        plot = frame((0, 95), (0, 2), (x0, y0 + 14, sw, 74))
        mean = np.asarray(d["mean"][:columns])
        plain = np.reshape(d["plain"], (40, 192))[0, :columns]
    else:
        plot = frame((0, 95), (0, 2), (x0, y0 + 8, sw, 68))
        mean = np.asarray(d["mean"][:columns])
        plain = np.reshape(d["plain"], (40, 192))[0, :columns]
    steps = [q for i, v in enumerate(plain) for q in (plot(i - 0.5, v), plot(i + 0.5, v))]
    p.line(steps, "clay", 2, dash="6 4")
    p.line(curve(plot, range(columns), mean), "ember", 2.4)
    p.text(*np.add(plot(95, 1), (0, 22)), "mean of each column", 15, "ink", "end", halo=True)
    counts = np.asarray(d["histogram"])
    bars = frame((-1, 1), (0, 1.02), box)
    bw = box[2] / len(counts)
    for i, v in enumerate(counts):
        left, top = bars(-1 + i / 20, v)
        p.rect(left + 0.75, top, bw - 1.5, bars(0, 0)[1] - top, "slate")
    p.line([bars(-1, 0), bars(1, 0)], "ink", 1)
    for v in (-1, 0, 1):
        p.text(*np.add(bars(v, 0), (0, 22)), str(v).replace("-", MINUS), 14, "muted",
               {-1: "start", 0: "middle", 1: "end"}[v])
    p.text(*np.add(bars(1, 0), (0, 42)) if not narrow else np.add(bars(-1, 1), (0, 4)),
           "added noise, in levels", 15, "muted", "start" if narrow else "end")
    return p


def skin(data, theme, narrow):
    d = data["skin"]
    if narrow:
        x0, y0, sw, tall, box, w, h = 20, 40, 360, 34, (20, 366, 360, 190), 400, 600
    else:
        x0, y0, sw, tall, box, w, h = 28, 44, 520, 46, (640, 44, 332, 316), 1000, 412
    p = Plate(w, h, theme, "Light that crosses the edge of a shadow inside skin")
    zero = x0 + sw / 2
    p.text(zero - 10, y0 - 16, "shadow", 15, "muted", "end")
    p.text(zero + 10, y0 - 16, "light", 15, "muted")
    start = y0

    def show(v):
        v = v * 1.7
        return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)

    for name in ("light", "medium", "dark"):
        for suffix in ("_flat", ""):
            colors = show(pairs(d[name + suffix], 3)[:73])
            cw = sw / len(colors)
            for i, color in enumerate(colors):
                p.rect(x0 + i * cw, y0, cw + 1, tall, rgb(color))
            p.text(x0 + 10, y0 + tall / 2 + 5, "finger" if suffix == "" else "flat", 14, "#EDE8DF")
            y0 += tall + 3
        y0 += 12
    p.line([(zero, start - 30), (zero, y0 - 12)], "muted", 1, dash="3 4")
    x = np.linspace(-0.6, 1, 97)
    use = (x > -0.31) & (x < 0.16)
    plot = frame((-0.31, 0.16), (0, 0.08), box)
    p.line([plot(-0.31, 0), plot(0.16, 0)], "hair", 1)
    p.line([plot(0, 0), plot(0, 0.08)], "hair", 1)
    p.text(*np.add(plot(0, 0), (0, 22)), "0", 14, "muted", "middle")
    p.text(*np.add(plot(0.16, 0), (0, 24)), "cos θ", 16, "ink", "end", "serif", italic=True)
    p.text(box[0], box[1] - 16, "light leaving the finger", 15, "muted")
    curves = pairs(d["light"], 3)
    for channel, (name, dash) in enumerate((("red", None), ("green", "8 5"), ("blue", "2 5"))):
        p.line(curve(plot, x[use], np.minimum(curves[use, channel], 0.08)), "ember", 2.4, dash=dash)
    return p, plot, curves, x


def skin_plate(data, theme, narrow):
    p, plot, curves, x = skin(data, theme, narrow)
    for channel, (name, at) in enumerate((("red", -0.05), ("green", 0.05), ("blue", 0.1))):
        i = int(np.argmin(abs(x - at)))
        px, py = plot(x[i], curves[i, channel])
        if name == "red":
            p.text(px - 10, py - 8, name, 16, "ink", "end", halo=True)
        else:
            p.text(px + 12, py + 14, name, 16, "ink", halo=True)
    return p


def pose(p, at, scale, angle, volume):
    """The bamboo tube of Tube::BAMBOO, drawn to scale, with its water."""
    turn = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])

    def to(q):
        a = turn @ np.asarray(q, float)
        return at[0] + a[0] * scale, at[1] - a[1] * scale

    mouth, tail, node, inner, outer = 0.34, 0.36, -0.02, 0.028, 0.035
    # Mouth cut obliquely, longer at the lower lip.
    p.path(polyline([to(q) for q in ((-tail, -outer), (mouth, -outer), (mouth - 0.05, outer),
                                     (-tail, outer))], closed=True), "ink", 1.6, fill="paper")
    chamber = [np.array(q) for q in ((node, -inner), (mouth, -inner), (mouth - 0.044, inner),
                                     (node, inner))]
    p.path(polyline([to(q) for q in chamber], closed=True), fill="hair", opacity=0.6)
    if volume > 1e-6:
        share = volume / (pi * inner ** 2 * (mouth - node))

        def below(level):
            out = []
            for a, b in zip(chamber, chamber[1:] + chamber[:1]):
                ya, yb = (turn @ a)[1] - level, (turn @ b)[1] - level
                if ya <= 0:
                    out.append(a)
                if (ya <= 0) != (yb <= 0):
                    out.append(a + (b - a) * ya / (ya - yb))
            return out

        def area(shape):
            q = np.array(shape)
            r = np.roll(q, -1, 0)
            return abs((q[:, 0] * r[:, 1] - q[:, 1] * r[:, 0]).sum()) / 2 if len(q) > 2 else 0

        low, high = -0.4, 0.4
        for _ in range(40):
            level = (low + high) / 2
            low, high = (level, high) if area(below(level)) < share * area(chamber) else (low, level)
        shape = below(high)
        if len(shape) > 2:
            p.path(polyline([to(q) for q in shape], closed=True), fill="slate")
    p.line([to((node, -inner)), to((node, inner))], "ink", 1.6)
    p.circle(*to((0, 0)), 4.5, "ink")
    return to


def shishi(data, theme, narrow):
    d = data["shishi"]
    motion, strikes = pairs(d["motion"], 3), pairs(d["strikes"], 3)
    end = 15.5 if narrow else 28
    motion = motion[motion[:, 0] <= end]
    if narrow:
        w, side, scale = 400, 20, 270
        spots = [(200, 126), (200, 288), (200, 450)]
        base = 566
    else:
        w, side, scale = 1000, 28, 370
        spots = [(180, 132), (500, 132), (820, 132)]
        base = 300
    p = Plate(w, base + 296, theme, "A bamboo tube fills, tips and knocks")
    full = motion[(motion[:, 0] < 6.6)]
    fill = full[np.argmax(full[:, 2])]
    states = [(motion[165], "fills"), (fill, "tips"), (None, "knocks")]
    for i, ((state, label), at) in enumerate(zip(states, spots)):
        angle, volume = (state[1], state[2]) if state is not None else (0.42, 0.0)
        if label == "tips":
            angle, volume = -0.5, 0.0
        p.line([at, (at[0], at[1] + (50 if narrow else 84))], "muted", 3)
        to = pose(p, at, scale, angle, volume)
        ends = to((-0.36, -0.035)) if label != "tips" else to((0.34, -0.035))
        stone = np.array(pose_end(at, scale, 0.42, (-0.36, -0.035)))
        p.path(f"M{num(stone[0] - 34)} {num(stone[1] + 26)}q4 -24 30 -25q30 0 36 25z", fill="clay")
        if label == "fills":
            lip = to((0.3, 0))
            p.line([(lip[0], lip[1] - 58), lip], "slate", 2.6)
            p.line([(lip[0] + 46, lip[1] - 66), (lip[0] - 1, lip[1] - 60)], "ink", 5)
        elif label == "tips":
            q = np.array(to((0.33, -0.02)))
            p.path(f"M{num(q[0])} {num(q[1])}q14 16 16 44", "slate", 3)
        else:
            for r in (12, 21, 30):
                p.path(f"M{num(ends[0] - r)} {num(ends[1] - r * 0.55)}"
                       f"a{r * 1.15:.1f} {r * 1.15:.1f} 0 0 0 0 {num(r * 1.1)}", "ember", 2)
        p.text(at[0], at[1] + (72 if narrow else 112), label, 16, "ink", "middle")
    plot = frame((0, end), (-0.55, 0.5), (side, base + 26, w - 2 * side, 110))
    p.text(side, base + 8, "tilt", 15, "muted")
    p.line([plot(0, 0), plot(end, 0)], "hair", 1)
    p.line([plot(a, b) for a, b in motion[:, :2]], "slate", 2.4)
    p.text(side, base + 164, "sound", 15, "muted")
    level = base + 214
    p.line([(side, level), (w - side, level)], "hair", 1)
    sound = np.asarray(d["sound"])
    unit = (w - 2 * side) / end
    bars = ["", ""]
    for i, v in enumerate(sound):
        t = i * 0.02
        height = 36 * (v / sound.max()) ** 0.5
        if height > 0.8 and t < end:
            before = strikes[strikes[:, 0] <= t + 0.02]
            kind = int(before[-1][1]) if len(before) else 0
            bars[kind] += f"M{num(side + t * unit)} {num(level - height)}v{num(2 * height)}"
    p.path(bars[0], "slate", 1.2)
    p.path(bars[1], "ember", 1.2)
    big = [s for s in strikes if s[1] == 1 and s[2] > 1 and s[0] < end]
    for s in big[:1]:
        at = side + s[0] * unit
        p.text(at + 14, level - 18, "tail on stone", 15, "ink", halo=True)
        front = side + strikes[0][0] * unit
        p.text(front - 8, level - 18, "front stop", 15, "ink", "end", halo=True)
    for t in range(0, int(end) + 1, 5 if narrow else 7):
        anchor = "start" if t == 0 else ("end" if side + t * unit > w - side - 20 else "middle")
        p.text(side + t * unit, base + 278, f"{t} s", 14, "muted", anchor)
    return p


def pose_end(at, scale, angle, q):
    return (at[0] + (cos(angle) * q[0] - sin(angle) * q[1]) * scale,
            at[1] - (sin(angle) * q[0] + cos(angle) * q[1]) * scale)


def cloth(data, theme, narrow):
    boxes, w, h = panels(3, narrow, 0.79 if narrow else 0.92, label=4)
    p = Plate(w, h, theme, "A square of linen falls onto a ball")
    yaw, tilt = 0.5, 0.42
    right = np.array([cos(yaw), 0, -sin(yaw)])
    ahead = np.array([-sin(yaw) * cos(tilt), -sin(tilt), -cos(yaw) * cos(tilt)])
    up = np.cross(right, ahead)
    light = np.array([-0.45, 0.8, 0.4]) / np.linalg.norm([-0.45, 0.8, 0.4])
    for name, (x, y, bw, bh) in zip(("t0", "t1", "t2"), boxes):
        scale = bw / (1.68 if narrow else 1.32)

        def to(q):
            q = np.asarray(q) - (0, 0.6, 0)
            return x + bw / 2 + (q @ right) * scale, y + bh * 0.54 - (q @ up) * scale

        grid = pairs(data["cloth"][name], 3).reshape(41, 41, 3)[::2, ::2]
        quads = []
        for i in range(20):
            for j in range(20):
                q = np.array([grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]])
                n = np.cross(q[2] - q[0], q[3] - q[1])
                n /= np.linalg.norm(n)
                n = -n if n @ ahead > 0 else n
                quads.append((q.mean(0) @ ahead, q, max(n @ light, 0)))
        center = np.array([0, 0.6, 0])
        ball = (center @ ahead, None, 0)
        # The floor shows how far the ball stands above it.
        foot = to((0, 0, 0))
        p.path(f"M{num(foot[0] - 0.3 * scale)} {num(foot[1])}a{num(0.3 * scale)} "
               f"{num(0.3 * scale * sin(tilt))} 0 1 0 {num(0.6 * scale)} 0"
               f"a{num(0.3 * scale)} {num(0.3 * scale * sin(tilt))} 0 1 0 {num(-0.6 * scale)} 0",
               fill="hair", opacity=0.7)
        for _, q, shade in sorted(quads + [ball], key=lambda item: -item[0]):
            if q is None:
                p.circle(*to(center), 0.3 * scale, "ember")
                continue
            low, high = ("#5F6470", "#FBF8F1") if theme == "light" else ("#343845", "#E6E0D5")
            tone = mix(low, high, 0.12 + 0.88 * shade)
            p.path(polyline([to(v) for v in q], closed=True), "slate", 0.5, fill=tone)
    return p


STATIONS = [
    ("Scene", ["camera, light,", "time"], "render.rs"),
    ("Fields", ["water, wind,", "particles, cloth"], "field.rs, cloth.rs"),
    ("One hit", ["position, normal,", "depth"], "sdf.rs"),
    None,
    ("QA", ["same hits?", "Clay gray?"], "qa.rs"),
    ("Film", ["PNG, WAV,", "then ffmpeg"], "output.rs"),
]


def refraction(data, theme, narrow):
    d = data["refraction"]
    width, depth = d["size"]
    w, left = (360, 20) if narrow else (720, 140)
    scale = w / width
    air, top = 0.11, 22
    bed = top + (air + depth) * scale
    low = bed + (112 if narrow else 160)
    p = Plate(400 if narrow else 1000, low + 34, theme,
              "Sunlight bends at a wavy water surface and gathers into bright lines on the floor")

    def to(a, b):
        return left + a * scale, top + (air - b) * scale

    surface = np.array(d["surface"])
    x = np.linspace(0, width, len(surface))
    water = curve(to, x, surface)
    p.path(polyline(water + [to(width, -depth), to(0, -depth)], closed=True), fill="band", opacity=0.35)
    # The plate shows the water between the ends of the map only.
    p.body.append(f'<clipPath id="w"><rect x="{num(left)}" y="0" width="{num(w)}" height="{num(bed)}"/></clipPath>'
                  '<g clip-path="url(#w)">')
    for x0, y0, x1, y1, x2, y2 in pairs(d["rays"], 6):
        p.line([to(x0, y0), to(x1, y1), to(x2, y2)], "ember", 1 if narrow else 1.3)
    p.body.append("</g>")
    p.line(water, "slate", 2.8)
    p.line([to(0, -depth), to(width, -depth)], "solid", 3)
    light = np.array(d["light"])
    centres = (np.arange(len(light)) + 0.5) / len(light)
    strip = 14 if narrow else 22
    for i, v in enumerate(light):
        shade = mix("#23253A", "#FFF1DA", min(v / 3.0, 1.0))
        p.rect(left + i * w / len(light), bed + 4, w / len(light) + 0.6, strip, shade)
    ceiling = 5.0
    plot = frame((0, 1), (0, ceiling), (left, bed + strip + 18, w, low - bed - strip - 18))
    p.line([plot(0, 0), plot(1, 0)], "hair", 1)
    p.line([plot(0, 1), plot(1, 1)], "clay", 1.8, dash="6 5")
    p.line(curve(plot, centres, light), "ember", 2.4)
    p.text(left + w, plot(0, 1)[1] - 6, "1 = flat water", 14, "muted", "end", halo=True)
    p.text(left, low + 22, "light on the floor", 15, "muted")
    p.text(left + w, low + 22, f"{width:g} m wide, {depth:g} m deep", 15, "muted", "end")
    p.text(*np.add(to(0.01, 0.052), (0, 0)), "sun", 15, "ink", halo=True)
    p.text(*np.add(to(width, 0.0), (-6, 22)), "water", 15, "ink", "end", halo=True)
    return p


def sea(data, theme, narrow):
    d = data["sea"]
    length = np.array(d["length"])
    deep, shallow = np.array(d["deep"]), np.array(d["shallow"])
    w, h = (400, 388) if narrow else (1000, 430)
    box = (48, 40, 332, 290) if narrow else (78, 44, 890, 318)
    p = Plate(w, h, theme, "Speed of a water wave against its length, in deep water and 1 m deep")
    xs = (np.log10(length[0]), np.log10(length[-1]))
    plot = frame(xs, (np.log10(0.15), np.log10(30)), box)

    def to(a, b):
        return plot(np.log10(a), np.log10(b))

    for v, label in ((0.01, "1 cm"), (0.1, "10 cm"), (1, "1 m"), (10, "10 m"), (100, "100 m")):
        p.line([to(v, 0.15), to(v, 30)], "hair", 1)
        p.text(*np.add(to(v, 0.15), (0, 22)), label, 14, "muted", "middle")
    for v in (0.3, 1, 3, 10):
        p.line([to(length[0], v), to(length[-1], v)], "hair", 1)
        p.text(*np.add(to(length[0], v), (-8, 5)), f"{v:g}", 14, "muted", "end")
    p.text(box[0] - (30 if narrow else 50), box[1] - 16, "speed in m/s", 15, "muted")
    p.text(box[0] + box[2], box[1] + box[3] + 44, "wavelength", 15, "muted", "end")
    p.line(curve(to, length, deep), "ember", 2.8)
    p.line(curve(to, length, shallow), "slate", 2.8)
    p.text(*np.add(to(30, np.interp(30, length, deep)), (-8, -8)), "deep water", 16, "ink", "end", halo=True)
    p.text(*np.add(to(200, shallow[-1]), (0, 24)), "1 m deep", 16, "ink", "end", halo=True)
    i = int(deep.argmin())
    at = to(length[i], deep[i])
    p.circle(*at, 4.5, "ink")
    p.text(at[0], at[1] + 22, f"slowest: {deep[i]:.2f} m/s at {length[i] * 100:.1f} cm", 14, "ink",
           "middle" if not narrow else "start", halo=True)
    return p


def smoke(data, theme, narrow):
    d = data["smoke"]
    density = np.reshape(d["density"], (129, 129))
    lit = np.reshape(d["lit"], (129, 129))
    side = 360 if narrow else 392
    box = (20 if narrow else 28, 20 if narrow else 28, side, side)
    p = Plate(400 if narrow else 1000, side * 2 + 92 if narrow else side + 56, theme,
              "A cloud of smoke lit from the upper left, and what one ray gathers on its way through")
    to = cells(density.shape, box)
    p.rect(*box, "#2F3A4E")
    for level, color in ((0.0, "#545B70"), (0.08, "#6F7284"), (0.18, "#90899A"),
                         (0.32, "#B4A7A6"), (0.5, "#D8C6B6"), (0.72, "#F7E8D2")):
        # Cells that hold smoke and get at least this share of the sun.
        p.path(region(np.minimum(density - 0.15, lit - level), 0, to), fill=color)
    sun = np.array(d["sun"])
    sun = sun / np.hypot(*sun)
    start = np.array([box[0] + side * 0.04, box[1] + side * 0.04])
    step = np.array([sun[0], -sun[1]]) * side * 0.13
    arrow(p, start, start - step, "#FFF1DA", 2.4, 11)
    p.text(start[0] + 14, start[1] + 8, "sun", 16, "#FFF1DA")
    y = box[1] + side * (1 - d["ray"][0]) / 2
    arrow(p, (box[0], y), (box[0] + side, y), "#FF9A52", 2.6, 11)
    p.text(box[0] + 8, y - 8, "ray", 16, "#FFF1DA")
    if narrow:
        graph = (48, side + 70, 332, side - 40)
    else:
        graph = (506, 50, 446, side - 62)
    plot = frame((0, 2), (0, 1), graph)
    for v in (0, 0.5, 1):
        p.line([plot(0, v), plot(2, v)], "hair", 1)
        p.text(*np.add(plot(0, v), (-8, 5)), f"{v:g}", 14, "muted", "end")
    for v in (0, 1, 2):
        p.text(*np.add(plot(v, 0), (0, 22)), f"{v} m", 14, "muted", "middle")
    t = np.linspace(0, 2, len(d["light"]))
    p.line(curve(plot, t, d["light"]), "ember", 2.8)
    p.line(curve(plot, t, d["through"]), "slate", 2.8)
    p.text(*np.add(plot(2, 1), (-4, 22)), "light gathered (share of all)", 15, "ink", "end", halo=True)
    p.text(*np.add(plot(2, 0), (-4, -34)), "light from behind that gets through", 15, "ink", "end", halo=True)
    return p


def pipeline(data, theme, narrow):
    title = "From a scene to a film: one intersection, two pictures, one check"
    if narrow:
        p = Plate(400, 760, theme, title)
        x, rail = 44, [40, 150, 260, 0, 566, 676]
        split, join, a, b = 260, 566, 44, 224
        p.path(f"M{x} 40V{split}", "ink", 3)
        p.path(f"M{x} {split}V{join}", "ember", 5)
        p.path(f"M{x} {split + 60}C{x} {split + 100} {b} {split + 60} {b} {split + 116}V{join - 90}"
               f"C{b} {join - 30} {x} {join - 60} {x} {join}", "clay", 5)
        p.path(f"M{x} {join}V676", "ink", 3)
        for (at, name, lines, dx) in ((a, "Beauty", ["material, light,", "tone curve"], 18),
                                      (b, "Clay", ["one gray light,", "no color"], 18)):
            y = 400
            p.circle(at, y, 9, "paper", "ember" if name == "Beauty" else "clay", 5)
            p.text(at + dx + 4, y - 2, name, 21, weight=600)
            for i, line in enumerate(lines):
                p.text(at + dx + 4, y + 21 + i * 19, line, 15, "muted")
        for station, y in zip(STATIONS, rail):
            if station:
                name, lines, file = station
                p.circle(x, y, 8, "paper", "ink", 3)
                p.text(x + 24, y + 7, name, 21, weight=600)
                p.text(x + 24, y + 29, " ".join(lines), 15, "muted")
                p.text(x + 24, y + 48, file, 13, "muted", font="mono")
        return p
    p = Plate(1000, 330, theme, title)
    y, xs = 150, [64, 226, 392, 0, 762, 900]
    p.path(f"M64 {y}H446M714 {y}H900", "ink", 3)
    p.path(f"M446 {y}C500 {y} 470 72 530 72H630C690 72 660 {y} 714 {y}", "ember", 6)
    p.path(f"M446 {y}C500 {y} 470 228 530 228H630C690 228 660 {y} 714 {y}", "clay", 6)
    for name, at, lines, color in (("Beauty", 72, "material, light, tone curve", "ember"),
                                   ("Clay", 228, "one gray light, no color", "clay")):
        p.circle(580, at, 10, "paper", color, 6)
        below = name == "Clay"
        p.text(580, at + (38 if below else -46), name, 22, "ink", "middle", weight=600)
        p.text(580, at + (61 if below else -23), lines, 15, "muted", "middle")
    for station, x in zip(STATIONS, xs):
        if station:
            name, lines, file = station
            p.circle(x, y, 8.5, "paper", "ink", 3)
            anchor = "middle"
            p.text(x, y - 26, name, 22, "ink", anchor, weight=600)
            for i, line in enumerate(lines):
                p.text(x, y + 38 + i * 20, line, 15, "muted", anchor)
            for i, part in enumerate(file.split(", ")):
                p.text(x, y + 90 + i * 18, part, 13, "muted", anchor, "mono")
    return p


GROUPS = [
    ("Base", ["math", "color", "camera", "output", "backend"]),
    ("Shape", ["sdf", "bvh", "heightmap", "material", "subsurface", "refraction", "caustics", "medium",
               "yarn"]),
    ("Motion", ["field", "sea", "fluid", "rigid", "cloth", "strand", "leaf", "film", "foam", "gpu"]),
    ("Sound", ["audio", "shishi_odoshi"]),
    ("Picture", ["render", "motion", "qa", "scenes"]),
]


def dependencies(src):
    """Modules that each module uses, read from the source without comments and tests."""
    names = [m for _, group in GROUPS for m in group]
    uses = {}
    for name in names:
        file = src / f"{name}.rs"
        files = [file] if file.exists() else sorted((src / name).glob("*.rs"))
        found = set()
        for file in files:
            text = file.read_text().split("#[cfg(test)]\nmod ")[0]
            text = re.sub(r"//.*", "", text)
            found |= set(re.findall(r"\bcrate::(\w+)", text))
            for inner in re.findall(r"\bcrate::\{(.*?)\};", text, re.S):
                found |= set(re.findall(r"(?:^|,)\s*(\w+)", re.sub(r"\{[^{}]*\}", "", inner)))
        uses[name] = [m for m in names if m in found and m != name]
    return uses


def modules(data, theme, narrow):
    uses = data["uses"]
    names = [m for _, group in GROUPS for m in group]
    cell, row = (9.1, 22) if narrow else (24.5, 28)
    left, top = (104, 118) if narrow else (220, 142)
    gap = 5 if narrow else 9
    place, at = {}, 0.0
    for _, group in GROUPS:
        for name in group:
            place[name] = at
            at += cell
        at += gap
    size = at - gap
    tall = {name: i * row + 8 * [name in g for _, g in GROUPS].index(True)
            for i, name in enumerate(names)}
    height = tall[names[-1]] + row
    p = Plate(400 if narrow else 1000, top + height + 28, theme,
              "Which module uses which: a dot marks a use")
    font = 12 if narrow else 15
    for title, group in GROUPS:
        y0, y1 = tall[group[0]], tall[group[-1]] + row
        x0 = place[group[0]]
        p.rect(left + x0, top + y0, len(group) * cell, y1 - y0, "band", 0.75)
        if not narrow:
            p.text(28, top + y0 + row * 0.7, title, 17, weight=600)
    for name in names:
        y = top + tall[name] + row / 2
        x = left + place[name] + cell / 2
        p.line([(left, y), (left + size, y)], "hair", 0.8)
        p.line([(x, top), (x, top + height)], "hair", 0.8)
        p.text(left - 10, y + 5, name, font, "ink", "end", "mono")
        p.body.append(f'<g transform="translate({num(x + 4.5)} {num(top - 9)}) rotate(-90)">')
        p.text(0, 0, name, 10 if narrow else 14, "muted", font="mono")
        p.body.append("</g>")
        p.circle(x, y, 1.8 if narrow else 2.6, "muted")
    for name in names:
        for other in uses[name]:
            p.circle(left + place[other] + cell / 2, top + tall[name] + row / 2,
                     4.1 if narrow else 7.5, "ember")
    return p


PLATES = {
    "march": march, "union": union, "shadow": shadow, "clouds": clouds, "waves": waves,
    "phase": phase, "tone": tone, "dither": dither, "skin": skin_plate, "shishi": shishi,
    "cloth": cloth, "pipeline": pipeline, "modules": modules, "refraction": refraction,
    "sea": sea, "smoke": smoke,
}
