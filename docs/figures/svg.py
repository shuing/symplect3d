"""Drawing helpers for the plates: themes, text, paths and contours."""

from html import escape

import numpy as np

THEMES = {
    "light": {
        "paper": "#F5F2EC", "ink": "#22242C", "muted": "#65646A", "hair": "#CFC8BB",
        "ember": "#C2571F", "slate": "#2C6BA6", "clay": "#A9A59D", "solid": "#2B2E45",
        "band": "#B9C6D4", "wash": "#F0C9A8",
    },
    "dark": {
        "paper": "#14161D", "ink": "#EDE8DF", "muted": "#A3A0A3", "hair": "#393C49",
        "ember": "#DB7A35", "slate": "#4A8CC9", "clay": "#77747A", "solid": "#C9C4BB",
        "band": "#2D3A57", "wash": "#5A3420",
    },
}
SANS = "'Helvetica Neue',Helvetica,Arial,sans-serif"
SERIF = "Georgia,'Times New Roman',serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace"


def mix(a, b, t):
    """Color between the hex colors a and b."""
    pairs = [(int(a[i:i + 2], 16), int(b[i:i + 2], 16)) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in pairs)


def rgb(values):
    return "#" + "".join(f"{round(min(max(v, 0), 1) * 255):02x}" for v in values)


def num(v):
    text = f"{v:.1f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


class Plate:
    """One SVG drawing on an opaque sheet, so it stays readable on any page color."""

    def __init__(self, width, height, theme, title):
        self.w, self.h, self.title = width, height, title
        self.c = THEMES[theme]
        self.body = []

    def color(self, name):
        return self.c.get(name, name)

    def path(self, d, stroke=None, width=1.5, fill="none", opacity=None, dash=None, rule=None):
        attrs = [f'd="{d}"', f'fill="{self.color(fill)}"']
        if stroke:
            attrs.append(f'stroke="{self.color(stroke)}" stroke-width="{width}"')
        if opacity is not None:
            attrs.append(f'opacity="{opacity}"')
        if dash:
            attrs.append(f'stroke-dasharray="{dash}"')
        if rule:
            attrs.append(f'fill-rule="{rule}"')
        self.body.append(f"<path {' '.join(attrs)}/>")

    def line(self, points, stroke="ink", width=1.5, **more):
        self.path(polyline(points), stroke, width, **more)

    def circle(self, x, y, r, fill="none", stroke=None, width=1.5, opacity=None):
        edge = f' stroke="{self.color(stroke)}" stroke-width="{width}"' if stroke else ""
        fade = f' opacity="{opacity}"' if opacity is not None else ""
        self.body.append(
            f'<circle cx="{num(x)}" cy="{num(y)}" r="{num(r)}" fill="{self.color(fill)}"{edge}{fade}/>')

    def rect(self, x, y, w, h, fill, opacity=None):
        fade = f' opacity="{opacity}"' if opacity is not None else ""
        self.body.append(f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" '
                         f'fill="{self.color(fill)}"{fade}/>')

    def text(self, x, y, content, size=15, fill="ink", anchor="start", font="sans", weight=400,
             italic=False, halo=False):
        family = {"sans": SANS, "serif": SERIF, "mono": MONO}[font]
        more = ' font-style="italic"' if italic else ""
        if halo:
            more += (f' stroke="{self.c["paper"]}" stroke-width="4" stroke-linejoin="round" '
                     'paint-order="stroke"')
        self.body.append(
            f'<text x="{num(x)}" y="{num(y)}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{self.color(fill)}" text-anchor="{anchor}"{more}>'
            f"{escape(content)}</text>")

    def save(self, file):
        w, h = num(self.w), num(self.h)
        clip = f'<clipPath id="s"><rect width="{w}" height="{h}"/></clipPath>'
        file.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
            f'viewBox="0 0 {w} {h}" role="img" stroke-linecap="round" stroke-linejoin="round">'
            f"<title>{escape(self.title)}</title>{clip}"
            f'<rect width="{w}" height="{h}" fill="{self.c["paper"]}"/>'
            f'<g clip-path="url(#s)">' + "\n".join(self.body) + "</g></svg>\n")


def polyline(points, closed=False):
    points = simplify(np.asarray(points, float), 0.12)
    d = "M" + "L".join(f"{num(x)} {num(y)}" for x, y in points)
    return d + ("Z" if closed else "")


def simplify(points, tolerance):
    """Drops points that lie on a straight line between their neighbors (Douglas-Peucker)."""
    if len(points) < 3:
        return points
    keep = np.zeros(len(points), bool)
    keep[[0, -1]] = True
    stack = [(0, len(points) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        along = points[b] - points[a]
        inner = points[a + 1:b] - points[a]
        length = np.hypot(*along)
        if length < 1e-9:
            off = np.hypot(inner[:, 0], inner[:, 1])
        else:
            off = np.abs(along[0] * inner[:, 1] - along[1] * inner[:, 0]) / length
        i = int(off.argmax())
        if off[i] > tolerance:
            keep[a + 1 + i] = True
            stack += [(a, a + 1 + i), (a + 1 + i, b)]
    return points[keep]


def region(grid, level, place):
    """Path around the cells of the grid whose value is at least the level."""
    inside = np.pad(np.asarray(grid, float) - level, 1, constant_values=-1e6)
    links = {}
    ny, nx = inside.shape

    def cross(a, b):
        (ya, xa), (yb, xb) = a, b
        va, vb = inside[a], inside[b]
        t = va / (va - vb)
        return xa + (xb - xa) * t - 1, ya + (yb - ya) * t - 1

    signs = inside >= 0
    mixed = signs[:-1, :-1].astype(int) + signs[1:, :-1] + signs[:-1, 1:] + signs[1:, 1:]
    for y, x in np.argwhere((mixed > 0) & (mixed < 4)):
        ring = [(y, x), (y, x + 1), (y + 1, x + 1), (y + 1, x)]
        enter, leave = [], []
        for i in range(4):
            a, b = ring[i], ring[(i + 1) % 4]
            if signs[a] != signs[b]:
                (leave if signs[a] else enter).append((min(a, b), max(a, b)))
        if len(enter) == 2 and sum(inside[p] for p in ring) < 0:
            enter.reverse()
        # Walk with the inside on the right.
        for a, b in zip(leave, enter if len(enter) == 1 else enter[::-1]):
            links.setdefault(a, []).append(b)
    loops = []
    while links:
        start = next(iter(links))
        edge, loop = start, []
        while edge in links:
            loop.append(cross(*edge))
            following = links[edge]
            nxt = following.pop()
            if not following:
                del links[edge]
            edge = nxt
        if len(loop) > 5:
            loops.append(polyline([place(x, y) for x, y in loop], closed=True))
    return "".join(loops)


def panels(count, narrow, aspect, columns=None, gap=24, margin=28, label=30):
    """Frames of equal panels and the size of their plate: a row, or a stack on phones."""
    width = 400 if narrow else 1000
    columns = 1 if narrow else (columns or count)
    side = 20 if narrow else margin
    w = (width - 2 * side - gap * (columns - 1)) / columns
    h = w * aspect
    frames = []
    for i in range(count):
        row, column = divmod(i, columns)
        frames.append((side + column * (w + gap), side + row * (h + label + gap), w, h))
    rows = -(-count // columns)
    return frames, width, 2 * side + rows * (h + label) + (rows - 1) * gap - 4
