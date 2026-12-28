"""Photos of the README: the cover, the stages of one picture and the moving comparison."""

import struct
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

FACE = cv2.FontFace("sans")
PAPER = (236, 242, 245)
INK = (44, 36, 34)
QUALITY = 86


def read(file):
    image = cv2.imread(str(file), cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"cannot read {file}")
    return image


def fit(image, width, height):
    """Cuts the image to the shape and scales it."""
    h, w = image.shape[:2]
    scale = max(width / w, height / h)
    image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    y, x = (image.shape[0] - height) // 2, (image.shape[1] - width) // 2
    return image[y:y + height, x:x + width]


def write(image, file, quality=QUALITY):
    """A new JPEG. It carries no metadata of the source."""
    cv2.imwrite(str(file), image, [cv2.IMWRITE_JPEG_QUALITY, quality,
                                   cv2.IMWRITE_JPEG_PROGRESSIVE, 1, cv2.IMWRITE_JPEG_OPTIMIZE, 1])


def label(image, text, at, size, weight=400, color=(246, 250, 253), right=False):
    if right:
        box = cv2.getTextSize(image.shape[1::-1], text, (0, 0), FACE, size, weight)
        at = (at[0] - box[2], at[1])
    cv2.putText(image, text, at, color, FACE, size, weight)


def cover(source, out):
    """The title on the evening sky, wide for screens and tall for phones."""
    photo = read(source)
    wide = photo.copy()
    label(wide, "symplect3d", (84, 176), 112, 600)
    label(wide, "Mathematics as Truth.", (88, 950), 40)
    label(wide, "Motion as Art.", (88, 1004), 40)
    write(wide, out / "cover.jpg", 88)
    tall = photo[:, 380:1244].copy()
    label(tall, "symplect3d", (56, 168), 118, 600)
    label(tall, "Mathematics as Truth.", (60, 950), 50)
    label(tall, "Motion as Art.", (60, 1016), 50)
    write(tall, out / "cover-narrow.jpg", 88)


STAGES = ["distance", "steps", "depth", "normal", "clay", "light", "beauty"]


def stages(source, out):
    """Every stage, and one picture that passes through all of them from left to right."""
    images = [read(source / f"{i}_{name}.png") for i, name in enumerate(STAGES, 1)]
    for name, image in zip(STAGES, images):
        write(fit(image, 1280, 720), out / f"stage-{name}.jpg")
    for file, width, height, size, words in (("stages.jpg", 1600, 800, 25, True),
                                             ("stages-narrow.jpg", 800, 900, 36, False)):
        foot = 64
        sheet = np.full((height + foot, width, 3), PAPER, np.uint8)
        if words:
            # Closer to the ring, so that its arch crosses most of the stages.
            fitted = [fit(image[95:695, 265:1465], width, height) for image in images]
        else:
            fitted = [fit(image, width, height) for image in images]
        cuts = [round(width * i / 7) for i in range(8)]
        for i, image in enumerate(fitted):
            a, b = cuts[i], cuts[i + 1]
            sheet[:height, a:b] = image[:, a:b]
            if i:
                sheet[:height, a - 1:a + 1] = PAPER
            text = f"{i + 1}  {STAGES[i]}" if words else str(i + 1)
            label(sheet, text, (a + 10, height + 42), size, color=INK)
        write(sheet, out / file)


def chunk(name, data):
    return name + struct.pack("<I", len(data)) + data + b"\0" * (len(data) & 1)


def still(image, quality):
    """The image chunks of a lossy WebP, without the RIFF header."""
    with tempfile.TemporaryDirectory() as folder:
        png, webp = Path(folder) / "a.png", Path(folder) / "a.webp"
        cv2.imwrite(str(png), image)
        subprocess.run(["cwebp", "-quiet", "-m", "6", "-sharp_yuv", "-metadata", "none",
                        "-q", str(quality), str(png), "-o", str(webp)], check=True)
        return webp.read_bytes()[12:]


def versus(beauty, clay, out):
    """Beauty and Clay of one frame with a border that wanders. Each step of the animation
    stores only the strip that changed."""
    width, height = 1200, 676
    layers = [fit(read(file), width, height) for file in (beauty, clay)]
    label(layers[0], "Beauty", (30, height - 30), 34, 600)
    label(layers[1], "Clay", (width - 30, height - 30), 34, 600, right=True)

    def frame(border):
        image = np.hstack([layers[0][:, :border], layers[1][:, border:]])
        image[:, border - 1:border + 1] = PAPER
        return image

    write(frame(width // 2), out / "versus.jpg")
    steps = 44
    ease = [0.5 - 0.5 * np.cos(np.pi * i / steps) for i in range(steps + 1)]
    path = [2 * round(width * (0.2 + 0.6 * t) / 2) for t in ease]
    path += path[-2:0:-1]
    ends = {path[0], path[steps]}
    frames, last = [], None
    for border in path + [path[0]]:
        if last is None:
            left, right = 0, width
        else:
            left, right = min(last, border) - 2, max(last, border) + 2
        last = border
        if len(frames) == len(path):
            break
        image = still(frame(border)[:, left:right], 84)
        time = 1400 if border in ends else 60
        u24 = [struct.pack("<I", v)[:3] for v in (left // 2, 0, right - left - 1, height - 1, time)]
        # Flag 2: overwrite the canvas instead of blending.
        frames.append(chunk(b"ANMF", b"".join(u24) + b"\x02" + image))
    size = struct.pack("<I", width - 1)[:3] + struct.pack("<I", height - 1)[:3]
    body = b"WEBP" + chunk(b"VP8X", b"\x02\0\0\0" + size)
    body += chunk(b"ANIM", struct.pack("<IH", 0xFF000000, 0)) + b"".join(frames)
    (out / "versus.webp").write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)


WORKS = {1: "snow-edge-clay", 2: "snow-edge", 3: "winter-shore-clay", 4: "winter-shore",
         5: "evening-clay", 6: "evening", 7: "breaker", 8: "breaker-clay"}


def works(source, out):
    for number, name in WORKS.items():
        write(fit(read(source / f"{number}.jpg"), 1600, 900), out / f"work-{name}.jpg", 82)
