#!/usr/bin/env python3
"""Generate test fixtures for the from-scratch codecs.

For every encoded fixture we also write a PPM (P6) ground-truth file with the
pixels a correct decoder should produce (alpha composited over white, 16-bit
reduced to 8-bit by taking the high byte). JPEG ground truths are what
PIL/libjpeg decodes, and the Rust tests compare with a small tolerance since
IDCT implementations legitimately differ by a couple of code values.

Run from the repo root:  python3 tests/fixtures/generate.py
"""
import math
import os
import struct
import zlib

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def out(name):
    return os.path.join(HERE, name)


def base_image(w=97, h=63):
    """Synthetic image with gradients, sharp edges and circles: exercises
    PNG filters, JPEG chroma subsampling and odd-size MCU edges."""
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            r = int(255 * x / max(w - 1, 1))
            g = int(255 * y / max(h - 1, 1))
            b = int(127 + 128 * math.sin(x * 0.3) * math.cos(y * 0.2))
            px[x, y] = (r, g, max(0, min(255, b)))
    # sharp-edged shapes
    for y in range(10, 30):
        for x in range(10, 40):
            px[x, y] = (255, 0, 0) if (x + y) % 2 else (0, 0, 255)
    for y in range(h):
        for x in range(w):
            if (x - 70) ** 2 + (y - 40) ** 2 < 15 ** 2:
                px[x, y] = (0, 200, 80)
    return img


def write_ppm(img, name):
    rgb = img.convert("RGB")
    w, h = rgb.size
    with open(out(name), "wb") as f:
        f.write(b"P6\n%d %d\n255\n" % (w, h))
        f.write(rgb.tobytes())


def composite_white(img):
    if img.mode in ("RGBA", "LA", "PA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img.convert("RGBA"))
        return bg.convert("RGB")
    return img.convert("RGB")


def png_chunk(typ, data):
    return (
        struct.pack(">I", len(data))
        + typ
        + data
        + struct.pack(">I", zlib.crc32(typ + data) & 0xFFFFFFFF)
    )


def write_interlaced_png(img, name):
    """Pure-python Adam7 interlaced RGB8 PNG writer (PIL cannot write these)."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    px = rgb.load()
    passes = [  # (x_start, y_start, x_step, y_step)
        (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4),
        (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2),
    ]
    raw = bytearray()
    for (x0, y0, dx, dy) in passes:
        pw = (w - x0 + dx - 1) // dx if w > x0 else 0
        ph = (h - y0 + dy - 1) // dy if h > y0 else 0
        if pw == 0 or ph == 0:
            continue
        for j in range(ph):
            raw.append(0)  # filter: None
            y = y0 + j * dy
            for i in range(pw):
                raw.extend(px[x0 + i * dx, y])
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 1)  # interlace=1
    data = (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", zlib.compress(bytes(raw)))
        + png_chunk(b"IEND", b"")
    )
    with open(out(name), "wb") as f:
        f.write(data)


def main():
    base = base_image()

    # tiny exact-value image for unit-style checks
    tiny = Image.new("RGB", (3, 2))
    tiny.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 255),
                  (255, 255, 255), (0, 0, 0), (128, 64, 32)])
    tiny.save(out("tiny_rgb.png"))
    write_ppm(tiny, "tiny_rgb.ref.ppm")

    # --- PNG variants ---
    base.save(out("rgb8.png"))
    write_ppm(base, "rgb8.ref.ppm")

    rgba = base.convert("RGBA")
    apx = rgba.load()
    w, h = rgba.size
    for y in range(h):
        for x in range(w):
            r, g, b, _ = apx[x, y]
            apx[x, y] = (r, g, b, int(255 * x / (w - 1)))
    rgba.save(out("rgba8.png"))
    write_ppm(composite_white(rgba), "rgba8.ref.ppm")

    gray = base.convert("L")
    gray.save(out("gray8.png"))
    write_ppm(gray, "gray8.ref.ppm")

    graya = gray.convert("LA")
    gpx = graya.load()
    for y in range(h):
        for x in range(w):
            l, _ = gpx[x, y]
            gpx[x, y] = (l, int(255 * y / (h - 1)))
    graya.save(out("graya8.png"))
    write_ppm(composite_white(graya), "graya8.ref.ppm")

    pal = base.convert("P", palette=Image.ADAPTIVE, colors=64)
    pal.save(out("palette8.png"))
    write_ppm(pal, "palette8.ref.ppm")

    pal4 = base.convert("P", palette=Image.ADAPTIVE, colors=16)
    pal4.save(out("palette4.png"), bits=4)
    write_ppm(pal4, "palette4.ref.ppm")

    bw = base.convert("1")
    bw.save(out("gray1.png"))
    write_ppm(bw, "gray1.ref.ppm")

    rgb16 = base.convert("RGB")
    # PIL writes 16-bit only for mode I;16 (gray). Hand-craft a 16-bit RGB PNG
    # where each 16-bit sample is (v << 8 | v), so the 8-bit truth equals base.
    raw = bytearray()
    bpx = rgb16.load()
    for y in range(h):
        raw.append(0)
        for x in range(w):
            for v in bpx[x, y]:
                raw += bytes([v, v])
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    with open(out("rgb16.png"), "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", ihdr)
                + png_chunk(b"IDAT", zlib.compress(bytes(raw)))
                + png_chunk(b"IEND", b""))
    write_ppm(rgb16, "rgb16.ref.ppm")

    write_interlaced_png(base, "rgb8_interlaced.png")
    write_ppm(base, "rgb8_interlaced.ref.ppm")

    # multiple-IDAT png: re-chunk rgb8.png's IDAT into 64-byte chunks
    with open(out("rgb8.png"), "rb") as f:
        data = f.read()
    posn, outd = 8, bytearray(data[:8])
    while posn < len(data):
        (ln,) = struct.unpack(">I", data[posn:posn + 4])
        typ = data[posn + 4:posn + 8]
        chunk = data[posn + 8:posn + 8 + ln]
        if typ == b"IDAT":
            for i in range(0, ln, 64):
                outd += png_chunk(b"IDAT", chunk[i:i + 64])
        else:
            outd += data[posn:posn + 12 + ln]
        posn += 12 + ln
    with open(out("rgb8_multi_idat.png"), "wb") as f:
        f.write(outd)
    write_ppm(base, "rgb8_multi_idat.ref.ppm")

    # --- JPEG variants (ground truth = what PIL/libjpeg decodes) ---
    for name, sub in [("jpeg_444", 0), ("jpeg_422", 1), ("jpeg_420", 2)]:
        base.save(out(name + ".jpg"), quality=90, subsampling=sub)
        write_ppm(Image.open(out(name + ".jpg")), name + ".ref.ppm")

    gray.save(out("jpeg_gray.jpg"), quality=90)
    write_ppm(Image.open(out("jpeg_gray.jpg")), "jpeg_gray.ref.ppm")

    base.save(out("jpeg_q50.jpg"), quality=50, subsampling=2)
    write_ppm(Image.open(out("jpeg_q50.jpg")), "jpeg_q50.ref.ppm")

    try:
        base.save(out("jpeg_restart.jpg"), quality=90, subsampling=2,
                  restart_marker_rows=1)
        write_ppm(Image.open(out("jpeg_restart.jpg")), "jpeg_restart.ref.ppm")
    except (TypeError, ValueError) as e:
        print("note: restart marker fixture skipped:", e)

    base.save(out("jpeg_progressive.jpg"), quality=90, progressive=True)
    # no ref ppm: decoder must reject progressive with a clear error

    big = base.resize((128, 128))
    big.save(out("jpeg_128.jpg"), quality=85, subsampling=2)
    write_ppm(Image.open(out("jpeg_128.jpg")), "jpeg_128.ref.ppm")

    # --- BMP / PPM ---
    base.save(out("rgb24.bmp"))
    write_ppm(base, "rgb24.ref.ppm")
    write_ppm(base, "rgb.ppm")  # ppm decode fixture: ref is itself

    # --- e2e input: photo-like image for the full pixelate pipeline ---
    photo = Image.new("RGB", (200, 150))
    ppx = photo.load()
    for y in range(150):
        for x in range(200):
            sky_r = int(110 + 80 * y / 150)
            sky_g = int(160 + 60 * y / 150)
            ppx[x, y] = (min(sky_r, 255), min(sky_g, 255), 255)
    for y in range(90, 150):
        for x in range(200):
            ppx[x, y] = (40 + (x * 7 + y * 3) % 30, 120 + (x * 5) % 40, 50)
    for y in range(150):
        for x in range(200):
            if (x - 150) ** 2 + (y - 35) ** 2 < 18 ** 2:
                ppx[x, y] = (255, 220, 60)
            if 60 < x < 80 and 50 < y < 90:
                ppx[x, y] = (130, 60, 20)
            if (x - 70) ** 2 + ((y - 45) * 2) ** 2 < 24 ** 2:
                ppx[x, y] = (30, 110 + (x + y) % 30, 30)
    photo.save(out("photo.png"))
    write_ppm(photo, "photo.ref.ppm")

    print("fixtures written to", HERE)


if __name__ == "__main__":
    main()
