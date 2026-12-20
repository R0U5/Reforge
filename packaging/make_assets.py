#!/usr/bin/env python3
"""Generate oneclick-installer branded assets from a project icon and accent color.

Outputs:
  app.ico                 multi-size 16-256
  wizard.bmp              164x314 (Inno large wizard image)
  wizard_small.bmp        55x55 (Inno small wizard image)
  wizard_2x.bmp           328x628 (high-DPI variant)
  wizard_small_2x.bmp     110x110 (high-DPI variant)

Inno Setup uses the 1x BMPs; the 2x variants are provided for high-DPI /
future toolchain use. The script is deterministic: no timestamps or random
noise are written into the pixels.
"""

import argparse
import os
import sys

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("make_assets.py requires Pillow. Install it with: python -m pip install Pillow")


SIZES = [16, 24, 32, 48, 64, 128, 256]


def parse_color(value: str) -> tuple:
    value = value.strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        raise SystemExit(f"accent color must be #RRGGBB, got: {value}")
    try:
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        raise SystemExit(f"accent color is not valid hex: {value}")


def load_icon(path: str) -> Image.Image:
    if not os.path.isfile(path):
        raise SystemExit(f"icon not found: {path}")
    try:
        im = Image.open(path)
        im.load()
    except Exception as exc:
        raise SystemExit(f"cannot read icon {path}: {exc}")
    return im.convert("RGBA")


def rounded_icon(im: Image.Image, size: int) -> Image.Image:
    """Scale the icon to a square canvas, preserving transparency."""
    im = im.copy()
    if im.mode != "RGBA":
        im = im.convert("RGBA")
    # Fit inside 90% of the target, centered.
    inner = max(1, int(size * 0.82))
    im = im.resize((inner, inner), Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = ((size - inner) // 2, (size - inner) // 2)
    canvas.alpha_composite(im, offset)
    return canvas


def make_wizard(icon: Image.Image, accent: tuple, width: int, height: int,
                small: bool = False) -> Image.Image:
    img = Image.new("RGBA", (width, height), accent + (255,))
    draw = ImageDraw.Draw(img)

    # Subtle vertical gradient from a lighter tint at the top to the accent
    # at the bottom. Keep it simple and deterministic.
    top = tuple(min(255, c + 40) for c in accent)
    for y in range(height):
        t = y / max(1, height - 1)
        color = tuple(int(top[i] * (1 - t) + accent[i] * t) for i in range(3))
        draw.line([(0, y), (width, y)], fill=color + (255,))

    # A white rounded panel behind the icon gives it contrast on any accent.
    panel_pad = max(4, int(min(width, height) * 0.10))
    panel_size = min(width - panel_pad * 2, height - panel_pad * 2)
    if panel_size <= 0:
        panel_size = 1
    panel_x = (width - panel_size) // 2
    panel_y = (height - panel_size) // 2 - (0 if small else height // 8)
    panel_x = max(0, min(width - panel_size, panel_x))
    panel_y = max(0, min(height - panel_size, panel_y))
    draw.rounded_rectangle(
        [panel_x, panel_y, panel_x + panel_size, panel_y + panel_size],
        radius=max(2, panel_size // 8),
        fill=(255, 255, 255, 235),
    )

    icon_size = int(panel_size * 0.72)
    icon_img = rounded_icon(icon, icon_size)
    icon_x = (width - icon_size) // 2
    icon_y = panel_y + (panel_size - icon_size) // 2
    img.alpha_composite(icon_img, (icon_x, icon_y))

    # Small accent footer bar.
    bar_h = max(2, height // 24)
    draw.rectangle([0, height - bar_h, width, height], fill=tuple(max(0, c - 45) for c in accent) + (255,))
    return img


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate installer assets")
    ap.add_argument("--icon", required=True, help="source icon (png/ico/bmp/etc.)")
    ap.add_argument("--accent", required=True, help="accent color #RRGGBB")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--app-name", default="", help="unused placeholder for future branding")
    args = ap.parse_args()

    accent = parse_color(args.accent)
    icon = load_icon(args.icon)
    os.makedirs(args.out, exist_ok=True)

    ico_src = rounded_icon(icon, 256)
    ico_src.save(os.path.join(args.out, "app.ico"), format="ICO", sizes=[(s, s) for s in SIZES])

    make_wizard(icon, accent, 164, 314, small=False).save(
        os.path.join(args.out, "wizard.bmp"), format="BMP")
    make_wizard(icon, accent, 55, 55, small=True).save(
        os.path.join(args.out, "wizard_small.bmp"), format="BMP")
    make_wizard(icon, accent, 328, 628, small=False).save(
        os.path.join(args.out, "wizard_2x.bmp"), format="BMP")
    make_wizard(icon, accent, 110, 110, small=True).save(
        os.path.join(args.out, "wizard_small_2x.bmp"), format="BMP")

    print("generated assets in", args.out)
    for name in ("app.ico", "wizard.bmp", "wizard_small.bmp",
                 "wizard_2x.bmp", "wizard_small_2x.bmp"):
        print(" ", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
