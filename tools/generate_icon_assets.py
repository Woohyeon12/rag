from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"
PNG_PATH = ASSETS_DIR / "paper-radar-icon.png"
ICO_PATH = ASSETS_DIR / "paper-radar-icon.ico"


def draw_icon(size: int = 1024) -> Image.Image:
    image = Image.new("RGBA", (size, size), (246, 242, 233, 255))
    draw = ImageDraw.Draw(image)

    ink = (26, 26, 24, 255)
    cream = (252, 246, 236, 255)
    warm = (217, 105, 36, 255)
    amber = (255, 157, 56, 255)
    sand = (212, 176, 131, 255)

    pad = int(size * 0.055)
    draw.rounded_rectangle((pad, pad, size - pad, size - pad), radius=int(size * 0.14), fill=ink)

    doc_left = int(size * 0.19)
    doc_top = int(size * 0.15)
    doc_right = int(size * 0.62)
    doc_bottom = int(size * 0.83)
    fold = int(size * 0.12)

    draw.rounded_rectangle((doc_left, doc_top, doc_right, doc_bottom), radius=int(size * 0.065), fill=cream)
    draw.polygon(
        [
            (doc_right - fold, doc_top),
            (doc_right, doc_top + fold),
            (doc_right, doc_top),
        ],
        fill=(247, 220, 180, 255),
    )
    draw.polygon(
        [
            (doc_right - fold, doc_top),
            (doc_right, doc_top + fold),
            (doc_right - fold, doc_top + fold),
        ],
        fill=(228, 177, 115, 255),
    )

    line_x = int(size * 0.26)
    line_right = int(size * 0.45)
    for index, width in enumerate((0.11, 0.18, 0.14, 0.10, 0.07)):
        y = int(size * (0.27 + index * 0.095))
        draw.rounded_rectangle(
            (line_x, y, int(size * (0.26 + width)), y + int(size * 0.028)),
            radius=int(size * 0.014),
            fill=sand,
        )

    radar_center = (int(size * 0.58), int(size * 0.56))
    radar_radius = int(size * 0.26)
    for ratio, color in ((1.0, amber), (0.74, warm), (0.48, warm), (0.22, warm)):
        radius = int(radar_radius * ratio)
        stroke = max(8, int(size * 0.012))
        draw.ellipse(
            (
                radar_center[0] - radius,
                radar_center[1] - radius,
                radar_center[0] + radius,
                radar_center[1] + radius,
            ),
            outline=color,
            width=stroke,
        )

    sweep = [
        radar_center,
        (radar_center[0] + int(size * 0.29), radar_center[1] - int(size * 0.11)),
        (radar_center[0] + int(size * 0.14), radar_center[1] - int(size * 0.23)),
    ]
    draw.polygon(sweep, fill=(255, 137, 24, 120))

    for dot_x, dot_y in ((0.68, 0.44), (0.72, 0.64), (0.60, 0.74)):
        r = int(size * 0.018)
        cx = int(size * dot_x)
        cy = int(size * dot_y)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=amber)

    core_r = int(size * 0.04)
    draw.ellipse(
        (
            radar_center[0] - core_r,
            radar_center[1] - core_r,
            radar_center[0] + core_r,
            radar_center[1] + core_r,
        ),
        fill=cream,
    )
    draw.ellipse(
        (
            radar_center[0] - int(core_r * 0.58),
            radar_center[1] - int(core_r * 0.58),
            radar_center[0] + int(core_r * 0.58),
            radar_center[1] + int(core_r * 0.58),
        ),
        fill=warm,
    )

    return image


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    image = draw_icon()
    image.save(PNG_PATH)
    icon_sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    image.save(ICO_PATH, sizes=icon_sizes)
    print(PNG_PATH)
    print(ICO_PATH)


if __name__ == "__main__":
    main()

