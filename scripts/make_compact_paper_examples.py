"""Build compact paper-ready example figures from the large L4 grids."""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# Repo root = parent of this script's directory (scripts/ -> repo root).
ROOT = Path(os.environ.get("SEGTRUE_PROJECT_ROOT", Path(__file__).resolve().parents[1]))
FIG_DIR = Path(os.environ.get("SEGTRUE_PAPER_FIGURES", ROOT / "results" / "paper_figures_v2"))
OUT_DIR = FIG_DIR / "compact_examples"

SEG_GRID = FIG_DIR / "fig_unet_tio_l4_preprocess_grid_representative.png"
RESP_GRID = FIG_DIR / "fig_tio_l4_preprocess_response_grid_representative.png"


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Pick the first available CJK-capable font across platforms, else default."""
    for candidate in (
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Backward-compatible wrapper; loads a font by path with fallback."""
    if Path(path).exists():
        return ImageFont.truetype(path, size=size)
    return _load_font(size)


# Preferred font paths (Windows CJK fonts); font() falls back to _load_font
# when these are unavailable, so the script stays runnable on other platforms.
FONT_REG = r"C:\Windows\Fonts\msyh.ttc"
FONT_BOLD = r"C:\Windows\Fonts\msyhbd.ttc"

F_TITLE = font(FONT_BOLD, 34)
F_HEAD = font(FONT_BOLD, 25)
F_LABEL = font(FONT_BOLD, 23)
F_SMALL = font(FONT_REG, 19)


def text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fnt, fill=(0, 0, 0)) -> None:
    x, y = xy
    for line in text.split("\n"):
        draw.text((x, y), line, font=fnt, fill=fill)
        y += int(fnt.size * 1.25)


def center_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    fnt,
    fill=(0, 0, 0),
) -> None:
    x0, y0, x1, y1 = box
    lines = text.split("\n")
    line_h = int(fnt.size * 1.22)
    total_h = line_h * len(lines)
    y = y0 + max(0, (y1 - y0 - total_h) // 2)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=fnt)
        x = x0 + max(0, (x1 - x0 - (bbox[2] - bbox[0])) // 2)
        draw.text((x, y), line, font=fnt, fill=fill)
        y += line_h


def resize_panel(panel: Image.Image, size: int) -> Image.Image:
    return panel.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def draw_panel(
    canvas: Image.Image,
    xy: tuple[int, int],
    panel: Image.Image,
    title: str,
    tile: int,
    title_h: int,
) -> None:
    draw = ImageDraw.Draw(canvas)
    x, y = xy
    center_text(draw, (x, y, x + tile, y + title_h), title, F_SMALL)
    canvas.paste(panel, (x, y + title_h))
    draw.rectangle((x, y + title_h, x + tile - 1, y + title_h + tile - 1), outline=(50, 50, 50), width=2)


def crop_seg(src: Image.Image, row: str, col: str) -> Image.Image:
    xs = {
        "Normal": 419,
        "Gaussian L4": 849,
        "S&P L4": 1280,
        "Poisson L4": 1710,
        "Blur L4": 2140,
        "Contrast L4": 2570,
    }
    ys = {
        "Input": 95,
        "RGB": 475,
        "RGB+Sobel": 854,
        "RGB+Canny": 1234,
        "RGB+Gabor": 1614,
        "RGB+Sobel+Gabor": 1994,
        "RGB+CLAHE": 2373,
        "RGB+LBP": 2753,
    }
    x, y = xs[col], ys[row]
    return src.crop((x, y, x + 352, y + 352))


def crop_resp(src: Image.Image, row: str, col: str) -> Image.Image:
    xs = {
        "Normal": 435,
        "Gaussian L4": 865,
        "S&P L4": 1296,
        "Poisson L4": 1726,
        "Blur L4": 2156,
        "Contrast L4": 2586,
    }
    ys = {
        "Input": 86,
        "Sobel": 432,
        "Canny": 777,
        "Gabor": 1123,
        "CLAHE": 1468,
        "LBP": 1814,
    }
    x, y = xs[col], ys[row]
    return src.crop((x, y, x + 320, y + 320))


def make_segmentation_examples() -> Path:
    src = Image.open(SEG_GRID).convert("RGBA")
    tile = 282
    title_h = 52
    row_h = title_h + tile + 28
    left_w = 310
    gap = 34
    top = 92
    width = left_w + tile * 2 + gap * 3
    height = top + row_h * 7 + 24
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    center_text(
        draw,
        (0, 12, width, 62),
        "图11 精简示例：U-Net 在 TIO L4 退化下的分割错误模式",
        F_TITLE,
    )

    rows = [
        (
            "Sobel\n随机噪声误检",
            [("RGB+Sobel", "Gaussian L4", "Gaussian L4\nRGB+Sobel"), ("RGB+Sobel", "S&P L4", "S&P L4\nRGB+Sobel")],
        ),
        (
            "Canny\n伪边缘少\n弱边界保守",
            [("RGB+Canny", "Gaussian L4", "Gaussian L4\nRGB+Canny"), ("RGB+Canny", "S&P L4", "S&P L4\nRGB+Canny")],
        ),
        (
            "Gabor\n抑噪较好\n边界保守",
            [("RGB+Gabor", "Gaussian L4", "Gaussian L4\nRGB+Gabor"), ("RGB+Gabor", "S&P L4", "S&P L4\nRGB+Gabor")],
        ),
        (
            "Sobel+Gabor\n误检/连续性折中",
            [("RGB+Sobel+Gabor", "Gaussian L4", "Gaussian L4\nRGB+Sobel+Gabor"), ("RGB+Sobel+Gabor", "S&P L4", "S&P L4\nRGB+Sobel+Gabor")],
        ),
        (
            "CLAHE / LBP\n退化类型依赖",
            [("RGB+CLAHE", "Gaussian L4", "Gaussian L4\nRGB+CLAHE"), ("RGB+LBP", "S&P L4", "S&P L4\nRGB+LBP")],
        ),
        (
            "Poisson / Blur\n整体差异较小",
            [("RGB+Sobel+Gabor", "Poisson L4", "Poisson L4\nRGB+Sobel+Gabor"), ("RGB+Sobel+Gabor", "Blur L4", "Blur L4\nRGB+Sobel+Gabor")],
        ),
        (
            "Contrast\n晶界断裂",
            [("RGB+Gabor", "Contrast L4", "Contrast L4\nRGB+Gabor"), ("RGB+Sobel+Gabor", "Contrast L4", "Contrast L4\nRGB+Sobel+Gabor")],
        ),
    ]

    for i, (label, items) in enumerate(rows):
        y = top + i * row_h
        if i > 0:
            draw.line((18, y - 14, width - 18, y - 14), fill=(225, 225, 225), width=2)
        center_text(draw, (18, y + title_h, left_w - 18, y + title_h + tile), label, F_LABEL)
        for j, (method, condition, panel_title) in enumerate(items):
            panel = resize_panel(crop_seg(src, method, condition), tile)
            x = left_w + gap + j * (tile + gap)
            draw_panel(canvas, (x, y), panel, panel_title, tile, title_h)

    out = OUT_DIR / "fig11_unet_tio_l4_segmentation_key_examples.png"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(300, 300))
    canvas.crop((0, 80, canvas.width, canvas.height)).save(
        OUT_DIR / "fig11_unet_tio_l4_segmentation_key_examples_notitle.png",
        dpi=(300, 300),
    )
    return out


def make_response_examples() -> Path:
    src = Image.open(RESP_GRID).convert("RGBA")
    tile = 300
    title_h = 46
    row_h = title_h + tile + 26
    left_w = 310
    gap = 36
    top = 128
    width = left_w + tile * 2 + gap * 3
    height = top + row_h * 6 + 24
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    center_text(
        draw,
        (0, 12, width, 62),
        "图12 精简示例：TIO L4 退化下的输入先验响应",
        F_TITLE,
    )
    center_text(draw, (left_w + gap, 78, left_w + gap + tile, 116), "Gaussian L4", F_HEAD)
    center_text(draw, (left_w + gap * 2 + tile, 78, left_w + gap * 2 + tile * 2, 116), "S&P L4", F_HEAD)

    rows = [
        ("退化输入", "Input", "输入图像"),
        ("Sobel\n噪点放大", "Sobel", "Sobel"),
        ("Canny\n噪声响应少\n弱边界丢失", "Canny", "Canny"),
        ("Gabor\n抑噪与保边折中", "Gabor", "Gabor"),
        ("CLAHE\n增强边界\n也增强噪声", "CLAHE", "CLAHE"),
        ("LBP\n高斯不稳\n椒盐保留较多", "LBP", "LBP"),
    ]

    for i, (label, method, panel_label) in enumerate(rows):
        y = top + i * row_h
        if i > 0:
            draw.line((18, y - 13, width - 18, y - 13), fill=(225, 225, 225), width=2)
        center_text(draw, (18, y + title_h, left_w - 18, y + title_h + tile), label, F_LABEL)
        for j, condition in enumerate(("Gaussian L4", "S&P L4")):
            panel = resize_panel(crop_resp(src, method, condition), tile)
            x = left_w + gap + j * (tile + gap)
            draw_panel(canvas, (x, y), panel, panel_label, tile, title_h)

    out = OUT_DIR / "fig12_tio_l4_preprocess_response_key_examples.png"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    canvas.save(out, dpi=(300, 300))
    canvas.crop((0, 72, canvas.width, canvas.height)).save(
        OUT_DIR / "fig12_tio_l4_preprocess_response_key_examples_notitle.png",
        dpi=(300, 300),
    )
    return out


def main() -> None:
    print(make_segmentation_examples())
    print(make_response_examples())


if __name__ == "__main__":
    main()
