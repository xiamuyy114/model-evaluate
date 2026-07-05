"""Generate two-dataset preprocessing example panels.

Outputs:
- results/paper_figures_v2/two_dataset_preprocessing_examples.png
- results/paper_figures_v2/preprocessing_examples_12/*.png
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# This script lives in scripts/, so parents[1] is the repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(os.environ.get("SEGTRUE_PROJECT_ROOT", PROJECT_ROOT))
SEGTRUE_SRC = PROJECT_ROOT / "src"
if str(SEGTRUE_SRC) not in sys.path:
    sys.path.insert(0, str(SEGTRUE_SRC))

from segtrue.preprocess.registry import build_prior  # noqa: E402


# Override the dataset root by setting SEGTRUE_DATA_ROOT (expected layout:
# $DATA_ROOT/{316l,tio}/micrographs). Defaults to <repo>/datasets.
DATA_ROOT = Path(os.environ.get("SEGTRUE_DATA_ROOT", PROJECT_ROOT / "datasets"))
OUTPUT_DIR = PROJECT_ROOT / "results" / "paper_figures_v2"
PANEL_DIR = OUTPUT_DIR / "preprocessing_examples_12"

SAMPLES = (
    (
        "316L",
        DATA_ROOT / "316l" / "micrographs" / "RG10_1_1.jpg",
    ),
    (
        "TIO",
        DATA_ROOT / "tio" / "micrographs" / "RG1_1_1.jpg",
    ),
)

OPERATORS = (
    ("Original", None),
    ("Sobel", "sobel"),
    ("Canny", "canny"),
    ("Gabor", "gabor"),
    ("CLAHE", "clahe"),
    ("LBP", "lbp"),
)


def read_rgb(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def render_operator(image_rgb: np.ndarray, operator: str | None) -> np.ndarray:
    if operator is None:
        return image_rgb
    return build_prior(image_rgb, operator)


def save_single_panel(image: np.ndarray, path: Path, is_rgb: bool) -> None:
    fig, ax = plt.subplots(figsize=(4, 4), dpi=300)
    if is_rgb:
        ax.imshow(image)
    else:
        ax.imshow(image, cmap="gray", vmin=0.0, vmax=1.0)
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def to_panel_image(image: np.ndarray, is_rgb: bool, size: int = 420) -> Image.Image:
    if is_rgb:
        arr = image.astype(np.uint8)
    else:
        arr_u8 = np.clip(image * 255.0, 0, 255).astype(np.uint8)
        arr = np.repeat(arr_u8[:, :, None], 3, axis=2)
    panel = Image.fromarray(arr, mode="RGB")
    return panel.resize((size, size), Image.Resampling.LANCZOS)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/calibrib.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size=size)
    return ImageFont.load_default()


def draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    x0, y0, x1, y1 = box
    x = x0 + (x1 - x0 - width) // 2
    y = y0 + (y1 - y0 - height) // 2
    draw.text((x, y), text, fill=(0, 0, 0), font=font)


def save_grid_with_pil(rendered_panels: list[tuple[str, str, np.ndarray, bool]], out_path: Path) -> None:
    panel_size = 420
    col_gap = 22
    row_gap = 54
    title_h = 86
    left_w = 110
    right_pad = 18
    bottom_pad = 18

    n_rows = len(SAMPLES)
    n_cols = len(OPERATORS)
    width = left_w + n_cols * panel_size + (n_cols - 1) * col_gap + right_pad
    height = title_h + n_rows * panel_size + (n_rows - 1) * row_gap + bottom_pad
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    title_font = load_font(50)
    row_font = load_font(42)

    for col, (label, _operator) in enumerate(OPERATORS):
        x = left_w + col * (panel_size + col_gap)
        draw_centered_text(draw, (x, 0, x + panel_size, title_h), label, title_font)

    panel_map = {(name.split("_", 1)[0], label): (image, is_rgb) for name, label, image, is_rgb in rendered_panels}
    dataset_keys = ("316l", "tio")
    for row, ((dataset_name, _path), dataset_key) in enumerate(zip(SAMPLES, dataset_keys)):
        y = title_h + row * (panel_size + row_gap)
        label_layer = Image.new("RGBA", (title_h, left_w), (255, 255, 255, 0))
        label_draw = ImageDraw.Draw(label_layer)
        draw_centered_text(label_draw, (0, 0, title_h, left_w), dataset_name, row_font)
        rotated = label_layer.rotate(90, expand=True)
        canvas.paste(rotated.convert("RGB"), (0, y + (panel_size - rotated.height) // 2))

        for col, (label, _operator) in enumerate(OPERATORS):
            image, is_rgb = panel_map[(dataset_key, label)]
            panel = to_panel_image(image, is_rgb=is_rgb, size=panel_size)
            x = left_w + col * (panel_size + col_gap)
            canvas.paste(panel, (x, y))

    canvas.save(out_path, dpi=(300, 300))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 12,
            "figure.dpi": 300,
            "savefig.dpi": 300,
        }
    )

    rendered_panels: list[tuple[str, str, np.ndarray, bool]] = []

    for row, (dataset_name, image_path) in enumerate(SAMPLES):
        image_rgb = read_rgb(image_path)
        for col, (label, operator) in enumerate(OPERATORS):
            rendered = render_operator(image_rgb, operator)
            is_rgb = operator is None
            panel_name = f"{dataset_name.lower()}_{label.lower().replace(' ', '_')}.png"
            rendered_panels.append((panel_name, label, rendered, is_rgb))

    out_path = OUTPUT_DIR / "two_dataset_preprocessing_examples.png"
    save_grid_with_pil(rendered_panels, out_path)

    for panel_name, _label, rendered, is_rgb in rendered_panels:
        save_single_panel(rendered, PANEL_DIR / panel_name, is_rgb=is_rgb)

    print(out_path)
    print(PANEL_DIR)


if __name__ == "__main__":
    main()
