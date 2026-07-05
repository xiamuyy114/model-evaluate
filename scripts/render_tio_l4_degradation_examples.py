"""Render TIO clean and L4-degraded segmentation examples."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from segtrue.constants import CONFIGS_DIR, DEGRADATION_EVAL_SEED  # noqa: E402
from segtrue.data.datasets import SegmentationDataset, SampleRecord, discover_samples, load_dataset_spec  # noqa: E402
from segtrue.data.transforms import input_channels_for_preprocess  # noqa: E402
from segtrue.degrade.registry import DEGRADATION_LEVELS, DegradationSpec, apply_degradation  # noqa: E402
from segtrue.engine.checkpoint import load_checkpoint  # noqa: E402
from segtrue.engine.metrics import compute_batch_metrics  # noqa: E402
from segtrue.models.factory import build_model  # noqa: E402
from segtrue.utils.io import load_yaml  # noqa: E402


DEFAULT_RUN_DIR = (
    PROJECT_ROOT
    / "results"
    / "runs"
    / "dim1_tio_preprocess"
    / "tio"
    / "unet_r34"
    / "sobel_gabor"
    / "seed_42"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "figures" / "tio_l4_segmentation_examples"


@dataclass(frozen=True)
class Condition:
    key: str
    title: str
    degradation_name: str | None
    degradation_spec: DegradationSpec | None


def main() -> None:
    parser = argparse.ArgumentParser(description="Render TIO L4 degradation segmentation examples.")
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--image-name", default="RG1_1_1.jpg")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if str(config["dataset_key"]).lower() != "tio":
        raise ValueError(f"Expected a TIO run, got dataset_key={config['dataset_key']}")

    spec = load_dataset_spec(load_yaml(CONFIGS_DIR / "dataset" / "tio.yaml"))
    sample = find_sample(discover_samples(spec), args.image_name)
    device = resolve_device(force_cpu=args.cpu)
    model = build_model(
        architecture=str(config["architecture"]),
        in_channels=input_channels_for_preprocess(str(config["preprocess"])),
        pretrained=False,
    ).to(device)
    load_checkpoint(model, run_dir / "best.ckpt", device=device)
    model.eval()

    rows: list[dict[str, Any]] = []
    for condition in build_conditions():
        display_rgb = load_display_rgb(sample, condition, int(config.get("degradation_eval_seed", DEGRADATION_EVAL_SEED)))
        pred_mask, gt_mask, metrics = predict_condition(
            model=model,
            sample=sample,
            preprocess=str(config["preprocess"]),
            device=device,
            threshold=args.threshold,
            condition=condition,
            degradation_seed=int(config.get("degradation_eval_seed", DEGRADATION_EVAL_SEED)),
        )
        output_path = output_dir / f"{condition.key}.png"
        raw_pred_path = output_dir / "raw_predictions" / f"{condition.key}_pred_mask.png"
        raw_overlay_path = output_dir / "raw_overlays" / f"{condition.key}_overlay.png"
        render_overlay(
            image_rgb=display_rgb,
            pred_mask=pred_mask,
            gt_mask=gt_mask,
            title=f"TIO {condition.title}",
            subtitle=(
                f"{config['architecture']} / {config['preprocess']} / {args.image_name} "
                f"| mIoU={metrics['miou']:.4f}, Dice={metrics['dice']:.4f}"
            ),
            output_path=output_path,
        )
        write_raw_prediction(pred_mask, raw_pred_path)
        write_raw_overlay(display_rgb, pred_mask, raw_overlay_path)
        rows.append(
            {
                "condition": condition.key,
                "title": condition.title,
                "image_name": args.image_name,
                "run_dir": str(run_dir),
                "output_path": str(output_path),
                "raw_prediction_path": str(raw_pred_path),
                "raw_overlay_path": str(raw_overlay_path),
                "degradation": condition.degradation_name or "clean",
                "level": condition.degradation_spec.label if condition.degradation_spec else "clean",
                **metrics,
            }
        )

    write_csv(rows, output_dir / "metrics.csv")
    print(f"wrote {output_dir}")


def build_conditions() -> list[Condition]:
    names = [
        ("gaussian", "Gaussian noise L4"),
        ("salt_pepper", "Salt-pepper noise L4"),
        ("poisson", "Poisson noise L4"),
        ("blur", "Gaussian blur L4"),
        ("brightness_contrast", "Brightness/contrast L4"),
    ]
    conditions = [Condition("clean", "Clean", None, None)]
    for name, title in names:
        l4 = next(level for level in DEGRADATION_LEVELS[name] if level.label.endswith("_l4"))
        conditions.append(Condition(l4.label, title, name, l4))
    return conditions


def find_sample(samples: list[SampleRecord], image_name: str) -> SampleRecord:
    for sample in samples:
        if sample.image_name == image_name:
            return sample
    raise KeyError(f"Image not found in TIO samples: {image_name}")


def load_display_rgb(sample: SampleRecord, condition: Condition, degradation_seed: int) -> np.ndarray:
    image_bgr = cv2.imread(str(sample.image_path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(sample.image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    if condition.degradation_name is None or condition.degradation_spec is None:
        return image_rgb
    return apply_degradation(
        image_rgb=image_rgb,
        image_name=sample.image_name,
        name=condition.degradation_name,
        params=condition.degradation_spec.params,
        base_seed=degradation_seed,
    )


@torch.no_grad()
def predict_condition(
    model: torch.nn.Module,
    sample: SampleRecord,
    preprocess: str,
    device: torch.device,
    threshold: float,
    condition: Condition,
    degradation_seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    dataset = SegmentationDataset(
        samples=[sample],
        preprocess=preprocess,
        degradation_name=condition.degradation_name,
        degradation_params=condition.degradation_spec.params if condition.degradation_spec else None,
        degradation_seed=degradation_seed,
    )
    item = dataset[0]
    image = item["image"].unsqueeze(0).to(device)
    mask = item["mask"].unsqueeze(0).to(device)
    logits = model(image)
    pred = (torch.sigmoid(logits)[0, 0].detach().cpu().numpy() >= threshold).astype(np.uint8)
    gt = item["mask"][0].numpy().astype(np.uint8)
    metrics = compute_batch_metrics(logits.detach().cpu(), mask.detach().cpu(), threshold=threshold)[0]
    return pred, gt, metrics


def render_overlay(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    title: str,
    subtitle: str,
    output_path: Path,
) -> None:
    overlay = image_rgb.astype(np.float32).copy()
    gt_boundary = mask_boundary(gt_mask)
    pred_boundary = mask_boundary(pred_mask)
    overlay[gt_boundary] = (0, 255, 255)
    overlay[pred_boundary] = (255, 32, 32)
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    fig, axis = plt.subplots(figsize=(6.2, 6.2), constrained_layout=True)
    axis.imshow(overlay)
    axis.set_title(f"{title}\n{subtitle}", fontsize=10)
    axis.axis("off")
    pred_patch = plt.Line2D([0], [0], color="#ff2020", linewidth=3, label="Prediction boundary")
    gt_patch = plt.Line2D([0], [0], color="#00ffff", linewidth=3, label="Ground truth boundary")
    axis.legend(handles=[pred_patch, gt_patch], loc="lower center", frameon=True, fontsize=8)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def write_raw_prediction(pred_mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = (pred_mask.astype(np.uint8).clip(0, 1) * 255)
    Image.fromarray(image, mode="L").save(path)


def write_raw_overlay(image_rgb: np.ndarray, pred_mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = image_rgb.astype(np.float32).copy()
    boundary = mask_boundary(pred_mask)
    overlay[boundary] = (255, 32, 32)
    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8), mode="RGB").save(path)


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    binary = mask.astype(np.uint8).clip(0, 1)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel) > 0


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_device(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


if __name__ == "__main__":
    main()
