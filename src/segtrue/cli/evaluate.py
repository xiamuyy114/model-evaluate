"""Evaluation CLI for clean and degraded checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from segtrue.constants import CONFIGS_DIR, DEGRADATION_EVAL_SEED
from segtrue.data.datasets import discover_samples, filter_samples_by_image_names, load_dataset_spec
from segtrue.data.loaders import LoaderConfig, build_dataloader
from segtrue.data.splits import image_names_for_split, load_split_manifest
from segtrue.engine.checkpoint import load_checkpoint
from segtrue.engine.evaluator import evaluate_degradation_suite, evaluate_model, write_degradation_csv
from segtrue.models.factory import build_model
from segtrue.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="SEG-true unified evaluation")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    dataset_key = str(config["dataset_key"]).lower()
    preprocess = str(config["preprocess"])
    architecture = str(config["architecture"])
    degradation_eval_seed = int(config.get("degradation_eval_seed", DEGRADATION_EVAL_SEED))

    spec = load_dataset_spec(load_yaml(CONFIGS_DIR / "dataset" / f"{dataset_key}.yaml"))
    all_samples = discover_samples(spec)
    manifest = load_split_manifest(Path(config["manifest_path"]))
    test_image_names = config.get("test_images") or image_names_for_split(manifest, "test")
    test_samples = filter_samples_by_image_names(all_samples, test_image_names)

    test_loader = build_dataloader(
        load_clean_dataset(test_samples, preprocess),
        LoaderConfig(batch_size=args.batch_size, shuffle=False, drop_last=False),
    )
    device = resolve_device(force_cpu=args.cpu)
    model = build_model(
        architecture=architecture,
        in_channels=_input_channels(preprocess),
        pretrained=False,
    ).to(device)
    load_checkpoint(model, run_dir / "best.ckpt", device=device)

    clean_result = evaluate_model(model, test_loader, device=device, threshold=0.5)
    (run_dir / "test_clean_metrics.json").write_text(
        json.dumps(clean_result.summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    degraded_rows = evaluate_degradation_suite(
        model=model,
        samples=test_samples,
        preprocess=preprocess,
        device=device,
        batch_size=args.batch_size,
        threshold=0.5,
        degradation_seed=degradation_eval_seed,
    )
    write_degradation_csv(degraded_rows, run_dir / "test_degraded_metrics.csv")
    print(f"run_dir={run_dir}")
    print(f"test_clean_dice={clean_result.summary['dice']:.6f}")
    print(f"degraded_rows={len(degraded_rows)}")


def load_clean_dataset(test_samples, preprocess: str):
    from segtrue.data.datasets import SegmentationDataset

    return SegmentationDataset(test_samples, preprocess=preprocess)


def _input_channels(preprocess: str) -> int:
    from segtrue.data.transforms import input_channels_for_preprocess

    return input_channels_for_preprocess(preprocess)


def resolve_device(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


if __name__ == "__main__":
    main()
