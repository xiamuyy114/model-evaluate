"""Run-dir based grain analysis CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from segtrue.analysis.grains import run_grain_suite, write_grain_csv
from segtrue.constants import CONFIGS_DIR, DEGRADATION_EVAL_SEED
from segtrue.data.datasets import discover_samples, filter_samples_by_image_names, load_dataset_spec
from segtrue.data.splits import image_names_for_split, load_split_manifest
from segtrue.engine.checkpoint import load_checkpoint
from segtrue.models.factory import build_model
from segtrue.utils.io import load_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description="SEG-true grain analysis")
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

    device = resolve_device(force_cpu=args.cpu)
    model = build_model(
        architecture=architecture,
        in_channels=_input_channels(preprocess),
        pretrained=False,
    ).to(device)
    load_checkpoint(model, run_dir / "best.ckpt", device=device)

    rows = run_grain_suite(
        model=model,
        samples=test_samples,
        preprocess=preprocess,
        device=device,
        batch_size=args.batch_size,
        threshold=0.5,
        degradation_seed=degradation_eval_seed,
    )
    write_grain_csv(rows, run_dir / "grain_results.csv")
    print(f"run_dir={run_dir}")
    print(f"grain_rows={len(rows)}")


def resolve_device(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def _input_channels(preprocess: str) -> int:
    from segtrue.data.transforms import input_channels_for_preprocess

    return input_channels_for_preprocess(preprocess)


if __name__ == "__main__":
    main()
