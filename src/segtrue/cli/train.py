"""Minimal CLI for the first reconstruction milestone."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import torch

from segtrue.constants import (
    CONFIGS_DIR,
    DATA_DIR,
    DEGRADATION_EVAL_SEED,
    PAPER_SPLIT_SEEDS,
)
from segtrue.data.datasets import (
    SegmentationDataset,
    discover_samples,
    filter_samples_by_image_names,
    load_dataset_spec,
)
from segtrue.data.loaders import LoaderConfig, build_dataloader
from segtrue.data.splits import (
    build_group_split_manifest,
    image_names_for_split,
    load_split_manifest,
    save_split_manifest,
)
from segtrue.engine.losses import build_loss
from segtrue.engine.evaluator import evaluate_degradation_suite, write_degradation_csv
from segtrue.engine.trainer import TrainerConfig, train_run
from segtrue.models.factory import build_model
from segtrue.utils.manifest import write_run_manifest
from segtrue.utils.io import ensure_dir, load_yaml
from segtrue.utils.runs import build_run_dir
from segtrue.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="SEG-true data-path utilities")
    subparsers = parser.add_subparsers(dest="command", required=True)

    make_splits = subparsers.add_parser("make-splits", help="Generate deterministic split manifests")
    make_splits.add_argument("--dataset", required=True, choices=("tio", "316l"))
    make_splits.add_argument("--seed", type=int, nargs="+", default=None)

    inspect_batch = subparsers.add_parser("inspect-batch", help="Inspect one batch shape from the unified dataset path")
    inspect_batch.add_argument("--dataset", required=True, choices=("tio", "316l"))
    inspect_batch.add_argument("--preprocess", required=True, choices=("rgb", "sobel", "canny", "gabor", "sobel_gabor", "clahe", "lbp"))
    inspect_batch.add_argument("--batch-size", type=int, default=2)
    inspect_batch.add_argument("--split", choices=("train", "val", "test"))

    show_split = subparsers.add_parser("show-split", help="Print split summary from a generated manifest")
    show_split.add_argument("--dataset", required=True, choices=("tio", "316l"))
    show_split.add_argument("--seed", type=int, default=42)

    fit = subparsers.add_parser("fit", help="Run one unified training job")
    fit.add_argument("--task", default="adhoc")
    fit.add_argument("--dataset", required=True, choices=("tio", "316l"))
    fit.add_argument("--preprocess", required=True, choices=("rgb", "sobel", "canny", "gabor", "sobel_gabor", "clahe", "lbp"))
    fit.add_argument("--arch", required=True, choices=("unet_r34", "deeplabv3plus_r34"))
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--epochs", type=int, default=50)
    fit.add_argument("--batch-size", type=int, default=4)
    fit.add_argument("--lr", type=float, default=1e-3)
    fit.add_argument("--weight-decay", type=float, default=1e-4)
    fit.add_argument("--limit-train", type=int, default=0)
    fit.add_argument("--limit-val", type=int, default=0)
    fit.add_argument("--limit-test", type=int, default=0)
    fit.add_argument("--cpu", action="store_true")
    fit.add_argument("--pretrained", action="store_true")

    args = parser.parse_args()
    if args.command == "make-splits":
        handle_make_splits(dataset_key=args.dataset, seeds=args.seed)
        return
    if args.command == "inspect-batch":
        handle_inspect_batch(
            dataset_key=args.dataset,
            preprocess=args.preprocess,
            batch_size=args.batch_size,
            split_name=args.split,
        )
        return
    if args.command == "show-split":
        handle_show_split(dataset_key=args.dataset, seed=args.seed)
        return
    if args.command == "fit":
        handle_fit(args)
        return
    raise RuntimeError(f"Unhandled command: {args.command}")


def handle_make_splits(dataset_key: str, seeds: list[int]) -> None:
    spec = _load_dataset_spec(dataset_key)
    samples = discover_samples(spec)
    output_dir = ensure_dir(DATA_DIR / "splits")
    seed_list = list(seeds) if seeds is not None else list(PAPER_SPLIT_SEEDS[spec.key])
    for seed in seed_list:
        manifest = build_group_split_manifest(dataset_key=spec.key, samples=samples, seed=seed)
        output_path = output_dir / f"{spec.key}_groups_seed{seed}.json"
        save_split_manifest(manifest, output_path)
        print(f"wrote {output_path}")


def handle_inspect_batch(
    dataset_key: str,
    preprocess: str,
    batch_size: int,
    split_name: str | None,
) -> None:
    runtime_cfg = _load_runtime_config()
    spec = _load_dataset_spec(dataset_key)
    samples = discover_samples(spec)
    if split_name is not None:
        seed = PAPER_SPLIT_SEEDS[spec.key][0]
        manifest = load_split_manifest(DATA_DIR / "splits" / f"{spec.key}_groups_seed{seed}.json")
        image_names = image_names_for_split(manifest, split_name)
        samples = filter_samples_by_image_names(samples, image_names)
    dataset = SegmentationDataset(samples=samples[: max(batch_size, 2)], preprocess=preprocess)
    loader = build_dataloader(
        dataset,
        LoaderConfig(
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=int(runtime_cfg["num_workers"]),
            pin_memory=bool(runtime_cfg["pin_memory"]),
        ),
    )
    batch = next(iter(loader))
    print(f"dataset={spec.display_name}")
    print(f"preprocess={preprocess}")
    if split_name is not None:
        print(f"split={split_name}")
    print(f"image shape={tuple(batch['image'].shape)}")
    print(f"mask shape={tuple(batch['mask'].shape)}")
    print(f"names={list(batch['image_name'])}")


def handle_show_split(dataset_key: str, seed: int) -> None:
    spec = _load_dataset_spec(dataset_key)
    manifest = load_split_manifest(DATA_DIR / "splits" / f"{spec.key}_groups_seed{seed}.json")
    print(f"dataset={spec.display_name}")
    print(f"seed={manifest.seed}")
    print(f"train_groups={manifest.train_groups}")
    print(f"val_groups={manifest.val_groups}")
    print(f"test_groups={manifest.test_groups}")
    print(
        "counts="
        f"train:{len(manifest.train_images)} "
        f"val:{len(manifest.val_images)} "
        f"test:{len(manifest.test_images)}"
    )


def handle_fit(args: argparse.Namespace) -> None:
    runtime_cfg = _load_runtime_config()
    set_global_seed(
        args.seed,
        deterministic=bool(runtime_cfg["deterministic"]),
        cudnn_benchmark=bool(runtime_cfg["cudnn_benchmark"]),
    )
    spec = _load_dataset_spec(args.dataset)
    manifest_path = DATA_DIR / "splits" / f"{spec.key}_groups_seed{args.seed}.json"
    if not manifest_path.exists():
        handle_make_splits(dataset_key=args.dataset, seeds=[args.seed])
    manifest = load_split_manifest(manifest_path)
    samples = discover_samples(spec)
    train_samples = filter_samples_by_image_names(samples, image_names_for_split(manifest, "train"))
    val_samples = filter_samples_by_image_names(samples, image_names_for_split(manifest, "val"))
    test_samples = filter_samples_by_image_names(samples, image_names_for_split(manifest, "test"))

    if args.limit_train > 0:
        train_samples = train_samples[: args.limit_train]
    if args.limit_val > 0:
        val_samples = val_samples[: args.limit_val]
    if args.limit_test > 0:
        test_samples = test_samples[: args.limit_test]

    train_dataset = SegmentationDataset(train_samples, preprocess=args.preprocess)
    val_dataset = SegmentationDataset(val_samples, preprocess=args.preprocess)
    test_dataset = SegmentationDataset(test_samples, preprocess=args.preprocess)

    train_loader = build_dataloader(
        train_dataset,
        LoaderConfig(
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            num_workers=int(runtime_cfg["num_workers"]),
            pin_memory=bool(runtime_cfg["pin_memory"]),
        ),
    )
    val_loader = build_dataloader(
        val_dataset,
        LoaderConfig(
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=int(runtime_cfg["num_workers"]),
            pin_memory=bool(runtime_cfg["pin_memory"]),
        ),
    )
    test_loader = build_dataloader(
        test_dataset,
        LoaderConfig(
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=int(runtime_cfg["num_workers"]),
            pin_memory=bool(runtime_cfg["pin_memory"]),
        ),
    )

    device = _resolve_device(force_cpu=args.cpu)
    model = build_model(
        architecture=args.arch,
        in_channels=_input_channels(args.preprocess),
        pretrained=args.pretrained,
    ).to(device)
    run_dir = (
        build_run_dir(
            task=args.task,
            dataset_key=spec.key,
            architecture=args.arch,
            preprocess=args.preprocess,
            seed=args.seed,
        )
    )
    write_run_manifest(
        run_dir / "config.json",
        {
            "task": args.task,
            "dataset": spec.display_name,
            "dataset_key": spec.key,
            "preprocess": args.preprocess,
            "architecture": args.arch,
            "seed": args.seed,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "pretrained": args.pretrained,
            "device": str(device),
            "platform": platform.platform(),
            "manifest_path": str(manifest_path),
            "degradation_eval_seed": DEGRADATION_EVAL_SEED,
            "runtime": runtime_cfg,
            "train_images": [sample.image_name for sample in train_samples],
            "val_images": [sample.image_name for sample in val_samples],
            "test_images": [sample.image_name for sample in test_samples],
        },
    )

    results = train_run(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        loss_fn=build_loss(),
        device=device,
        run_dir=run_dir,
        config=TrainerConfig(
            epochs=args.epochs,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            threshold=0.5,
            amp=bool(runtime_cfg["amp"]) and not args.cpu,
        ),
    )
    print(f"run_dir={run_dir}")
    print(f"val_dice={results['val']['dice']:.6f}")
    print(f"test_clean_dice={results['test_clean']['dice']:.6f}")
    degraded_rows = evaluate_degradation_suite(
        model=model,
        samples=test_samples,
        preprocess=args.preprocess,
        device=device,
        batch_size=args.batch_size,
        threshold=0.5,
        degradation_seed=DEGRADATION_EVAL_SEED,
    )
    write_degradation_csv(degraded_rows, run_dir / "test_degraded_metrics.csv")
    print(f"degraded_rows={len(degraded_rows)}")


def _load_dataset_spec(dataset_key: str):
    config_path = CONFIGS_DIR / "dataset" / f"{dataset_key}.yaml"
    payload = load_yaml(Path(config_path))
    return load_dataset_spec(payload)


def _load_runtime_config() -> dict[str, object]:
    payload = load_yaml(CONFIGS_DIR / "runtime" / "reproducible.yaml")
    runtime = payload.get("runtime", {})
    return {
        "num_workers": int(runtime.get("num_workers", 0)),
        "pin_memory": bool(runtime.get("pin_memory", False)),
        "deterministic": bool(runtime.get("deterministic", False)),
        "amp": bool(runtime.get("amp", True)),
        "cudnn_benchmark": bool(runtime.get("cudnn_benchmark", False)),
    }


def _input_channels(preprocess: str) -> int:
    from segtrue.data.transforms import input_channels_for_preprocess

    return input_channels_for_preprocess(preprocess)


def _resolve_device(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


if __name__ == "__main__":
    main()
