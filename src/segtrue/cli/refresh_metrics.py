"""Batch reevaluation for existing SEG-true checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from segtrue.analysis.aggregation import (
    collect_clean_rows,
    collect_degraded_rows,
    collect_grain_rows,
    write_csv,
)
from segtrue.analysis.grains import run_grain_suite, write_grain_csv
from segtrue.analysis.tables import summarize_mean_std
from segtrue.constants import CONFIGS_DIR, DEGRADATION_EVAL_SEED, RUNS_DIR, SUMMARIES_DIR
from segtrue.data.datasets import (
    SegmentationDataset,
    discover_samples,
    filter_samples_by_image_names,
    load_dataset_spec,
)
from segtrue.data.loaders import LoaderConfig, build_dataloader
from segtrue.data.splits import image_names_for_split, load_split_manifest
from segtrue.engine.checkpoint import load_checkpoint
from segtrue.engine.evaluator import evaluate_degradation_suite, evaluate_model, write_degradation_csv
from segtrue.models.factory import build_model
from segtrue.utils.io import load_yaml


RETAINED_TASKS = (
    "dim1_316l_preprocess",
    "dim1_tio_preprocess",
    "dim2_316l_architecture",
    "dim2_tio_architecture",
)

SEGMENTATION_METRIC_KEYS = (
    "dice",
    "miou",
    "precision",
    "recall",
    "accuracy",
    "interior_dice",
    "interior_miou",
    "interior_precision",
    "interior_recall",
    "interior_accuracy",
    "boundary_dice",
    "boundary_miou",
    "boundary_precision",
    "boundary_recall",
    "boundary_accuracy",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reevaluate retained SEG-true runs.")
    parser.add_argument("--tasks", nargs="+", default=list(RETAINED_TASKS))
    parser.add_argument("--runs-root", default=str(RUNS_DIR))
    parser.add_argument("--summaries-root", default=str(SUMMARIES_DIR))
    parser.add_argument("--grain-batch-size", type=int, default=4)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument(
        "--degradations",
        nargs="+",
        default=["gaussian", "salt_pepper", "poisson", "blur", "brightness_contrast"],
    )
    parser.add_argument("--refresh-clean", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    summaries_root = Path(args.summaries_root)
    device = _resolve_device(force_cpu=args.cpu)
    degradation_names = tuple(name.lower() for name in args.degradations)

    spec_cache: dict[str, object] = {}
    sample_cache: dict[str, list] = {}

    for task in args.tasks:
        task_root = runs_root / task
        all_config_paths = sorted(task_root.rglob("config.json"))
        start_index = max(0, args.start_index)
        config_paths = all_config_paths[start_index:]
        if args.max_runs > 0:
            config_paths = config_paths[: args.max_runs]
        if not config_paths:
            print(f"skip empty task={task}")
            continue

        print(f"task={task} runs={len(config_paths)} start_index={start_index} total={len(all_config_paths)}")
        for offset, config_path in enumerate(config_paths, start=start_index + 1):
            run_dir = config_path.parent
            config = json.loads(config_path.read_text(encoding="utf-8"))
            dataset_key = str(config["dataset_key"]).lower()
            preprocess = str(config["preprocess"])
            architecture = str(config["architecture"])
            eval_seed = int(config.get("degradation_eval_seed", DEGRADATION_EVAL_SEED))
            batch_size = int(config.get("batch_size", 4))

            if dataset_key not in spec_cache:
                spec = load_dataset_spec(load_yaml(CONFIGS_DIR / "dataset" / f"{dataset_key}.yaml"))
                spec_cache[dataset_key] = spec
                sample_cache[dataset_key] = discover_samples(spec)
            spec = spec_cache[dataset_key]
            all_samples = sample_cache[dataset_key]

            manifest = load_split_manifest(Path(config["manifest_path"]))
            test_image_names = config.get("test_images") or image_names_for_split(manifest, "test")
            test_samples = filter_samples_by_image_names(all_samples, test_image_names)

            model = build_model(
                architecture=architecture,
                in_channels=_input_channels(preprocess),
                pretrained=False,
            ).to(device)
            load_checkpoint(model, run_dir / "best.ckpt", device=device)

            if args.refresh_clean:
                clean_loader = build_dataloader(
                    SegmentationDataset(test_samples, preprocess=preprocess),
                    LoaderConfig(batch_size=batch_size, shuffle=False, drop_last=False),
                )
                clean_result = evaluate_model(model, clean_loader, device=device, threshold=0.5)
                (run_dir / "test_clean_metrics.json").write_text(
                    json.dumps(clean_result.summary, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                (run_dir / "per_image_clean.json").write_text(
                    json.dumps(clean_result.per_image, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )

            degraded_rows = evaluate_degradation_suite(
                model=model,
                samples=test_samples,
                preprocess=preprocess,
                device=device,
                batch_size=batch_size,
                threshold=0.5,
                degradation_seed=eval_seed,
                degradation_names=degradation_names,
            )
            merged_degraded_rows = _merge_csv_rows(
                existing_rows=_read_csv_rows(run_dir / "test_degraded_metrics.csv"),
                replacement_rows=degraded_rows,
                key_fields=("degradation", "level"),
                sort_fields=("degradation", "level"),
            )
            write_degradation_csv(merged_degraded_rows, run_dir / "test_degraded_metrics.csv")

            grain_rows = run_grain_suite(
                model=model,
                samples=test_samples,
                preprocess=preprocess,
                device=device,
                batch_size=args.grain_batch_size,
                threshold=0.5,
                degradation_seed=eval_seed,
                degradation_names=degradation_names,
                include_clean=True,
            )
            merged_grain_rows = _merge_csv_rows(
                existing_rows=_read_csv_rows(run_dir / "grain_results.csv"),
                replacement_rows=grain_rows,
                key_fields=("degradation", "condition"),
                sort_fields=("degradation", "condition"),
            )
            write_grain_csv(merged_grain_rows, run_dir / "grain_results.csv")

            print(
                f"[{offset}/{len(all_config_paths)}] {task} "
                f"{dataset_key} {architecture} {preprocess} seed={config['seed']}"
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        aggregate_task(task_root, summaries_root / task)


def _read_csv_rows(path: Path) -> list[dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _merge_csv_rows(
    existing_rows: list[dict[str, object]],
    replacement_rows: list[dict[str, object]],
    key_fields: tuple[str, ...],
    sort_fields: tuple[str, ...],
) -> list[dict[str, object]]:
    replacement_keys = {
        tuple(str(row[field]) for field in key_fields)
        for row in replacement_rows
    }
    kept = [
        row
        for row in existing_rows
        if tuple(str(row[field]) for field in key_fields) not in replacement_keys
    ]
    merged = [*kept, *replacement_rows]
    return sorted(merged, key=lambda row: tuple(str(row[field]) for field in sort_fields))


def aggregate_task(runs_root: Path, output_dir: Path) -> None:
    clean_rows = collect_clean_rows(runs_root)
    degraded_rows = collect_degraded_rows(runs_root)
    grain_rows = collect_grain_rows(runs_root)

    write_csv(clean_rows, output_dir / "clean_summary.csv")
    write_csv(degraded_rows, output_dir / "degraded_summary.csv")
    write_csv(grain_rows, output_dir / "grain_summary.csv")

    clean_stats = summarize_mean_std(
        clean_rows,
        group_keys=("dataset", "architecture", "preprocess"),
        metric_keys=SEGMENTATION_METRIC_KEYS,
    )
    write_csv(clean_stats, output_dir / "clean_summary_mean_std.csv")

    degraded_stats = summarize_mean_std(
        degraded_rows,
        group_keys=("dataset", "architecture", "preprocess", "degradation", "level"),
        metric_keys=SEGMENTATION_METRIC_KEYS,
    )
    write_csv(degraded_stats, output_dir / "degraded_summary_mean_std.csv")

    grain_stats = summarize_mean_std(
        grain_rows,
        group_keys=("dataset", "architecture", "preprocess", "degradation", "condition"),
        metric_keys=(
            "n_images",
            "gt_count",
            "pred_count",
            "count_err",
            "count_err_std",
            "gt_area",
            "pred_area",
            "area_err",
            "area_err_std",
            "gt_diam",
            "pred_diam",
            "diam_err",
            "diam_err_std",
        ),
    )
    write_csv(grain_stats, output_dir / "grain_summary_mean_std.csv")
    print(f"aggregated={output_dir}")


def _input_channels(preprocess: str) -> int:
    from segtrue.data.transforms import input_channels_for_preprocess

    return input_channels_for_preprocess(preprocess)


def _resolve_device(force_cpu: bool) -> torch.device:
    if force_cpu or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


if __name__ == "__main__":
    main()
