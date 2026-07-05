"""Aggregation CLI for SEG-true run outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from segtrue.analysis.aggregation import (
    collect_clean_rows,
    collect_degraded_rows,
    collect_grain_rows,
    write_csv,
)
from segtrue.analysis.tables import summarize_mean_std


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
    parser = argparse.ArgumentParser(description="SEG-true result aggregation")
    parser.add_argument("--runs-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)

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

    print(f"clean_rows={len(clean_rows)}")
    print(f"degraded_rows={len(degraded_rows)}")
    print(f"grain_rows={len(grain_rows)}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
