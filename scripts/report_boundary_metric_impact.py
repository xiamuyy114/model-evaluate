"""Summarize the impact of boundary-positive metrics after reevaluation."""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_ROOT = ROOT / "results" / "summaries"
OUT_PATH = SUMMARY_ROOT / "boundary_metric_impact_report.md"
L4_LEVELS = {"gaussian_l4", "sp_l4", "poisson_l4", "blur_l4", "bc_l4"}


def main() -> None:
    lines: list[str] = [
        "# Boundary Metric Impact Report",
        "",
        "This report uses the reevaluated interior-positive and boundary-positive metrics.",
        "",
    ]
    lines.extend(_dim1_table("dim1_316l_preprocess", "316L"))
    lines.append("")
    lines.extend(_dim1_table("dim1_tio_preprocess", "Ti alloy"))
    lines.append("")
    lines.extend(_dim2_table("316L", "dim1_316l_preprocess", "dim2_316l_architecture"))
    lines.append("")
    lines.extend(_dim2_table("Ti alloy", "dim1_tio_preprocess", "dim2_tio_architecture"))
    lines.append("")
    OUT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(OUT_PATH)


def _dim1_table(task: str, label: str) -> list[str]:
    clean = _read_summary(task, "clean_summary.csv")
    degraded = _read_summary(task, "degraded_summary.csv")
    clean_by_key = {
        (row["architecture"], row["preprocess"], row["seed"]): row
        for row in clean
    }
    clean_by_pre: dict[str, list[dict[str, str]]] = {}
    for row in clean:
        clean_by_pre.setdefault(row["preprocess"], []).append(row)
    drops_by_pre: dict[str, list[tuple[float, float]]] = {}
    for row in degraded:
        if row["level"] not in L4_LEVELS:
            continue
        preprocess = row["preprocess"]
        clean_row = clean_by_key[(row["architecture"], preprocess, row["seed"])]
        interior_drop = _drop(clean_row["interior_dice"], row["interior_dice"])
        boundary_drop = _drop(clean_row["boundary_dice"], row["boundary_dice"])
        drops_by_pre.setdefault(preprocess, []).append((interior_drop, boundary_drop))

    lines = [
        f"## {label} U-Net Preprocessing L4 Average Drop",
        "",
        "| Preprocess | Interior clean Dice | Boundary clean Dice | Interior L4 Drop% | Boundary L4 Drop% |",
        "|---|---:|---:|---:|---:|",
    ]
    rows = []
    for preprocess, drops in drops_by_pre.items():
        clean_rows = clean_by_pre[preprocess]
        rows.append(
            (
                mean(item[1] for item in drops),
                preprocess,
                mean(float(row["interior_dice"]) for row in clean_rows),
                mean(float(row["boundary_dice"]) for row in clean_rows),
                mean(item[0] for item in drops),
            )
        )
    for boundary_drop, preprocess, interior_clean, boundary_clean, interior_drop in sorted(rows):
        lines.append(
            f"| {preprocess} | {interior_clean:.4f} | {boundary_clean:.4f} | "
            f"{interior_drop:.2f} | {boundary_drop:.2f} |"
        )
    return lines


def _dim2_table(label: str, unet_task: str, dlv3_task: str) -> list[str]:
    unet_clean = _read_summary(unet_task, "clean_summary.csv")
    dlv3_clean = _read_summary(dlv3_task, "clean_summary.csv")
    unet_degraded = _read_summary(unet_task, "degraded_summary.csv")
    dlv3_degraded = _read_summary(dlv3_task, "degraded_summary.csv")

    shared_seeds = {row["seed"] for row in dlv3_clean}
    unet_drops = _l4_drop_by_pre(unet_clean, unet_degraded, shared_seeds=shared_seeds)
    dlv3_drops = _l4_drop_by_pre(dlv3_clean, dlv3_degraded, shared_seeds=shared_seeds)

    common = sorted(set(unet_drops) & set(dlv3_drops))
    lines = [
        f"## {label} Architecture L4 Average Drop Gap",
        "",
        "| Preprocess | U-Net boundary Drop% | DLV3+ boundary Drop% | Gap DLV3+ - U-Net pp |",
        "|---|---:|---:|---:|",
    ]
    for preprocess in common:
        unet_drop = unet_drops[preprocess]
        dlv3_drop = dlv3_drops[preprocess]
        lines.append(
            f"| {preprocess} | {unet_drop:.2f} | {dlv3_drop:.2f} | {dlv3_drop - unet_drop:.2f} |"
        )
    return lines


def _l4_drop_by_pre(
    clean: list[dict[str, str]],
    degraded: list[dict[str, str]],
    shared_seeds: set[str],
) -> dict[str, float]:
    clean_by_key = {
        (row["architecture"], row["preprocess"], row["seed"]): row
        for row in clean
        if row["seed"] in shared_seeds
    }
    drops_by_pre: dict[str, list[float]] = {}
    for row in degraded:
        if row["level"] not in L4_LEVELS:
            continue
        if row["seed"] not in shared_seeds:
            continue
        preprocess = row["preprocess"]
        key = (row["architecture"], preprocess, row["seed"])
        if key not in clean_by_key:
            continue
        drops_by_pre.setdefault(preprocess, []).append(
            _drop(clean_by_key[key]["boundary_dice"], row["boundary_dice"])
        )
    return {preprocess: mean(values) for preprocess, values in drops_by_pre.items()}


def _read_summary(task: str, filename: str) -> list[dict[str, str]]:
    path = SUMMARY_ROOT / task / filename
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _drop(clean_value: str, degraded_value: str) -> float:
    clean = float(clean_value)
    degraded = float(degraded_value)
    return (clean - degraded) / clean * 100.0 if clean else 0.0


if __name__ == "__main__":
    main()
