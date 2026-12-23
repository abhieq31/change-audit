"""Command-line interface for change-audit."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from rich.console import Console
from rich.table import Table

from change_audit.load import load_secom, summarize_secom


def _cmd_inspect(args: argparse.Namespace) -> int:
    df = load_secom(args.data_dir)
    summary = summarize_secom(df)

    table = Table(title="SECOM Dataset Summary", show_header=True, header_style="bold")
    table.add_column("Metric")
    table.add_column("Value", justify="right")

    rows = [
        ("Rows (measurements)", str(summary["n_rows"])),
        ("Sensor columns", str(summary["n_sensors"])),
        ("Pass / Fail (-1 / 1)", f"{summary['n_pass']} / {summary['n_fail']}"),
        ("Missing cells", f"{summary['missing_cells']} ({summary['missing_pct']:.2f}%)"),
        ("Columns with any missing", str(summary["cols_with_missing"])),
        ("Columns >50% missing", str(summary["cols_over_50pct_missing"])),
        ("Constant columns (<=1 unique)", str(summary["constant_cols"])),
        ("Skewed columns (|skew| > 2)", str(summary["skewed_cols_abs_gt_2"])),
        ("Duplicate adjacent timestamps", str(summary["duplicate_timestamps"])),
        ("Time range", f"{summary['min_ts']} .. {summary['max_ts']}"),
        (
            "Gap hours (median / p90 / max)",
            f"{summary['gap_median_hours']:.3f} / {summary['gap_p90_hours']:.3f} / "
            f"{summary['gap_max_hours']:.2f}",
        ),
        (
            "Consecutive pairs (<=6h / >6h)",
            f"{summary['pairs_gap_le_6h']} / {summary['pairs_gap_gt_6h']}",
        ),
    ]
    for metric, val in rows:
        table.add_row(metric, val)

    Console().print(table)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="change-audit",
        description="Evidence-first audit-trail reviewer built on Change Rules.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Load SECOM and print a data-quality summary.")
    p_inspect.add_argument("--data-dir", default="data/raw", help="Path to SECOM directory")
    p_inspect.set_defaults(func=_cmd_inspect)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
