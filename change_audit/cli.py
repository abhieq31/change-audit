"""Command-line interface for change-audit."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from rich.console import Console
from rich.table import Table

from change_audit.audit_checks import fit_pass_ranges, run_audit_checks
from change_audit.check import apply_threshold, calibrate_threshold, check_transitions
from change_audit.conditional import merge_conditional_rules, mine_conditional_rules
from change_audit.context import ContextBetaModel
from change_audit.deltas import compute_deltas
from change_audit.llm_note import attach_llm_notes
from change_audit.load import load_secom, select_active_sensors, summarize_secom
from change_audit.mine import mine_change_rules, reproduce_paper_patients
from change_audit.multi_antecedent import mine_multi_antecedent_rules
from change_audit.report import (
    format_audit_findings_json,
    format_audit_findings_markdown,
    format_violations_json,
    format_violations_markdown,
    print_audit_findings_table,
    print_violations_table,
)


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


def _cmd_reproduce_paper(args: argparse.Namespace) -> int:
    res = reproduce_paper_patients(
        patients_csv=args.patients_csv,
        theta=args.theta,
        chi=args.chi,
        max_rows=args.max_rows,
    )
    console = Console()
    console.print(
        f"CR-Miner on patients.csv ({res['rows_used']} rows, theta={res['theta']}, "
        f"chi={res['chi']}): {res['rule_count']} rules, "
        f"median tightness={res['median_tightness']:.3f}, "
        f"runtime={res['runtime_seconds']:.2f}s"
    )
    table = Table(title="Sample Rules (patients.csv)", show_header=True, header_style="bold")
    table.add_column("ID")
    table.add_column("Rule")
    table.add_column("Conf", justify="right")
    table.add_column("Supp", justify="right")
    table.add_column("Tight", justify="right")
    for r in res["rules"][:12]:
        table.add_row(
            r.rule_id,
            r.format_rule(),
            f"{r.confidence:.2f}",
            f"{r.support:.2f}",
            f"{r.tightness:.3f}",
        )
    console.print(table)
    return 0


def _cmd_mine(args: argparse.Namespace) -> int:
    df = load_secom(args.data_dir)
    n_train = int(args.train_frac * len(df))
    train_df = df.iloc[:n_train]
    sensors = select_active_sensors(train_df, max_cols=args.max_cols)
    dres = compute_deltas(train_df, sensors)
    mres = mine_change_rules(
        dres.deltas,
        sensors,
        theta=args.theta,
        chi=args.chi,
        verbose=args.verbose,
    )
    console = Console()
    console.print(
        f"SECOM train split ({len(train_df)} rows, {len(sensors)} sensors, "
        f"{dres.any_missing_pairs} pairs with any skipped delta, theta={args.theta}, "
        f"chi={args.chi}): {len(mres.rules)} rules, "
        f"median tightness={mres.median_tightness:.3f}, "
        f"wide (>0.9)={mres.pct_wide_rules:.1f}%, "
        f"runtime={mres.runtime_seconds:.2f}s"
    )
    shown_rules = mres.rules
    if args.conditional:
        cres = mine_conditional_rules(
            dres.deltas,
            sensors,
            mres.rules,
            theta=args.theta,
            chi=args.chi,
            include_pass_fail=args.include_pass_fail,
        )
        console.print(
            f"Conditional CRs: kept {len(cres.kept_rules)} "
            f"(tightened={cres.tightened_count}, new_pairs={cres.new_pair_count}, "
            f"median tightness reduction={cres.median_tightness_reduction:.3f}, "
            f"runtime={cres.runtime_seconds:.2f}s)"
        )
        shown_rules = cres.kept_rules or mres.rules
    if args.multi_antecedent:
        ma_res = mine_multi_antecedent_rules(
            dres.deltas,
            sensors,
            mres,
            theta=args.theta,
            chi=args.chi,
        )
        console.print(
            f"Multi-antecedent CRs: added {len(ma_res.added_rules)} "
            f"(pairs={ma_res.pairs_evaluated}, median tightness={ma_res.median_tightness:.3f}, "
            f"median gain={ma_res.median_tightness_gain:.3f}, "
            f"runtime={ma_res.runtime_seconds:.2f}s)"
        )
        if not args.conditional and ma_res.added_rules:
            shown_rules = ma_res.added_rules

    table = Table(title="Sample Mined Rules (SECOM train)", show_header=True, header_style="bold")
    table.add_column("ID")
    table.add_column("Rule")
    table.add_column("Conf", justify="right")
    table.add_column("Supp", justify="right")
    table.add_column("Tight", justify="right")
    for r in sorted(shown_rules, key=lambda x: x.tightness)[:15]:
        table.add_row(
            r.rule_id,
            r.format_rule(),
            f"{r.confidence:.2f}",
            f"{r.support:.2f}",
            f"{r.tightness:.3f}",
        )
    console.print(table)
    return 0


def _ensure_repo_root() -> None:
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)


def _cmd_simulate_audit(args: argparse.Namespace) -> int:
    _ensure_repo_root()
    from audit.simulate import simulate_audit_trail

    gt = simulate_audit_trail(
        data_dir=args.data_dir,
        db_path=args.db,
        ground_truth_path=args.ground_truth,
        seed=args.seed,
        include_suspicious=not args.benign_only,
    )
    n_susp = int((gt["is_suspicious"] == 1).sum())
    n_ben = int((gt["is_suspicious"] == 0).sum())
    Console().print(
        f"Simulated {len(gt)} audit events ({n_susp} suspicious, {n_ben} benign) "
        f"-> {args.db} and {args.ground_truth}"
    )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    _ensure_repo_root()
    from eval.split import time_split

    df = load_secom(args.data_dir)
    train_df, test_df = time_split(df, train_frac=args.train_frac)
    sensors = select_active_sensors(train_df, max_cols=args.max_cols)
    train_deltas = compute_deltas(train_df, sensors).deltas
    test_deltas = compute_deltas(test_df, sensors).deltas

    mining = mine_change_rules(train_deltas, sensors, theta=args.theta, chi=args.chi)
    rules = mining.rules
    if args.conditional:
        cres = mine_conditional_rules(
            train_deltas,
            sensors,
            rules,
            theta=args.theta,
            chi=args.chi,
            include_pass_fail=args.include_pass_fail,
        )
        rules = merge_conditional_rules(rules, cres.kept_rules)
    if args.multi_antecedent:
        ma_res = mine_multi_antecedent_rules(
            train_deltas,
            sensors,
            mining,
            theta=args.theta,
            chi=args.chi,
        )
        rules = [*rules, *ma_res.added_rules]

    train_ctx = None
    test_ctx = None
    if args.use_beta:
        beta_model = ContextBetaModel(sensors).fit(train_deltas)
        train_ctx = beta_model.score(train_deltas)
        test_ctx = beta_model.score(test_deltas, history_deltas=train_deltas)

    train_res = check_transitions(
        train_deltas, rules, context_scores=train_ctx, use_beta=args.use_beta
    )
    threshold = calibrate_threshold(train_res, quantile=0.95)
    test_res = check_transitions(
        test_deltas,
        rules,
        threshold=threshold,
        context_scores=test_ctx,
        use_beta=args.use_beta,
    )
    apply_threshold(test_res, threshold)
    if args.llm_note:
        flagged_vs = [
            max(r.violations, key=lambda v: (v.context_weight, abs(v.observed_rhs_delta)))
            for r in sorted(
                (r for r in test_res if r.flagged and r.violations),
                key=lambda r: (-r.score, r.transition_idx),
            )
        ]
        attach_llm_notes(flagged_vs, enabled=True, max_notes=args.max_rows)

    if args.format == "json":
        print(format_violations_json(test_res, max_rows=args.max_rows))
    elif args.format == "markdown":
        print(format_violations_markdown(test_res, max_rows=args.max_rows))
    else:
        n_flagged = sum(1 for r in test_res if r.flagged)
        Console().print(
            f"Checked {len(test_res)} test transitions against {len(rules)} rules "
            f"(theta={args.theta}, chi={args.chi}, train q95 threshold={threshold:.4f}): "
            f"{n_flagged} flagged."
        )
        print_violations_table(test_res, max_rows=args.max_rows)
    return 0


def _cmd_check_audit(args: argparse.Namespace) -> int:
    _ensure_repo_root()
    from audit.simulate import AUDIT_SENSORS
    from eval.split import time_split

    df = load_secom(args.data_dir)
    train_df, _ = time_split(df, train_frac=args.train_frac)
    sensors = list(AUDIT_SENSORS)
    train_deltas = compute_deltas(train_df, sensors).deltas
    mining = mine_change_rules(train_deltas, sensors, theta=args.theta, chi=args.chi)
    pass_ranges = fit_pass_ranges(train_df, sensors)

    res = run_audit_checks(
        args.db,
        mining.rules,
        pass_ranges,
        max_delay_hours=args.max_delay_hours,
        min_repeat_count=args.min_repeat_count,
    )
    findings = res["findings"]
    if args.llm_note:
        attach_llm_notes(findings, enabled=True, max_notes=args.max_rows)

    if args.format == "json":
        print(format_audit_findings_json(findings, max_rows=args.max_rows))
    elif args.format == "markdown":
        print(format_audit_findings_markdown(findings, max_rows=args.max_rows))
    else:
        es = res["event_summary"]
        n_audit = sum(1 for v in es.values() if v["flagged_audit"])
        n_cr = sum(1 for v in es.values() if v["flagged_cr"])
        n_comb = sum(1 for v in es.values() if v["flagged_combined"])
        Console().print(
            f"Checked {res['total_events']} audit events ({len(mining.rules)} CRs, "
            f"theta={args.theta}): {n_comb} events flagged "
            f"(audit={n_audit}, cr={n_cr}, findings={len(findings)})."
        )
        print_audit_findings_table(findings, max_rows=args.max_rows)
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    _ensure_repo_root()
    from eval.run_eval import run_evaluation

    out = run_evaluation(
        data_dir=args.data_dir,
        max_cols=args.max_cols,
        chi=args.chi,
        out_path=args.out,
        db_path=args.db,
        ground_truth_path=args.ground_truth,
        seed=args.seed,
    )
    Console().print(f"Wrote evaluation report to {out}.")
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

    p_repro = sub.add_parser(
        "reproduce-paper", help="Run vendored CR-Miner on the authors' patients.csv."
    )
    p_repro.add_argument(
        "--patients-csv", default="vendor/Change_Rules/datasets/patients.csv"
    )
    p_repro.add_argument("--theta", type=float, default=0.6)
    p_repro.add_argument("--chi", type=float, default=0.7)
    p_repro.add_argument("--max-rows", type=int, default=2000)
    p_repro.set_defaults(func=_cmd_reproduce_paper)

    p_mine = sub.add_parser("mine", help="Mine Change Rules on the SECOM training split.")
    p_mine.add_argument("--data-dir", default="data/raw")
    p_mine.add_argument("--train-frac", type=float, default=0.6)
    p_mine.add_argument("--max-cols", type=int, default=25)
    p_mine.add_argument("--theta", type=float, default=0.4)
    p_mine.add_argument("--chi", type=float, default=0.7)
    p_mine.add_argument("--conditional", action="store_true")
    p_mine.add_argument("--include-pass-fail", action="store_true")
    p_mine.add_argument("--multi-antecedent", action="store_true")
    p_mine.add_argument("--verbose", action="store_true")
    p_mine.set_defaults(func=_cmd_mine)

    p_sim = sub.add_parser(
        "simulate-audit", help="Build the SQLite SECOM audit trail and ground_truth.csv."
    )
    p_sim.add_argument("--data-dir", default="data/raw")
    p_sim.add_argument("--db", default="audit/secom_audit.db")
    p_sim.add_argument("--ground-truth", default="audit/ground_truth.csv")
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--benign-only", action="store_true")
    p_sim.set_defaults(func=_cmd_simulate_audit)

    p_check = sub.add_parser(
        "check", help="Check SECOM test-split transitions against train-mined CRs."
    )
    p_check.add_argument("--data-dir", default="data/raw")
    p_check.add_argument("--train-frac", type=float, default=0.6)
    p_check.add_argument("--max-cols", type=int, default=25)
    p_check.add_argument("--theta", type=float, default=0.4)
    p_check.add_argument("--chi", type=float, default=0.7)
    p_check.add_argument("--conditional", action="store_true")
    p_check.add_argument("--include-pass-fail", action="store_true")
    p_check.add_argument("--multi-antecedent", action="store_true")
    p_check.add_argument("--use-beta", action="store_true")
    p_check.add_argument(
        "--llm-note", action="store_true", help="Optional 1-line LLM note (off by default)"
    )
    p_check.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    p_check.add_argument("--max-rows", type=int, default=15)
    p_check.set_defaults(func=_cmd_check)

    p_ca = sub.add_parser(
        "check-audit", help="Run audit-trail checks and CR old->new checks on SQLite audit_log."
    )
    p_ca.add_argument("--db", default="audit/secom_audit.db")
    p_ca.add_argument("--data-dir", default="data/raw")
    p_ca.add_argument("--train-frac", type=float, default=0.6)
    p_ca.add_argument("--theta", type=float, default=0.4)
    p_ca.add_argument("--chi", type=float, default=0.7)
    p_ca.add_argument("--max-delay-hours", type=float, default=24.0)
    p_ca.add_argument("--min-repeat-count", type=int, default=3)
    p_ca.add_argument(
        "--llm-note", action="store_true", help="Optional 1-line LLM note (off by default)"
    )
    p_ca.add_argument("--format", choices=["table", "markdown", "json"], default="table")
    p_ca.add_argument("--max-rows", type=int, default=25)
    p_ca.set_defaults(func=_cmd_check_audit)

    p_eval = sub.add_parser("eval", help="Run full benchmark and write RESULTS.md.")
    p_eval.add_argument("--data-dir", default="data/raw")
    p_eval.add_argument("--max-cols", type=int, default=25)
    p_eval.add_argument("--chi", type=float, default=0.7)
    p_eval.add_argument("--out", default="eval/RESULTS.md")
    p_eval.add_argument("--db", default="audit/secom_audit.db")
    p_eval.add_argument("--ground-truth", default="audit/ground_truth.csv")
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.set_defaults(func=_cmd_eval)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
