"""Export real change-audit model outputs and audit-trail data for the static web app.

Generates ``site/public/change-audit/data.json`` so the browser UI runs directly on
authentic SECOM metrics, real mined rules, and all 180 SQLite audit-log events.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit.simulate import AUDIT_SENSORS, simulate_audit_trail
from change_audit.audit_checks import fit_pass_ranges, run_audit_checks
from change_audit.baselines import IsolationForestBaseline, MadZScoreBaseline
from change_audit.check import calibrate_threshold, check_transitions
from change_audit.conditional import merge_conditional_rules, mine_conditional_rules
from change_audit.context import ContextBetaModel
from change_audit.deltas import compute_deltas
from change_audit.load import load_secom, select_active_sensors, summarize_secom
from change_audit.mine import mine_change_rules, reproduce_paper_patients
from change_audit.multi_antecedent import mine_multi_antecedent_rules
from eval.inject_process import inject_process_anomalies
from eval.run_eval import THETAS, _select_working_theta, _transition_metrics
from eval.split import time_split


def _round_num(v: Any, digits: int = 4) -> Any:
    if isinstance(v, (np.floating, float)):
        f = float(v)
        if not np.isfinite(f):
            return None
        return round(f, digits)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return v


def _clean_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_obj(x) for x in obj]
    return _round_num(obj)


def build_site_data(
    data_dir: str | Path = "data/raw",
    db_path: str | Path = "audit/secom_audit.db",
    ground_truth_path: str | Path = "audit/ground_truth.csv",
    out_path: str | Path = "site/public/change-audit/data.json",
    max_cols: int = 25,
    chi: float = 0.7,
    seed: int = 42,
) -> Path:
    df = load_secom(data_dir)
    profile = summarize_secom(df)
    train_df, test_df = time_split(df, train_frac=0.6)
    sensors = select_active_sensors(train_df, max_cols=max_cols)

    train_dres = compute_deltas(train_df, sensors)
    train_deltas = train_dres.deltas

    # Paper reproduction on patients.csv
    patients_res = reproduce_paper_patients(theta=0.6, chi=0.7, max_rows=2000)
    patients_sample = [
        {
            "rule_id": r.rule_id,
            "rule": r.format_rule(),
            "confidence": r.confidence,
            "support": r.support,
            "tightness": r.tightness,
        }
        for r in patients_res["rules"][:8]
    ]

    # Process anomalies
    corrupted_test, truth_df = inject_process_anomalies(train_df, test_df, sensors, seed=seed)
    test_dres = compute_deltas(corrupted_test, sensors)
    test_deltas = test_dres.deltas
    truth_by_idx = dict(
        zip(truth_df["transition_idx"].astype(int), truth_df["injection_type"].astype(str))
    )
    inj_labels = [truth_by_idx.get(k, "normal") for k in range(len(test_deltas))]
    y_true = np.array([1 if lbl != "normal" else 0 for lbl in inj_labels], dtype=int)

    # Full theta sweep
    sweep_rows: list[dict[str, Any]] = []
    minings_by_theta: dict[float, Any] = {}
    for theta in THETAS:
        mres = mine_change_rules(train_deltas, sensors, theta=theta, chi=chi)
        minings_by_theta[theta] = mres
        tr_res = check_transitions(train_deltas, mres.rules)
        thr = calibrate_threshold(tr_res, quantile=0.95)
        te_res = check_transitions(test_deltas, mres.rules, threshold=thr)
        y_pred = np.array([1 if r.flagged else 0 for r in te_res], dtype=int)
        scores = np.array([r.score for r in te_res], dtype=float)
        metrics = _transition_metrics(y_true, y_pred, scores, inj_labels)
        sweep_rows.append(
            {
                "theta": theta,
                "rule_count": len(mres.rules),
                "median_tightness": mres.median_tightness,
                "pct_wide": mres.pct_wide_rules,
                "train_q95": thr,
                "mine_time": mres.runtime_seconds,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "pr_auc": metrics["pr_auc"],
                "fa_per_100": metrics["fa_per_100"],
                "per_type_recall": metrics["per_type_recall"],
            }
        )

    working_theta = _select_working_theta(sweep_rows)
    base_mining = minings_by_theta[working_theta]
    base_rules = base_mining.rules

    # Run all 6 process methods at working_theta
    tr_cr = check_transitions(train_deltas, base_rules)
    thr_cr = calibrate_threshold(tr_cr, 0.95)
    te_cr = check_transitions(test_deltas, base_rules, threshold=thr_cr)
    cr_scores = np.array([r.score for r in te_cr], dtype=float)
    cr_m = _transition_metrics(
        y_true, (cr_scores >= thr_cr).astype(int), cr_scores, inj_labels
    )

    # Also capture theta=0.5 CR scores (interesting comparison where train_q95 drops to 0)
    m05 = minings_by_theta[0.5]
    tr_cr05 = check_transitions(train_deltas, m05.rules)
    thr_cr05 = calibrate_threshold(tr_cr05, 0.95)
    te_cr05 = check_transitions(test_deltas, m05.rules, threshold=thr_cr05)

    cond_res = mine_conditional_rules(
        train_deltas, sensors, base_rules, theta=working_theta, chi=chi
    )
    cond_rules = merge_conditional_rules(base_rules, cond_res.kept_rules)
    tr_cond = check_transitions(train_deltas, cond_rules)
    thr_cond = calibrate_threshold(tr_cond, 0.95)
    te_cond = check_transitions(test_deltas, cond_rules, threshold=thr_cond)
    cond_scores = np.array([r.score for r in te_cond], dtype=float)
    cond_m = _transition_metrics(
        y_true, (cond_scores >= thr_cond).astype(int), cond_scores, inj_labels
    )

    multi_res = mine_multi_antecedent_rules(
        train_deltas, sensors, base_mining, theta=working_theta, chi=chi
    )
    multi_rules = [*base_rules, *multi_res.added_rules]
    tr_ma = check_transitions(train_deltas, multi_rules)
    thr_ma = calibrate_threshold(tr_ma, 0.95)
    te_ma = check_transitions(test_deltas, multi_rules, threshold=thr_ma)
    ma_scores = np.array([r.score for r in te_ma], dtype=float)
    ma_m = _transition_metrics(
        y_true, (ma_scores >= thr_ma).astype(int), ma_scores, inj_labels
    )

    beta_model = ContextBetaModel(sensors).fit(train_deltas)
    tr_ctx = beta_model.score(train_deltas)
    te_ctx = beta_model.score(test_deltas, history_deltas=train_deltas)
    tr_beta = check_transitions(train_deltas, base_rules, context_scores=tr_ctx, use_beta=True)
    thr_beta = calibrate_threshold(tr_beta, 0.95)
    te_beta = check_transitions(
        test_deltas, base_rules, threshold=thr_beta, context_scores=te_ctx, use_beta=True
    )
    beta_scores = np.array([r.score for r in te_beta], dtype=float)
    beta_m = _transition_metrics(
        y_true, (beta_scores >= thr_beta).astype(int), beta_scores, inj_labels
    )

    mad = MadZScoreBaseline(sensors, quantile=0.95).fit(train_deltas)
    mad_pred, mad_scores, mad_worst = mad.predict(test_deltas)
    mad_m = _transition_metrics(y_true, mad_pred.astype(int), mad_scores, inj_labels)

    iso = IsolationForestBaseline(sensors, n_estimators=200, quantile=0.95, random_state=seed).fit(
        train_deltas
    )
    iso_pred, iso_scores = iso.predict(test_deltas)
    iso_m = _transition_metrics(y_true, iso_pred.astype(int), iso_scores, inj_labels)

    methods = [
        {
            "key": "cr",
            "name": "CR (unconditional)",
            "rules": len(base_rules),
            "med_tightness": base_mining.median_tightness,
            "threshold": thr_cr,
            **cr_m,
        },
        {
            "key": "cond",
            "name": "Conditional CR",
            "rules": len(cond_rules),
            "added": len(cond_res.kept_rules),
            "med_tightness": float(np.median([r.tightness for r in cond_rules])),
            "threshold": thr_cond,
            **cond_m,
        },
        {
            "key": "multi",
            "name": "Multi-antecedent CR",
            "rules": len(multi_rules),
            "added": len(multi_res.added_rules),
            "med_tightness": float(np.median([r.tightness for r in multi_rules])),
            "threshold": thr_ma,
            **ma_m,
        },
        {
            "key": "beta",
            "name": "CR + beta",
            "rules": len(base_rules),
            "med_tightness": base_mining.median_tightness,
            "threshold": thr_beta,
            **beta_m,
        },
        {
            "key": "mad",
            "name": "MAD Z-score (Baseline)",
            "rules": None,
            "med_tightness": None,
            "threshold": mad.threshold,
            **mad_m,
        },
        {
            "key": "iso",
            "name": "IsolationForest (Baseline)",
            "rules": None,
            "med_tightness": None,
            "threshold": iso.threshold,
            **iso_m,
        },
    ]

    # Compact per-transition rows for interactive threshold exploration & evidence view
    transitions: list[dict[str, Any]] = []
    for k in range(len(test_deltas)):
        r_cr = te_cr[k]
        r_cr05 = te_cr05[k]
        r_beta = te_beta[k]
        top_v = None
        if r_cr.violations:
            v = max(r_cr.violations, key=lambda x: (x.context_weight, abs(x.observed_rhs_delta)))
            top_v = {
                "rule_id": v.rule_id,
                "rule": v.rule,
                "check_fired": v.check_fired,
                "rhs_attr": v.rhs_attr,
                "observed_rhs_delta": v.observed_rhs_delta,
                "expected_rhs_intervals": v.expected_rhs_intervals[:2],
                "context_weight": v.context_weight,
            }
        top_v05 = None
        if r_cr05.violations:
            v = max(r_cr05.violations, key=lambda x: (x.context_weight, abs(x.observed_rhs_delta)))
            top_v05 = {
                "rule_id": v.rule_id,
                "rule": v.rule,
                "rhs_attr": v.rhs_attr,
                "observed_rhs_delta": v.observed_rhs_delta,
                "expected_rhs_intervals": v.expected_rhs_intervals[:2],
            }
        transitions.append(
            {
                "idx": k,
                "prev_id": r_cr.prev_record_id,
                "curr_id": r_cr.curr_record_id,
                "ts": r_cr.ts[:16],
                "gap_h": r_cr.gap_hours,
                "label": inj_labels[k],
                "is_anom": int(y_true[k]),
                "cr_score": r_cr.score,
                "cr_viol": r_cr.n_violated,
                "cr_app": r_cr.n_applicable,
                "cr05_score": r_cr05.score,
                "cr05_viol": r_cr05.n_violated,
                "cr05_app": r_cr05.n_applicable,
                "beta_score": r_beta.score,
                "cond_score": float(cond_scores[k]),
                "mad_score": float(mad_scores[k]),
                "mad_sensor": mad_worst[k],
                "iso_score": float(iso_scores[k]),
                "top_v": top_v,
                "top_v05": top_v05,
            }
        )

    # Audit trail export (all 180 events + metadata for live threshold tuning in JS)
    db_file = Path(db_path)
    gt_file = Path(ground_truth_path)
    if not db_file.exists() or not gt_file.exists():
        audit_gt = simulate_audit_trail(
            data_dir=data_dir, db_path=db_file, ground_truth_path=gt_file, seed=seed
        )
    else:
        audit_gt = pd.read_csv(gt_file)

    audit_sensors = list(AUDIT_SENSORS)
    audit_train_deltas = compute_deltas(train_df, audit_sensors).deltas
    audit_mining = mine_change_rules(
        audit_train_deltas, audit_sensors, theta=working_theta, chi=chi
    )
    pass_ranges = fit_pass_ranges(train_df, audit_sensors)
    audit_out = run_audit_checks(db_file, audit_mining.rules, pass_ranges)
    es = audit_out["event_summary"]

    conn = sqlite3.connect(str(db_file))
    try:
        log_df = pd.read_sql_query(
            'SELECT event_id, record_id, "column", old_value, new_value, '
            "changed_by, event_time, recorded_time, reason "
            "FROM audit_log ORDER BY event_id",
            conn,
        )
        meas_df = pd.read_sql_query("SELECT * FROM measurements ORDER BY id", conn)
    finally:
        conn.close()

    meas_by_id = {int(r["id"]): r for r in meas_df.to_dict(orient="records")}
    gt_by_eid = {int(r["event_id"]): r for r in audit_gt.to_dict(orient="records")}

    # Precompute repeat counts per (record_id, column, changed_by)
    rep_counts: dict[tuple[int, str, str], int] = {}
    prev_et_by_rec: dict[int, pd.Timestamp] = {}
    for row in log_df.to_dict(orient="records"):
        key = (int(row["record_id"]), str(row["column"]), str(row["changed_by"]))
        rep_counts[key] = rep_counts.get(key, 0) + 1

    audit_events: list[dict[str, Any]] = []
    for row in log_df.to_dict(orient="records"):
        eid = int(row["event_id"])
        rec_id = int(row["record_id"])
        col = str(row["column"])
        user = str(row["changed_by"])
        old_v = float(row["old_value"])
        new_v = float(row["new_value"])
        reason = "" if row["reason"] is None else str(row["reason"])
        et = pd.to_datetime(row["event_time"])
        rt = pd.to_datetime(row["recorded_time"])
        meas = meas_by_id.get(rec_id, {})
        meas_ts = pd.to_datetime(meas["ts"]) if "ts" in meas else et
        pf = int(meas.get("pass_fail", -1))
        delay_h = (rt - et).total_seconds() / 3600.0
        before_meas_h = (meas_ts - et).total_seconds() / 3600.0
        prev_et = prev_et_by_rec.get(rec_id)
        backdated_prev = bool(prev_et is not None and et < prev_et)
        prev_et_by_rec[rec_id] = max(et, prev_et) if prev_et is not None else et

        pr = pass_ranges.get(col, {})
        lo = float(pr.get("low", 0.0))
        hi = float(pr.get("high", 0.0))
        old_dist = max(0.0, lo - old_v, old_v - hi)
        new_dist = max(0.0, lo - new_v, new_v - hi)
        moved_toward_pass = bool(pf == 1 and old_dist > 0.0 and new_dist <= 0.5 * old_dist)

        nbr_match_id = None
        for nid in (rec_id - 1, rec_id + 1):
            mrow = meas_by_id.get(nid)
            if mrow is not None and mrow.get(col) is not None and pd.notna(mrow.get(col)):
                nv = float(mrow[col])
                if abs(new_v - nv) <= 1e-9 and abs(old_v - nv) > 1e-9:
                    nbr_match_id = nid
                    break

        gt_info = gt_by_eid.get(eid, {})
        cr_findings = [
            f.to_dict() for f in es[eid]["findings"] if f.check_fired == "audit_cr_violation"
        ]
        audit_events.append(
            {
                "event_id": eid,
                "record_id": rec_id,
                "column": col,
                "old_value": old_v,
                "new_value": new_v,
                "delta": new_v - old_v,
                "changed_by": user,
                "event_time": str(row["event_time"]),
                "recorded_time": str(row["recorded_time"]),
                "measurement_ts": str(meas.get("ts", "")),
                "pass_fail": pf,
                "reason": reason,
                "delay_h": delay_h,
                "empty_reason": reason.strip() == "",
                "backdated": bool(before_meas_h > 0.0 or backdated_prev or delay_h < 0.0),
                "backdated_h": max(0.0, before_meas_h),
                "repeat_count": rep_counts[(rec_id, col, user)],
                "moved_toward_pass": moved_toward_pass,
                "pass_low": lo,
                "pass_high": hi,
                "neighbor_match_id": nbr_match_id,
                "cr_violation": cr_findings[0] if cr_findings else None,
                "injection_type": str(gt_info.get("injection_type", "unknown")),
                "is_suspicious": int(gt_info.get("is_suspicious", 0)),
            }
        )

    # Export tightest zero-LHS CR rules per audit sensor for live single-edit sandbox
    sandbox_rules: dict[str, list[dict[str, Any]]] = {s: [] for s in audit_sensors}
    for r in audit_mining.rules:
        if r.condition is None and all(lo <= 0.0 <= hi for lo, hi in r.lhs_intervals):
            if r.rhs_attr in sandbox_rules and len(sandbox_rules[r.rhs_attr]) < 3:
                sandbox_rules[r.rhs_attr].append(
                    {
                        "rule_id": r.rule_id,
                        "rule": r.format_rule(),
                        "lo": r.rhs_interval[0],
                        "hi": r.rhs_interval[1],
                        "tightness": r.tightness,
                        "confidence": r.confidence,
                    }
                )
    for s in sandbox_rules:
        sandbox_rules[s].sort(key=lambda x: x["tightness"])

    # Load hand-made 10-row fixture as raw CSV text for sandbox demo
    fixture_csv = Path("tests/fixtures/hand_made_10rows.csv").read_text(encoding="utf-8")

    payload = {
        "meta": {
            "repo_url": "https://github.com/abhieq31/change-audit",
            "paper_url": "https://arxiv.org/abs/2606.07860",
            "vendor_commit": "e505271",
            "seed": seed,
            "working_theta": working_theta,
            "chi": chi,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_pairs": train_dres.total_pairs,
            "test_pairs": test_dres.total_pairs,
            "train_skipped": train_dres.any_missing_pairs,
            "test_skipped": test_dres.any_missing_pairs,
            "n_sensors_selected": len(sensors),
            "n_positives": int(y_true.sum()),
            "n_transitions": int(len(y_true)),
            "cr05_threshold": thr_cr05,
        },
        "profile": profile,
        "patients": {
            "rows_used": patients_res["rows_used"],
            "rule_count": patients_res["rule_count"],
            "median_tightness": patients_res["median_tightness"],
            "runtime_seconds": patients_res["runtime_seconds"],
            "sample": patients_sample,
        },
        "theta_sweep": sweep_rows,
        "methods": methods,
        "extensions": {
            "conditional_buckets": cond_res.bucket_stats,
            "conditional_tightened": cond_res.tightened_count,
            "conditional_new_pairs": cond_res.new_pair_count,
            "conditional_med_reduction": cond_res.median_tightness_reduction,
            "multi_pairs_evaluated": multi_res.pairs_evaluated,
            "multi_added": len(multi_res.added_rules),
        },
        "pass_ranges": pass_ranges,
        "sandbox_rules": sandbox_rules,
        "audit_sensors": audit_sensors,
        "fixture_csv": fixture_csv,
        "audit_events": audit_events,
        "transitions": transitions,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_clean_obj(payload), separators=(",", ":")), encoding="utf-8")
    return out


if __name__ == "__main__":
    p = build_site_data()
    print(f"Wrote {p} ({p.stat().st_size / 1024:.1f} KB)")
