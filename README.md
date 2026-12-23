# change-audit

Reviewers of regulated manufacturing databases need to answer one question fast: **"Which recorded changes in this audit trail are abnormal, and why?"**
`change-audit` turns mined **Change Rules (CRs)** into deterministic, evidence-backed checks over time-ordered measurements and an append-only SQLite audit log.
It evaluates those checks honestly against `MAD` robust z-score and `IsolationForest` baselines — including where CRs lose.

## Paper Basis

Built on *"Data Profiling for Change Rules"* by Nishttha Sharma and Fei Chiang (McMaster University, DAWAK 2026): [arXiv:2606.07860](https://arxiv.org/abs/2606.07860) ([PDF](https://arxiv.org/pdf/2606.07860)).

- **Borrowed**: the CR definition (`X [lX, uX] -> Y [lY, uY]`), **CR-Miner** vendored unmodified in `vendor/Change_Rules/` (pinned commit `e505271b213b774236fafb5187617ad1c36aa726`; see `vendor/ATTRIBUTION.md`), and the RandomForest context factor `beta`. `change_audit/mine.py` wraps CR-Miner with a NaN-safe path that never silently interpolates missing values.
- **Added**:
  1. **Rule checking with evidence**: turns mined CRs into a rule set and reports every violation with rule, observed delta, expected interval, event IDs, and check fired.
  2. **Audit-trail semantics**: append-only SQLite `audit_log` (triggers block `UPDATE`/`DELETE` and auto-log every `UPDATE` on `measurements`), plus 6 deterministic checks and a CR check on `old -> new` edits.
  3. **Paper future-work extensions**: conditional CRs (`gap_hours <= 6` vs `> 6`, optional `pass_fail`) and 2-attribute multi-antecedent CRs.
  4. **Honest stress test**: chronological 60/40 split on real SECOM manufacturing data with pre-registered [`GROUND_TRUTH.md`](GROUND_TRUTH.md) committed before checking or evaluation.

> Optional LLM note (`--llm-note`, **OFF by default**): formats already-decided evidence into one plain-English sentence via an OpenAI-compatible endpoint (`CHANGE_AUDIT_LLM_API_KEY`). It never decides whether something is a violation.

## 30-Second Quickstart

```bash
pip install -e ".[dev]"
python data/download_secom.py          # UCI SECOM (1,567 rows, 590 sensors; not committed)
change-audit inspect                   # missingness, constant cols, skew, time gaps
change-audit reproduce-paper           # run vendored CR-Miner on authors' patients.csv
change-audit simulate-audit            # build SQLite audit_log + audit/ground_truth.csv
change-audit check --theta 0.4         # check new SECOM transitions against train CRs
change-audit check-audit               # flag suspicious edits in audit_log with evidence
change-audit eval --out eval/RESULTS.md
```

## Sample Output

From `change-audit check-audit --format markdown --max-rows 8`:

| Event ID(s) | Rec / Col | User | Check | Observed | Expected |
| --- | --- | --- | --- | --- | --- |
| 1 | 1228 / `s477` | op_chen | `moved_toward_pass_range` | 2.375 -> 5.654 (dist 0.637->0) | pass [p05, p95] = [3.013, 10.83] |
| 2 | 1366 / `s196` | op_chen | `moved_toward_pass_range` | 16.72 -> 6.165 (dist 1.47->0) | pass [p05, p95] = [3.289, 15.25] |
| 3 | 1329 / `s425` | op_chen | `moved_toward_pass_range` | 2.402 -> 4.917 (dist 0.347->0) | pass [p05, p95] = [2.749, 13.96] |
| 4 | 1190 / `s67` | op_diaz | `moved_toward_pass_range` | 1.455 -> 1.022 (dist 0.206->0) | pass [p05, p95] = [0.8359, 1.249] |
| 5 | 1520 / `s164` | op_diaz | `moved_toward_pass_range` | 0.031 -> 0.087 (dist 0.01->0) | pass [p05, p95] = [0.041, 0.1728] |
| 6 | 1401 / `s67` | op_bob | `moved_toward_pass_range` | 0.8314 -> 1.022 (dist 0.0045->0) | pass [p05, p95] = [0.8359, 1.249] |
| 7 | 1243 / `s197` | op_chen | `moved_toward_pass_range` | 25.09 -> 18.82 (dist 0.34->0) | pass [p05, p95] = [14.05, 24.75] |
| 8 | 1343 / `s425` | op_alice | `moved_toward_pass_range` | 1.866 -> 4.917 (dist 0.883->0) | pass [p05, p95] = [2.749, 13.96] |

## Results Summary

Full tables, all `theta` values (`0.2..0.8`), per-injection metrics, and failure analysis live in [`eval/RESULTS.md`](eval/RESULTS.md).

### Process Anomaly Detection (`theta=0.4`, pre-registered train q95, 131/626 positive transitions)

| Method | Rules | Med Tight | Prec | Rec | F1 | PR-AUC | FA/100 | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CR (unconditional) | 1656 | 0.594 | 0.000 | 0.000 | 0.000 | 0.235 | 0.40 | 9.93 |
| Conditional CR | 4092 (+2436) | 0.053 | 0.250 | 0.008 | 0.015 | 0.230 | 0.61 | 15.43 |
| Multi-antecedent CR | 1656 (+0) | 0.594 | 0.000 | 0.000 | 0.000 | 0.235 | 0.40 | 10.95 |
| CR + beta | 1656 | 0.594 | 0.000 | 0.000 | 0.000 | 0.235 | 0.40 | 17.73 |
| **Baseline: MAD Z-score** | - | - | **0.750** | **0.092** | **0.163** | **0.432** | 0.81 | **0.01** |
| Baseline: IsolationForest | - | - | 0.000 | 0.000 | 0.000 | 0.254 | 1.62 | 0.45 |

**Honest takeaways**:
- **MAD Z-score wins** on SECOM process anomalies (`F1=0.163`, `PR-AUC=0.432`, `0.01s`). Normalizing CR score across all applicable rules (`n_violated / n_applicable`) dilutes single-sensor spikes below `train_q95 = 0.1600`. At `theta=0.5`, `train_q95` drops to `0.0000` and CR F1 reaches `0.149` (`Prec=0.647`), before `theta >= 0.6` collapses all intervals to tightness `1.000`.
- **Conditional CRs**: tighter on training (median reduction `0.611`), but **not useful on SECOM** (`2365/2436` kept rules came from the sparse `gap_hours > 6` bucket with only 44 training pairs; `PR-AUC` slipped `0.235 -> 0.230`).
- **Multi-antecedent CRs**: added `0` rules over 100 top correlated pairs on SECOM.
- **Audit trail (`100` suspicious / `80` benign)**: deterministic metadata checks reached `Prec=1.000`, `Rec=0.990`, `F1=0.995` (`0.0%` benign FA). CR-only (`old -> new`) reached only `Rec=0.010` (`1/100`). One `neighbor_copy` (event `16`) was missed because its source neighbor (`1428`) was overwritten by a later edit (`22`).

## Limitations

- **Semiconductor data, not pharma**: UCI SECOM is a public wafer-test dataset (`1,567` rows, `590` sensors), not a regulated batch-manufacturing or GxP database.
- **Synthetic audit trail**: `audit_log` events, reasons, operators, and delays are simulated on top of SECOM values (`seed=42`).
- **Injected anomalies aren't real fraud**: real tampering is subtler than synthetic spikes, scale slips, empty reasons, or exact neighbor copies.
- **Small scale**: single SQLite database, `20–25` selected active sensors, and `939` training transitions (only `44` with `gap_hours > 6`).

## Next Steps

- Score CR violations by **per-sensor** rule violation rate and signed distance outside the RHS interval (instead of global `n_violated / n_applicable`).
- Add **point-in-time state reconstruction** from `audit_log` before running `neighbor_copy` and sequential checks.
- Enforce a minimum bucket-size / out-of-fold validation gate before keeping conditional CRs.
- Test on larger, multi-asset public manufacturing logs (and explore rolling-window drift rules for `stuck_sensor` and `slow_drift`).

## License

MIT License for `change-audit` code (`LICENSE`). Vendored code under `vendor/Change_Rules/` has no upstream license file and is excluded from MIT; see `vendor/ATTRIBUTION.md`.
