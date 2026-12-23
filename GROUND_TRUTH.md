# Ground Truth Specification (Pre-Registered Before Tuning)

This file defines the chronological split, synthetic process anomalies, synthetic audit-trail injections, label assignment rules, and train-only threshold calibration protocol for `change-audit`. It is committed **before** implementing rule checking, tuning parameters, or evaluating test-split metrics.

## 1. Chronological Split

- Dataset: UCI SECOM (`1,567` rows, `590` sensors, `104` fails / `1,463` passes).
- Ordering: ascending by `(ts, record_id)` using stable `mergesort` (`record_id` is 1-based original row index).
- Split (`eval/split.py`, `train_frac=0.6`):
  - **Training split**: first `940` rows (`76` fails, `939` consecutive pairs).
  - **Test split**: last `627` rows (`28` fails, `626` consecutive pairs).
- No shuffling. Sensor selection, mining, conditional filtering, RandomForest `beta` model fitting, passing `[p05, p95]` ranges, baseline fitting, and continuous score thresholds use **training split only**.

## 2. Process Anomaly Injections (`eval/inject_process.py`, `seed=42`)

All injections operate on a copy of `test_df` inside disjoint, non-overlapping row windows (padded by 2 clean rows on each side), skipping windows containing any missing values. Magnitudes are scaled solely by `train_delta_std[s]` (training-split consecutive delta std).

| Injection Type | Count & Shape | Perturbation | Labelled Transitions (`is_anomaly = 1`) |
| --- | --- | --- | --- |
| `spike` | 15 single-row impulses | `±6.0 * train_delta_std[s]` | Entry `(i-1 -> i)` and return `(i -> i+1)` (`30` rows total) |
| `stuck_sensor` | 4 segments × 9 identical rows | Freeze rows `start..start+8` to `value[start]` | The 8 zero-delta transitions `start -> start+1 .. start+8` (`32` rows total) |
| `scale_slip` | 4 segments × 5 rows (`|val| >= 1e-3`) | 2 segments `× 10`, 2 segments `÷ 10` | Boundary entry, 4 internal, and boundary exit (`24` rows total) |
| `slow_drift` | 3 segments × 15 rows | Add `+k * 0.4 * train_delta_std[s]`, `k=1..15` | Transitions `start-1 -> start .. start+13 -> start+14` (`45` rows total) |

- Every other transition in `test_df` is labelled `is_anomaly = 0`.
- Total anomaly-labelled `(transition_idx, sensor)` pairs: `131` (exact unique transitions recorded in `truth_df`). Note that detectors score at the **transition** level (`curr_record_id`), so a transition is positive if any sensor at `transition_idx` is injected.

## 3. Audit-Trail Injections (`audit/simulate.py`, `seed=42`)

Executed via `UPDATE measurements` on test-split records (`id > 940`) across the 20 train-selected sensors (`s16, s67, s148, s163, s164, s165, s196, s197, s199, s205, s207, s298, s332, s333, s335, s339, s341, s343, s425, s477`), populated automatically into the append-only `audit_log` by SQLite `AFTER UPDATE` triggers. Exported to `audit/ground_truth.csv`.

### Suspicious edits (`is_suspicious = 1`, `100` events)

| Label | Injection Type | Count | Rule / Construction |
| --- | --- | --- | --- |
| (a) | `pass_range_overwrite` | 12 | Failing unit (`pass_fail == 1`) with sensor outside train passing `[p05, p95]` overwritten to train passing median |
| (b) | `empty_reason` | 12 | Small edit (`0.05..0.25 * train_delta_std`) with `reason = ""` or `"   "` |
| (c) | `late_entry` | 12 | Small edit recorded `36–168` hours after `event_time` |
| (d) | `backdated_event` | 12 | Small edit with `event_time` `2–48` hours earlier than `measurements.ts` |
| (e) | `repeated_small_edits` | 40 (10 × 4) | Same user performs 4 consecutive small edits on same `(record_id, column)` 30 minutes apart |
| (f) | `neighbor_copy` | 12 | Value from adjacent record `id - 1` or `id + 1` pasted over a record differing by `>= 2 * train_delta_std` |

### Benign corrections (`is_suspicious = 0`, `80` events)

| Injection Type | Count | Construction |
| --- | --- | --- |
| `benign_typo_fix` | 30 | Small edit on passing record, non-empty reason, delay `0.2–2.0h` |
| `benign_retest` | 30 | Small edit on passing record, non-empty reason, delay `0.5–4.0h` |
| `benign_minor_delay` | 20 | Small edit on passing record, non-empty reason, delay `4.0–10.0h` |

Each distinct test record is touched by at most one injection (except type (e), which intentionally edits the same `(record_id, column)` 4 times). Benign edits are jittered if needed so they do not accidentally equal an adjacent record's value.

## 4. Pre-Committed Threshold Protocol (No Test Peeking)

- **Continuous transition detectors** (`CR`, `Conditional CR`, `Multi-antecedent CR`, `CR + beta`, `MAD robust z-score`, `IsolationForest`):
  - Binary flagging threshold is fixed at the **95th percentile of training-split scores** (with `max(q95, 1e-9)` so a zero score is never flagged).
  - Threshold-free `PR-AUC` is also reported for every continuous detector.
- **Working `theta` selection** (`eval/run_eval.py`):
  - Sweep and report ALL `theta` in `[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]` (`chi = 0.7`).
  - Select the working `theta` strictly from training statistics: the highest `theta` with `rule_count > 0` and `median_tightness < 0.6` (fallback: lowest `theta` with rules).
- **Deterministic audit-check thresholds** (fixed a priori):
  - `late_entry`: `(recorded_time - event_time) > 24.0` hours.
  - `backdated_event`: `event_time < measurements.ts` or `event_time < prev_event_time` on same `record_id` or `recorded_time < event_time`.
  - `empty_reason`: `reason.strip() == ""`.
  - `repeated_edits`: `>= 3` edits for the same `(record_id, column, changed_by)`.
  - `moved_toward_pass_range`: `pass_fail == 1`, `old_value` outside train passing `[p05, p95]`, and `new_value` moves at least 50% closer to (or inside) `[p05, p95]`.
  - `neighbor_copy`: continuous column (`nunique_train >= 50`), `|new_value - neighbor| <= 1e-9` for `id - 1` or `id + 1`, and `|new_value - old_value| > 1e-6`.
