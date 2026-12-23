-- Append-only audit-trail schema for SECOM manufacturing measurements.
-- Every UPDATE to a monitored sensor column on `measurements` is recorded
-- automatically in `audit_log` via AFTER UPDATE triggers reading `_audit_context`.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS measurements (
    id INTEGER PRIMARY KEY,
    ts TEXT NOT NULL,
    pass_fail INTEGER NOT NULL,
    s16 REAL,
    s67 REAL,
    s148 REAL,
    s163 REAL,
    s164 REAL,
    s165 REAL,
    s196 REAL,
    s197 REAL,
    s199 REAL,
    s205 REAL,
    s207 REAL,
    s298 REAL,
    s332 REAL,
    s333 REAL,
    s335 REAL,
    s339 REAL,
    s341 REAL,
    s343 REAL,
    s425 REAL,
    s477 REAL
);

CREATE TABLE IF NOT EXISTS _audit_context (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    changed_by TEXT NOT NULL,
    event_time TEXT NOT NULL,
    recorded_time TEXT NOT NULL,
    reason TEXT NOT NULL
);

INSERT OR IGNORE INTO _audit_context (singleton, changed_by, event_time, recorded_time, reason)
VALUES (1, 'system', '', '', 'initial');

CREATE TABLE IF NOT EXISTS audit_log (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_id INTEGER NOT NULL,
    "column" TEXT NOT NULL,
    old_value REAL,
    new_value REAL,
    changed_by TEXT NOT NULL,
    event_time TEXT NOT NULL,
    recorded_time TEXT NOT NULL,
    reason TEXT NOT NULL,
    FOREIGN KEY (record_id) REFERENCES measurements(id)
);

-- Enforce append-only semantics on audit_log.
CREATE TRIGGER IF NOT EXISTS audit_log_no_update
BEFORE UPDATE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS audit_log_no_delete
BEFORE DELETE ON audit_log
BEGIN
    SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is forbidden');
END;

-- Per-column AFTER UPDATE triggers on measurements.
CREATE TRIGGER IF NOT EXISTS trg_audit_s16
AFTER UPDATE OF s16 ON measurements
WHEN OLD.s16 IS NOT NEW.s16
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's16', OLD.s16, NEW.s16, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s67
AFTER UPDATE OF s67 ON measurements
WHEN OLD.s67 IS NOT NEW.s67
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's67', OLD.s67, NEW.s67, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s148
AFTER UPDATE OF s148 ON measurements
WHEN OLD.s148 IS NOT NEW.s148
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's148', OLD.s148, NEW.s148, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s163
AFTER UPDATE OF s163 ON measurements
WHEN OLD.s163 IS NOT NEW.s163
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's163', OLD.s163, NEW.s163, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s164
AFTER UPDATE OF s164 ON measurements
WHEN OLD.s164 IS NOT NEW.s164
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's164', OLD.s164, NEW.s164, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s165
AFTER UPDATE OF s165 ON measurements
WHEN OLD.s165 IS NOT NEW.s165
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's165', OLD.s165, NEW.s165, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s196
AFTER UPDATE OF s196 ON measurements
WHEN OLD.s196 IS NOT NEW.s196
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's196', OLD.s196, NEW.s196, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s197
AFTER UPDATE OF s197 ON measurements
WHEN OLD.s197 IS NOT NEW.s197
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's197', OLD.s197, NEW.s197, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s199
AFTER UPDATE OF s199 ON measurements
WHEN OLD.s199 IS NOT NEW.s199
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's199', OLD.s199, NEW.s199, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s205
AFTER UPDATE OF s205 ON measurements
WHEN OLD.s205 IS NOT NEW.s205
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's205', OLD.s205, NEW.s205, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s207
AFTER UPDATE OF s207 ON measurements
WHEN OLD.s207 IS NOT NEW.s207
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's207', OLD.s207, NEW.s207, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s298
AFTER UPDATE OF s298 ON measurements
WHEN OLD.s298 IS NOT NEW.s298
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's298', OLD.s298, NEW.s298, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s332
AFTER UPDATE OF s332 ON measurements
WHEN OLD.s332 IS NOT NEW.s332
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's332', OLD.s332, NEW.s332, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s333
AFTER UPDATE OF s333 ON measurements
WHEN OLD.s333 IS NOT NEW.s333
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's333', OLD.s333, NEW.s333, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s335
AFTER UPDATE OF s335 ON measurements
WHEN OLD.s335 IS NOT NEW.s335
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's335', OLD.s335, NEW.s335, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s339
AFTER UPDATE OF s339 ON measurements
WHEN OLD.s339 IS NOT NEW.s339
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's339', OLD.s339, NEW.s339, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s341
AFTER UPDATE OF s341 ON measurements
WHEN OLD.s341 IS NOT NEW.s341
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's341', OLD.s341, NEW.s341, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s343
AFTER UPDATE OF s343 ON measurements
WHEN OLD.s343 IS NOT NEW.s343
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's343', OLD.s343, NEW.s343, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s425
AFTER UPDATE OF s425 ON measurements
WHEN OLD.s425 IS NOT NEW.s425
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's425', OLD.s425, NEW.s425, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;

CREATE TRIGGER IF NOT EXISTS trg_audit_s477
AFTER UPDATE OF s477 ON measurements
WHEN OLD.s477 IS NOT NEW.s477
BEGIN
    INSERT INTO audit_log (record_id, "column", old_value, new_value, changed_by, event_time, recorded_time, reason)
    SELECT NEW.id, 's477', OLD.s477, NEW.s477, changed_by, event_time, recorded_time, reason
    FROM _audit_context WHERE singleton = 1;
END;
