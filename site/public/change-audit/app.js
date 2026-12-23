(() => {
  "use strict";

  let DATA = null;

  const esc = (s) =>
    String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");

  const fmt = (n, d = 3) => (n == null || Number.isNaN(Number(n)) ? "-" : Number(n).toFixed(d));
  const fmtG = (n) => {
    if (n == null || Number.isNaN(Number(n))) return "-";
    const x = Number(n);
    if (x === 0) return "0";
    if (Math.abs(x) >= 1000 || Math.abs(x) < 0.001) return x.toExponential(2);
    return Number(x.toPrecision(4)).toString();
  };

  function setupTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `tab-${target}`);
        });
        window.scrollTo({ top: 0 });
      });
    });
  }

  function openDrawer(title, bodyHtml) {
    document.getElementById("drawer-title").textContent = title;
    document.getElementById("drawer-body").innerHTML = bodyHtml;
    document.getElementById("drawer-backdrop").classList.add("open");
  }

  function closeDrawer() {
    document.getElementById("drawer-backdrop").classList.remove("open");
  }

  function setupDrawer() {
    document.getElementById("drawer-close").addEventListener("click", closeDrawer);
    document.getElementById("drawer-backdrop").addEventListener("click", (e) => {
      if (e.target.id === "drawer-backdrop") closeDrawer();
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeDrawer();
    });
  }

  // ---------- TAB 1: OVERVIEW ----------
  function renderOverview() {
    const { meta, profile, theta_sweep, methods, extensions, patients } = DATA;
    const mad = methods.find((m) => m.key === "mad");
    const cr = methods.find((m) => m.key === "cr");

    document.getElementById("honest-banner").innerHTML =
      `<strong>Honest takeaway:</strong> On SECOM process anomalies (pre-registered train q95), ` +
      `<strong>MAD Z-score beat Change Rules</strong> (F1 <code>${fmt(mad.f1)}</code> vs <code>${fmt(cr.f1)}</code>; ` +
      `PR-AUC <code>${fmt(mad.pr_auc)}</code> vs <code>${fmt(cr.pr_auc)}</code>). ` +
      `On the simulated SQLite audit trail, deterministic metadata checks hit <strong>F1 0.995</strong> (99/100 suspicious, 0% benign false alarms), while CR-only (<code>old&rarr;new</code>) caught 1/100.`;

    const kpis = [
      {
        label: "SECOM Dataset",
        value: `${profile.n_rows}`,
        note: `${profile.n_sensors} sensors · ${profile.missing_pct.toFixed(2)}% missing · ${profile.n_fail} fails`,
      },
      {
        label: "Active Audit Log",
        value: `${DATA.audit_events.length}`,
        note: "SQLite trigger-enforced append-only events (100 suspicious / 80 benign)",
      },
      {
        label: "Test Transitions",
        value: `${meta.n_positives}/${meta.n_transitions}`,
        note: `Injected anomalies across 4 types · ${meta.test_skipped} skipped NaN pairs`,
      },
      {
        label: "Best Process PR-AUC",
        value: fmt(mad.pr_auc),
        note: `MAD Z-score (0.01s) vs CR ${fmt(cr.pr_auc)} at θ=${meta.working_theta}`,
      },
    ];
    document.getElementById("kpi-strip").innerHTML = kpis
      .map(
        (k) => `
      <div class="card">
        <div class="kpi-label">${esc(k.label)}</div>
        <div class="kpi-value">${esc(k.value)}</div>
        <div class="kpi-note">${esc(k.note)}</div>
      </div>`
      )
      .join("");

    renderThetaChart(theta_sweep);
    renderMethodChart(methods);

    document.getElementById("methods-table").innerHTML = `
      <table>
        <thead>
          <tr>
            <th>Method</th>
            <th class="num">Rules</th>
            <th class="num">Med Tight</th>
            <th class="num">Prec</th>
            <th class="num">Rec</th>
            <th class="num">F1</th>
            <th class="num">PR-AUC</th>
            <th class="num">FA/100</th>
            <th class="num">spike</th>
            <th class="num">stuck</th>
            <th class="num">scale</th>
            <th class="num">drift</th>
          </tr>
        </thead>
        <tbody>
          ${methods
            .map((m) => {
              const pt = m.per_type_recall || {};
              const ruleStr =
                m.rules == null ? "-" : m.added != null ? `${m.rules} (+${m.added})` : `${m.rules}`;
              const winner = m.key === "mad";
              return `<tr${winner ? ' style="background:var(--accent-soft);"' : ""}>
                <td><strong>${esc(m.name)}</strong></td>
                <td class="num">${esc(ruleStr)}</td>
                <td class="num">${m.med_tightness == null ? "-" : fmt(m.med_tightness)}</td>
                <td class="num">${fmt(m.precision)}</td>
                <td class="num">${fmt(m.recall)}</td>
                <td class="num"><strong>${fmt(m.f1)}</strong></td>
                <td class="num"><strong>${fmt(m.pr_auc)}</strong></td>
                <td class="num">${fmt(m.fa_per_100, 2)}</td>
                <td class="num">${fmt(pt.spike, 2)}</td>
                <td class="num">${fmt(pt.stuck_sensor, 2)}</td>
                <td class="num">${fmt(pt.scale_slip, 2)}</td>
                <td class="num">${fmt(pt.slow_drift, 2)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    document.getElementById("theta-table").innerHTML = `
      <table>
        <thead>
          <tr>
            <th class="num">&theta;</th>
            <th class="num">Rules</th>
            <th class="num">Med Tight</th>
            <th class="num">Wide (&gt;0.9)</th>
            <th class="num">Train q95</th>
            <th class="num">Prec</th>
            <th class="num">Rec</th>
            <th class="num">F1</th>
            <th class="num">PR-AUC</th>
            <th class="num">FA/100</th>
          </tr>
        </thead>
        <tbody>
          ${theta_sweep
            .map((r) => {
              const sel = Math.abs(r.theta - meta.working_theta) < 1e-6;
              return `<tr${sel ? ' style="background:var(--accent-soft);"' : ""}>
                <td class="num"><strong>${fmt(r.theta, 1)}</strong>${sel ? ' <span class="badge badge-accent">selected</span>' : ""}</td>
                <td class="num">${r.rule_count}</td>
                <td class="num">${fmt(r.median_tightness)}</td>
                <td class="num">${fmt(r.pct_wide, 1)}%</td>
                <td class="num">${fmt(r.train_q95, 4)}</td>
                <td class="num">${fmt(r.precision)}</td>
                <td class="num">${fmt(r.recall)}</td>
                <td class="num">${fmt(r.f1)}</td>
                <td class="num">${fmt(r.pr_auc)}</td>
                <td class="num">${fmt(r.fa_per_100, 2)}</td>
              </tr>`;
            })
            .join("")}
        </tbody>
      </table>`;

    const shortB = extensions.conditional_buckets["gap_hours <= 6"] || {};
    const longB = extensions.conditional_buckets["gap_hours > 6"] || {};
    document.getElementById("extensions-summary").innerHTML = `
      <div style="margin-bottom:12px;">
        <h3>Conditional CRs <span class="badge badge-warn">Tighter, not useful on SECOM</span></h3>
        <p class="muted" style="margin:4px 0;">
          Kept <strong>${extensions.conditional_tightened}</strong> tightened rules (median tightness reduction <code>${fmt(extensions.conditional_med_reduction)}</code>),
          but <strong>${longB.kept_rules ?? 0}</strong> came from the sparse <code>gap_hours &gt; 6</code> bucket (only <strong>${longB.rows ?? 0}</strong> training pairs, median tightness <code>${fmt(longB.median_tightness)}</code>).
          Short-gap <code>&le; 6h</code> (${shortB.rows ?? 0} pairs) kept ${shortB.kept_rules ?? 0} rules.
        </p>
      </div>
      <div>
        <h3>Multi-antecedent CRs (2-attr) <span class="badge badge-neutral">0 rules added</span></h3>
        <p class="muted" style="margin:4px 0;">
          Evaluated top <strong>${extensions.multi_pairs_evaluated}</strong> correlated sensor pairs;
          <strong>${extensions.multi_added}</strong> rules beat both single-antecedent CRs by the <code>0.02</code> tightness margin on SECOM.
        </p>
      </div>
      <div style="margin-top:12px;">
        <h3>Audit-Trail CR-only vs Metadata</h3>
        <p class="muted" style="margin:4px 0;">
          CR-only (<code>old&rarr;new</code>) caught <code>1/100</code> suspicious edits (small/metadata edits do not break delta intervals).
          One <code>neighbor_copy</code> (event <code>16</code>) was missed because its source neighbor (<code>1428</code>) was later overwritten by event <code>22</code>.
        </p>
      </div>`;

    document.getElementById("patients-table").innerHTML = `
      <table>
        <thead>
          <tr><th>Rule</th><th class="num">Conf</th><th class="num">Supp</th><th class="num">Tight</th></tr>
        </thead>
        <tbody>
          ${patients.sample
            .slice(0, 6)
            .map(
              (r) => `<tr>
                <td class="mono">${esc(r.rule)}</td>
                <td class="num">${fmt(r.confidence, 2)}</td>
                <td class="num">${fmt(r.support, 2)}</td>
                <td class="num">${fmt(r.tightness)}</td>
              </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  function renderThetaChart(rows) {
    const W = 520, H = 220, padL = 40, padR = 16, padT = 16, padB = 30;
    const iw = W - padL - padR, ih = H - padT - padB;
    const xPos = (i) => padL + (i / (rows.length - 1)) * iw;
    const yPos = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * ih;
    const line = (key, color) => {
      const d = rows.map((r, i) => `${i === 0 ? "M" : "L"}${xPos(i).toFixed(1)},${yPos(r[key]).toFixed(1)}`).join(" ");
      const pts = rows
        .map(
          (r, i) =>
            `<circle cx="${xPos(i).toFixed(1)}" cy="${yPos(r[key]).toFixed(1)}" r="3.5" fill="${color}"><title>θ=${r.theta.toFixed(1)} ${key}: ${r[key].toFixed(3)}</title></circle>`
        )
        .join("");
      return `<path d="${d}" fill="none" stroke="${color}" stroke-width="2.2" />${pts}`;
    };
    const grid = [0, 0.25, 0.5, 0.75, 1]
      .map(
        (v) =>
          `<line x1="${padL}" y1="${yPos(v)}" x2="${W - padR}" y2="${yPos(v)}" stroke="#e5e7eb" stroke-dasharray="2,2" />` +
          `<text x="${padL - 6}" y="${yPos(v) + 4}" text-anchor="end" font-size="10.5" fill="#64748b">${v.toFixed(2)}</text>`
      )
      .join("");
    const xLabels = rows
      .map(
        (r, i) =>
          `<text x="${xPos(i)}" y="${H - 8}" text-anchor="middle" font-size="11" fill="#475569">${r.theta.toFixed(1)}</text>`
      )
      .join("");

    document.getElementById("theta-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px; display:block;">
        ${grid}
        ${line("median_tightness", "#0f766e")}
        ${line("pr_auc", "#b91c1c")}
        ${line("f1", "#b45309")}
        ${xLabels}
      </svg>`;
  }

  function renderMethodChart(methods) {
    const W = 520, H = 220, padL = 165, padR = 46, padT = 10, padB = 22;
    const iw = W - padL - padR;
    const rowH = (H - padT - padB) / methods.length;
    const bars = methods
      .map((m, i) => {
        const y = padT + i * rowH;
        const wPr = Math.max(0, Math.min(1, m.pr_auc)) * iw;
        const wF1 = Math.max(0, Math.min(1, m.f1)) * iw;
        const shortName = m.name.replace(" (Baseline)", "*").replace(" (unconditional)", "");
        return `
          <text x="${padL - 8}" y="${y + rowH * 0.55}" text-anchor="end" font-size="11" fill="#334155">${esc(shortName)}</text>
          <rect x="${padL}" y="${y + 4}" width="${wPr.toFixed(1)}" height="9" rx="2" fill="#0f766e"><title>${esc(m.name)} PR-AUC: ${fmt(m.pr_auc)}</title></rect>
          <text x="${(padL + wPr + 4).toFixed(1)}" y="${y + 12}" font-size="9.5" fill="#0f766e">${fmt(m.pr_auc)}</text>
          <rect x="${padL}" y="${y + 15}" width="${wF1.toFixed(1)}" height="9" rx="2" fill="#0f172a"><title>${esc(m.name)} F1: ${fmt(m.f1)}</title></rect>
          <text x="${(padL + wF1 + 4).toFixed(1)}" y="${y + 23}" font-size="9.5" fill="#0f172a">${fmt(m.f1)}</text>`;
      })
      .join("");
    document.getElementById("method-chart").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="max-width:${W}px; display:block;">
        ${bars}
        <text x="${padL}" y="${H - 4}" font-size="10" fill="#64748b">0.0</text>
        <text x="${padL + iw / 2}" y="${H - 4}" text-anchor="middle" font-size="10" fill="#64748b">0.5</text>
        <text x="${padL + iw}" y="${H - 4}" text-anchor="end" font-size="10" fill="#64748b">1.0</text>
      </svg>`;
  }

  // ---------- TAB 2: AUDIT-TRAIL REVIEWER ----------
  function evaluateAuditEvent(ev, maxDelay, minRepeat, includeCr) {
    const checks = [];
    if (ev.empty_reason) checks.push("empty_reason");
    if (ev.delay_h > maxDelay) checks.push("late_entry");
    if (ev.backdated) checks.push("backdated_event");
    if (ev.repeat_count >= minRepeat) checks.push("repeated_edits");
    if (ev.moved_toward_pass) checks.push("moved_toward_pass_range");
    if (ev.neighbor_match_id != null) checks.push("neighbor_copy");
    if (includeCr && ev.cr_violation) checks.push("audit_cr_violation");
    return checks;
  }

  function setupAuditTab() {
    const users = Array.from(new Set(DATA.audit_events.map((e) => e.changed_by))).sort();
    const userSel = document.getElementById("audit-user-filter");
    users.forEach((u) => {
      const opt = document.createElement("option");
      opt.value = u;
      opt.textContent = u;
      userSel.appendChild(opt);
    });

    const rerun = () => renderAuditTab();
    ["audit-delay", "audit-repeat", "audit-include-cr", "audit-check-filter", "audit-user-filter"].forEach(
      (id) => document.getElementById(id).addEventListener("input", rerun)
    );
    renderAuditTab();
  }

  function renderAuditTab() {
    const maxDelay = Number(document.getElementById("audit-delay").value);
    const minRepeat = Number(document.getElementById("audit-repeat").value);
    const includeCr = document.getElementById("audit-include-cr").checked;
    const checkFilter = document.getElementById("audit-check-filter").value;
    const userFilter = document.getElementById("audit-user-filter").value;

    document.getElementById("audit-delay-val").textContent = String(maxDelay);
    document.getElementById("audit-repeat-val").textContent = String(minRepeat);

    let tp = 0, fp = 0, fn = 0, tn = 0;
    const enriched = DATA.audit_events.map((ev) => {
      const checks = evaluateAuditEvent(ev, maxDelay, minRepeat, includeCr);
      const flagged = checks.length > 0;
      if (ev.is_suspicious === 1 && flagged) tp++;
      else if (ev.is_suspicious === 0 && flagged) fp++;
      else if (ev.is_suspicious === 1 && !flagged) fn++;
      else tn++;
      return { ev, checks, flagged };
    });

    const prec = tp + fp ? tp / (tp + fp) : 0;
    const rec = tp + fn ? tp / (tp + fn) : 0;
    const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
    const benignFa = fp + tn ? (100 * fp) / (fp + tn) : 0;

    document.getElementById("audit-metrics").innerHTML = [
      ["Precision", fmt(prec)],
      ["Recall", fmt(rec)],
      ["F1", fmt(f1)],
      ["TP / FP / FN / TN", `${tp} / ${fp} / ${fn} / ${tn}`],
      ["Benign FA", `${fmt(benignFa, 1)}%`],
    ]
      .map(([k, v]) => `<div class="metric-pill">${esc(k)}:<strong>${esc(v)}</strong></div>`)
      .join("");

    const filtered = enriched.filter(({ ev, checks, flagged }) => {
      if (userFilter !== "all" && ev.changed_by !== userFilter) return false;
      if (checkFilter === "flagged") return flagged;
      if (checkFilter === "missed") return ev.is_suspicious === 1 && !flagged;
      if (checkFilter === "fp") return ev.is_suspicious === 0 && flagged;
      if (checkFilter !== "all") return checks.includes(checkFilter);
      return true;
    });

    const tbody = document.querySelector("#audit-table tbody");
    tbody.innerHTML = filtered
      .map(({ ev, checks, flagged }) => {
        const badges = checks.length
          ? checks.map((c) => `<span class="badge badge-danger">${esc(c)}</span>`).join("")
          : `<span class="badge badge-ok">clean</span>`;
        const gtBadge = ev.is_suspicious
          ? `<span class="badge badge-warn">${esc(ev.injection_type)}</span>`
          : `<span class="badge badge-neutral">${esc(ev.injection_type)}</span>`;
        return `<tr class="clickable${flagged ? " row-flagged" : ""}" data-eid="${ev.event_id}">
          <td class="num">#${ev.event_id}</td>
          <td class="mono">${ev.record_id} / ${esc(ev.column)}</td>
          <td>${esc(ev.changed_by)}</td>
          <td>${badges}</td>
          <td class="mono">${fmtG(ev.old_value)} &rarr; ${fmtG(ev.new_value)}</td>
          <td class="num">${fmt(ev.delay_h, 1)}h</td>
          <td>${gtBadge}</td>
        </tr>`;
      })
      .join("");

    tbody.querySelectorAll("tr").forEach((tr) => {
      tr.addEventListener("click", () => {
        const eid = Number(tr.dataset.eid);
        const item = enriched.find((x) => x.ev.event_id === eid);
        if (!item) return;
        const { ev, checks } = item;
        const crBlock = ev.cr_violation
          ? `<div class="finding-item" style="margin-top:10px;">
               <strong>audit_cr_violation</strong><br/>
               Rule: <code>${esc(ev.cr_violation.rule)}</code><br/>
               Observed: <code>${esc(ev.cr_violation.observed)}</code><br/>
               Expected: <code>${esc(ev.cr_violation.expected)}</code>
             </div>`
          : "";
        openDrawer(
          `Audit Event #${ev.event_id} (${ev.column} on record ${ev.record_id})`,
          `<dl class="kv-grid">
            <dt>Checks Fired</dt><dd>${checks.length ? checks.map((c) => `<span class="badge badge-danger">${esc(c)}</span>`).join(" ") : '<span class="badge badge-ok">none</span>'}</dd>
            <dt>Ground Truth</dt><dd>${esc(ev.injection_type)} (suspicious=${ev.is_suspicious})</dd>
            <dt>Operator</dt><dd>${esc(ev.changed_by)}</dd>
            <dt>Old &rarr; New</dt><dd>${fmtG(ev.old_value)} &rarr; ${fmtG(ev.new_value)} (&Delta;=${fmtG(ev.delta)})</dd>
            <dt>Unit Status</dt><dd>${ev.pass_fail === 1 ? "Fail (1)" : "Pass (-1)"}</dd>
            <dt>Pass [p05, p95]</dt><dd>[${fmtG(ev.pass_low)}, ${fmtG(ev.pass_high)}]</dd>
            <dt>Measurement ts</dt><dd>${esc(ev.measurement_ts)}</dd>
            <dt>Event time</dt><dd>${esc(ev.event_time)}</dd>
            <dt>Recorded time</dt><dd>${esc(ev.recorded_time)} (${fmt(ev.delay_h, 1)}h delay)</dd>
            <dt>Reason</dt><dd>${ev.reason.trim() === "" ? "<em>(empty)</em>" : esc(ev.reason)}</dd>
            <dt>Repeat count</dt><dd>${ev.repeat_count} edits by ${esc(ev.changed_by)}</dd>
            <dt>Neighbor match</dt><dd>${ev.neighbor_match_id == null ? "none" : `== record ${ev.neighbor_match_id}`}</dd>
          </dl>${crBlock}`
        );
      });
    });
  }

  // ---------- TAB 3: PROCESS VIOLATIONS ----------
  function methodMeta(key) {
    if (key === "cr05") {
      return { field: "cr05_score", max: 1, step: 0.001, defaultThr: DATA.meta.cr05_threshold };
    }
    const m = DATA.methods.find((x) => x.key === key);
    const maxScore = Math.max(...DATA.transitions.map((t) => t[`${key}_score`] || 0), 1);
    return {
      field: `${key}_score`,
      max: key === "mad" ? Math.ceil(maxScore) : key === "iso" ? 0.8 : 1,
      step: key === "mad" ? 0.1 : 0.001,
      defaultThr: m ? m.threshold : 0.16,
    };
  }

  function setupProcessTab() {
    const methodSel = document.getElementById("proc-method");
    const thrSlider = document.getElementById("proc-thr");
    const syncSlider = () => {
      const mm = methodMeta(methodSel.value);
      thrSlider.min = "0";
      thrSlider.max = String(mm.max);
      thrSlider.step = String(mm.step);
      thrSlider.value = String(mm.defaultThr);
      renderProcessTab();
    };
    methodSel.addEventListener("change", syncSlider);
    thrSlider.addEventListener("input", renderProcessTab);
    document.getElementById("proc-label-filter").addEventListener("change", renderProcessTab);
    document.getElementById("proc-reset-q95").addEventListener("click", syncSlider);
    syncSlider();
  }

  function renderProcessTab() {
    const key = document.getElementById("proc-method").value;
    const mm = methodMeta(key);
    const thr = Number(document.getElementById("proc-thr").value);
    const lblFilter = document.getElementById("proc-label-filter").value;
    document.getElementById("proc-thr-val").textContent = key === "mad" ? fmt(thr, 2) : fmt(thr, 4);

    let tp = 0, fp = 0, fn = 0, tn = 0;
    const rows = DATA.transitions.map((t) => {
      const score = Number(t[mm.field] || 0);
      const flagged = key === "cr05" || key === "cr" || key === "cond" || key === "beta"
        ? score >= thr && score > 0
        : score >= thr;
      if (t.is_anom === 1 && flagged) tp++;
      else if (t.is_anom === 0 && flagged) fp++;
      else if (t.is_anom === 1 && !flagged) fn++;
      else tn++;
      return { t, score, flagged };
    });

    const prec = tp + fp ? tp / (tp + fp) : 0;
    const rec = tp + fn ? tp / (tp + fn) : 0;
    const f1 = prec + rec ? (2 * prec * rec) / (prec + rec) : 0;
    const fa100 = fp + tn ? (100 * fp) / (fp + tn) : 0;

    document.getElementById("proc-metrics").innerHTML = [
      ["Precision", fmt(prec)],
      ["Recall", fmt(rec)],
      ["F1", fmt(f1)],
      ["FA / 100", fmt(fa100, 2)],
      ["TP / FP / FN", `${tp} / ${fp} / ${fn}`],
    ]
      .map(([k, v]) => `<div class="metric-pill">${esc(k)}:<strong>${esc(v)}</strong></div>`)
      .join("");

    const filtered = rows
      .filter(({ t, flagged }) => {
        if (lblFilter === "flagged") return flagged;
        if (lblFilter !== "all") return t.label === lblFilter;
        return true;
      })
      .sort((a, b) => b.score - a.score);

    const shown = filtered.slice(0, 80);
    document.querySelector("#proc-table tbody").innerHTML = shown
      .map(({ t, score, flagged }) => {
        let evidence = "-";
        if (key === "mad") {
          evidence = t.mad_sensor ? `worst sensor: <code>${esc(t.mad_sensor)}</code>` : "-";
        } else if (key === "cr05" && t.top_v05) {
          evidence = `<code>${esc(t.top_v05.rule)}</code> (obs <code>${fmtG(t.top_v05.observed_rhs_delta)}</code>)`;
        } else if (t.top_v) {
          evidence = `<code>${esc(t.top_v.rule)}</code> (obs <code>${fmtG(t.top_v.observed_rhs_delta)}</code>)`;
        }
        const lblBadge =
          t.label === "normal"
            ? `<span class="badge badge-neutral">normal</span>`
            : `<span class="badge badge-warn">${esc(t.label)}</span>`;
        const stBadge = flagged
          ? `<span class="badge badge-danger">flagged</span>`
          : `<span class="badge badge-ok">ok</span>`;
        return `<tr class="${flagged ? "row-flagged" : ""}">
          <td class="mono">${t.prev_id}&rarr;${t.curr_id}</td>
          <td class="mono">${esc(t.ts)}</td>
          <td class="num">${fmt(t.gap_h, 2)}</td>
          <td>${lblBadge}</td>
          <td class="num">${key === "mad" ? fmt(score, 2) : fmt(score, 4)}</td>
          <td>${stBadge}</td>
          <td>${evidence}</td>
        </tr>`;
      })
      .join("");

    document.getElementById("proc-count-note").textContent =
      `Showing top ${shown.length} of ${filtered.length} matching transitions sorted by score.`;
  }

  // ---------- TAB 4: LIVE SANDBOX ----------
  function setupSandboxTab() {
    const sel = document.getElementById("sb-sensor");
    DATA.audit_sensors.forEach((s) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      sel.appendChild(opt);
    });
    sel.value = "s477";

    const inputs = [
      "sb-sensor",
      "sb-old",
      "sb-new",
      "sb-pf",
      "sb-delay",
      "sb-before",
      "sb-repeat",
      "sb-nbr",
      "sb-reason",
    ];
    inputs.forEach((id) => document.getElementById(id).addEventListener("input", runSingleEditCheck));

    document.querySelectorAll("[data-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const s = sel.value;
        const pr = DATA.pass_ranges[s] || { low: 3, high: 10, median: 5.5 };
        const p = btn.dataset.preset;
        document.getElementById("sb-pf").value = "-1";
        document.getElementById("sb-delay").value = "1.0";
        document.getElementById("sb-before").value = "0";
        document.getElementById("sb-repeat").value = "1";
        document.getElementById("sb-nbr").value = "";
        document.getElementById("sb-reason").value = "Typo correction verified against tool log";
        document.getElementById("sb-old").value = String(Number(pr.median.toFixed(4)));
        document.getElementById("sb-new").value = String(Number((pr.median * 1.02).toFixed(4)));
        if (p === "pass") {
          document.getElementById("sb-pf").value = "1";
          document.getElementById("sb-old").value = String(Number((pr.low * 0.7).toFixed(4)));
          document.getElementById("sb-new").value = String(Number(pr.median.toFixed(4)));
          document.getElementById("sb-reason").value = "Adjusted reading after secondary review";
        } else if (p === "empty") {
          document.getElementById("sb-reason").value = "   ";
        } else if (p === "late") {
          document.getElementById("sb-delay").value = "72";
          document.getElementById("sb-reason").value = "Deferred entry from paper worksheet";
        } else if (p === "backdated") {
          document.getElementById("sb-before").value = "18";
          document.getElementById("sb-reason").value = "Updated timestamped reading";
        } else if (p === "copy") {
          const fakeNbr = Number((pr.high * 1.4).toFixed(4));
          document.getElementById("sb-new").value = String(fakeNbr);
          document.getElementById("sb-nbr").value = String(fakeNbr);
          document.getElementById("sb-reason").value = "Transcription update";
        }
        runSingleEditCheck();
      });
    });

    runSingleEditCheck();

    // CSV Runner
    document.getElementById("csv-input").value = DATA.fixture_csv.trim();
    document.getElementById("csv-load-fixture").addEventListener("click", () => {
      document.getElementById("csv-input").value = DATA.fixture_csv.trim();
      runCsvSandbox();
    });
    document.getElementById("csv-run").addEventListener("click", runCsvSandbox);
    document.getElementById("csv-train-frac").addEventListener("input", runCsvSandbox);
    document.getElementById("csv-mad-z").addEventListener("input", runCsvSandbox);
    runCsvSandbox();
  }

  function runSingleEditCheck() {
    const s = document.getElementById("sb-sensor").value;
    const pr = DATA.pass_ranges[s] || { low: 0, high: 0, median: 0 };
    const rules = DATA.sandbox_rules[s] || [];
    const oldV = Number(document.getElementById("sb-old").value);
    const newV = Number(document.getElementById("sb-new").value);
    const pf = Number(document.getElementById("sb-pf").value);
    const delay = Number(document.getElementById("sb-delay").value);
    const before = Number(document.getElementById("sb-before").value);
    const rep = Number(document.getElementById("sb-repeat").value);
    const nbrStr = document.getElementById("sb-nbr").value.trim();
    const reason = document.getElementById("sb-reason").value;

    const ruleHint = rules.length ? `Tightest CR: <code>${esc(rules[0].rule)}</code>` : "No zero-LHS CR rule for this sensor.";
    document.getElementById("sb-sensor-context").innerHTML =
      `Train passing <code>[p05, p95]</code> for <code>${esc(s)}</code>: <code>[${fmtG(pr.low)}, ${fmtG(pr.high)}]</code> (median <code>${fmtG(pr.median)}</code>) · ${ruleHint}`;

    const findings = [];
    if (reason.trim() === "") {
      findings.push(["empty_reason", `Observed: ${JSON.stringify(reason)}`, "Expected: non-empty justification"]);
    }
    if (delay > 24) {
      findings.push(["late_entry", `Observed: ${fmt(delay, 1)}h delay`, "Expected: <= 24h"]);
    }
    if (before > 0 || delay < 0) {
      findings.push(["backdated_event", `Observed: event_time ${fmt(before, 1)}h before measurement.ts (delay=${fmt(delay, 1)}h)`, "Expected: non-retroactive timestamps"]);
    }
    if (rep >= 3) {
      findings.push(["repeated_edits", `Observed: ${rep} edits by same user`, "Expected: < 3 edits"]);
    }
    const dist = (v) => (v < pr.low ? pr.low - v : v > pr.high ? v - pr.high : 0);
    if (pf === 1 && Number.isFinite(oldV) && Number.isFinite(newV)) {
      const od = dist(oldV), nd = dist(newV);
      if (od > 0 && nd <= 0.5 * od) {
        findings.push(["moved_toward_pass_range", `Observed: ${fmtG(oldV)} -> ${fmtG(newV)} (dist ${fmtG(od)} -> ${fmtG(nd)})`, `Expected: stay outside pass [${fmtG(pr.low)}, ${fmtG(pr.high)}]`]);
      }
    }
    if (nbrStr !== "" && Number.isFinite(Number(nbrStr)) && Number.isFinite(oldV) && Number.isFinite(newV)) {
      const nv = Number(nbrStr);
      if (Math.abs(newV - nv) <= 1e-9 && Math.abs(oldV - nv) > 1e-9 && Math.abs(newV - oldV) > 1e-6) {
        findings.push(["neighbor_copy", `Observed: ${fmtG(oldV)} -> ${fmtG(newV)} (exact match to neighbor ${fmtG(nv)})`, "Expected: independent measurement"]);
      }
    }
    if (rules.length && Number.isFinite(oldV) && Number.isFinite(newV)) {
      const d = newV - oldV;
      const r0 = rules[0];
      if (d < r0.lo || d > r0.hi) {
        findings.push(["audit_cr_violation", `Observed: delta=${fmtG(d)} (${fmtG(oldV)} -> ${fmtG(newV)})`, `Expected: [${fmtG(r0.lo)}, ${fmtG(r0.hi)}] per ${r0.rule}`]);
      }
    }

    const out = document.getElementById("sb-results");
    if (!findings.length) {
      out.innerHTML = `<div class="finding-clean">No checks fired — this edit looks benign under the current deterministic rules.</div>`;
    } else {
      out.innerHTML = findings
        .map(
          ([chk, obs, exp]) => `<div class="finding-item">
            <span class="badge badge-danger">${esc(chk)}</span>
            <div class="mono" style="margin-top:4px;">${esc(obs)}<br/>${esc(exp)}</div>
          </div>`
        )
        .join("");
    }
  }

  function median(arr) {
    if (!arr.length) return NaN;
    const s = [...arr].sort((a, b) => a - b);
    const m = Math.floor(s.length / 2);
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }

  function runCsvSandbox() {
    const raw = document.getElementById("csv-input").value.trim();
    const trainFrac = Number(document.getElementById("csv-train-frac").value);
    const madCutoff = Number(document.getElementById("csv-mad-z").value);
    document.getElementById("csv-train-frac-val").textContent = fmt(trainFrac, 2);
    document.getElementById("csv-mad-z-val").textContent = fmt(madCutoff, 1);

    const out = document.getElementById("csv-output");
    const lines = raw.split(/\r?\n/).filter((l) => l.trim() !== "");
    if (lines.length < 4) {
      out.innerHTML = `<div class="finding-item">Need a header row and at least 3 data rows.</div>`;
      return;
    }
    const headers = lines[0].split(",").map((h) => h.trim());
    const rows = lines.slice(1).map((line, i) => {
      const vals = line.split(",").map((v) => v.trim());
      const obj = { _row: i + 1 };
      headers.forEach((h, idx) => (obj[h] = vals[idx] ?? ""));
      return obj;
    });

    const tsCol = headers.find((h) => /ts|time|date/i.test(h));
    const idCol = headers.find((h) => /id/i.test(h));
    const numCols = headers.filter((h) => {
      if (h === tsCol || h === idCol || /pass_fail|label/i.test(h)) return false;
      const finite = rows.map((r) => (r[h] === "" || r[h] === "NaN" ? NaN : Number(r[h]))).filter(Number.isFinite);
      return finite.length >= 2;
    });
    if (numCols.length < 1) {
      out.innerHTML = `<div class="finding-item">No numeric sensor columns detected.</div>`;
      return;
    }

    if (tsCol) {
      rows.sort((a, b) => Date.parse(a[tsCol].replace(" ", "T")) - Date.parse(b[tsCol].replace(" ", "T")));
    }

    const deltas = [];
    for (let i = 1; i < rows.length; i++) {
      const prev = rows[i - 1], curr = rows[i];
      const gapH = tsCol ? (Date.parse(curr[tsCol].replace(" ", "T")) - Date.parse(prev[tsCol].replace(" ", "T"))) / 36e5 : 1;
      const d = {
        prevId: idCol ? prev[idCol] : prev._row,
        currId: idCol ? curr[idCol] : curr._row,
        gapH: Number.isFinite(gapH) ? gapH : 0,
        vals: {},
      };
      numCols.forEach((c) => {
        const a = prev[c] === "" || prev[c] === "NaN" ? NaN : Number(prev[c]);
        const b = curr[c] === "" || curr[c] === "NaN" ? NaN : Number(curr[c]);
        d.vals[c] = Number.isFinite(a) && Number.isFinite(b) ? b - a : NaN;
      });
      deltas.push(d);
    }

    const nTrain = Math.max(2, Math.min(deltas.length - 1, Math.floor(deltas.length * trainFrac)));
    const train = deltas.slice(0, nTrain);
    const test = deltas.slice(nTrain);

    // Compute per-column train bounds & MAD stats
    const stats = {};
    numCols.forEach((c) => {
      const vals = train.map((d) => d.vals[c]).filter(Number.isFinite);
      const med = median(vals);
      const mad = 1.4826 * median(vals.map((v) => Math.abs(v - med)));
      stats[c] = {
        lo: Math.min(...vals),
        hi: Math.max(...vals),
        med,
        mad: mad > 1e-12 ? mad : 1e-6,
      };
    });

    // Learn simple 1-attr Change Rule intervals between first two columns (if >=2)
    let crText = "Single numeric column — running MAD Z-score only.";
    if (numCols.length >= 2) {
      const x = numCols[0], y = numCols[1];
      crText = `Learned rule on first ${nTrain} deltas: <code>delta_${esc(x)} [${fmtG(stats[x].lo)}, ${fmtG(stats[x].hi)}] &rarr; delta_${esc(y)} [${fmtG(stats[y].lo)}, ${fmtG(stats[y].hi)}]</code>`;
    }

    const trRows = test
      .map((d) => {
        let crFlag = false;
        let crWhy = "-";
        if (numCols.length >= 2) {
          const x = numCols[0], y = numCols[1];
          const vx = d.vals[x], vy = d.vals[y];
          if (Number.isFinite(vx) && Number.isFinite(vy) && vx >= stats[x].lo && vx <= stats[x].hi) {
            if (vy < stats[y].lo || vy > stats[y].hi) {
              crFlag = true;
              crWhy = `delta_${y}=${fmtG(vy)} outside [${fmtG(stats[y].lo)}, ${fmtG(stats[y].hi)}]`;
            }
          }
        }
        let maxZ = 0, worst = "";
        numCols.forEach((c) => {
          const v = d.vals[c];
          if (!Number.isFinite(v)) return;
          const z = Math.abs(v - stats[c].med) / stats[c].mad;
          if (z > maxZ) {
            maxZ = z;
            worst = c;
          }
        });
        const madFlag = maxZ >= madCutoff;
        const status = crFlag || madFlag
          ? `${crFlag ? '<span class="badge badge-danger">CR violation</span>' : ""}${madFlag ? '<span class="badge badge-warn">MAD z</span>' : ""}`
          : '<span class="badge badge-ok">clean</span>';
        const dStr = numCols.slice(0, 4).map((c) => `${c}:${Number.isFinite(d.vals[c]) ? fmtG(d.vals[c]) : "skip"}`).join(" · ");
        return `<tr class="${crFlag || madFlag ? "row-flagged" : ""}">
          <td class="mono">${esc(d.prevId)}&rarr;${esc(d.currId)}</td>
          <td class="num">${fmt(d.gapH, 2)}h</td>
          <td class="mono">${esc(dStr)}</td>
          <td class="num">${fmt(maxZ, 2)} (${esc(worst)})</td>
          <td>${status}</td>
          <td class="mono">${esc(crWhy)}</td>
        </tr>`;
      })
      .join("");

    out.innerHTML = `
      <p class="muted" style="margin:6px 0 10px;">${crText}</p>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Transition</th>
              <th class="num">Gap</th>
              <th>Deltas</th>
              <th class="num">Max MAD z</th>
              <th>Status</th>
              <th>CR Evidence</th>
            </tr>
          </thead>
          <tbody>${trRows}</tbody>
        </table>
      </div>`;
  }

  async function init() {
    setupTabs();
    setupDrawer();
    try {
      const resp = await fetch("./data.json");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      DATA = await resp.json();
      document.getElementById("loading").style.display = "none";
      renderOverview();
      setupAuditTab();
      setupProcessTab();
      setupSandboxTab();
    } catch (err) {
      document.getElementById("loading").innerHTML =
        `<div class="finding-item">Failed to load <code>./data.json</code>: ${esc(err.message)}</div>`;
    }
  }

  init();
})();
