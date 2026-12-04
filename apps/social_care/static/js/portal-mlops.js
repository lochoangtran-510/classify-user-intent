import { renderHistory6000Svg } from "./charts.js";
import { icon } from "./icons.js";
import {
  apiJson,
  escapeHtml,
  formatPct,
  renderEmptyState,
  showToast,
  startLoadingWithColdStart,
} from "./utils.js";

const MLOPS_COMPARE_PRESETS = [
  { label: "Hành lý xách tay (V6 mới)", text: "Hành lý xách tay đi Đà Nẵng được mang tối đa mấy kg?" },
  { label: "Restaurant booking (V5 mới)", text: "Does your coastal restaurant accept reservations for tonight?" },
  { label: "Thẻ bị từ chối (V5 mới)", text: "Thẻ của tôi vừa bị từ chối thanh toán khi đặt vé!" },
  { label: "Tra đơn hàng (V5 mới)", text: "Kiểm tra giúp mình trạng thái đơn hàng vừa đặt với." },
  { label: "Đặt khách sạn (OOD với V6)", text: "Tôi muốn đặt phòng khách sạn gần biển Đà Nẵng" },
];

const state = {
  activeSubView: "evidence", // 'evidence' | 'live'
  health: null,
  history: null,
  selectedCycleSeq: null,
  lastSnapshotSha: null,
  schedulerPollTimer: null,
  kagglePollTimer: null,
  lastKaggleStatus: null,
};

function switchMlopsSubView(view, { updateHash = true } = {}) {
  const normalized = view === "live" ? "live" : "evidence";
  state.activeSubView = normalized;

  document.querySelectorAll("[data-mlops-subview]").forEach((btn) => {
    const active = btn.dataset.mlopsSubview === normalized;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  document.getElementById("mlops-pane-evidence")?.classList.toggle("hidden", normalized !== "evidence");
  document.getElementById("mlops-pane-live")?.classList.toggle("hidden", normalized !== "live");

  if (updateHash) {
    window.history.replaceState(null, "", `#${normalized}`);
  }
}

function renderMlopsTopBar(health) {
  state.health = health;
  const srv = health.serving_state || {};
  const alias = srv.active_alias || "v6";
  const intentCount = srv.intent_count || 117;
  const thr = Number(srv.ood_threshold || 0.120858).toFixed(4);
  const pill = document.getElementById("model-status-pill");
  const infPill = document.getElementById("inference-mode-pill");
  const btnV7 = document.getElementById("btn-switch-v7");
  const mlflowLink = document.getElementById("mlflow-link");

  if (pill) {
    pill.className = `pill ${alias === "v0" ? "pill-v0" : alias === "v7_demo" ? "pill-v7" : "pill-champion"}`;
    const aliasLabel =
      alias === "v0"
        ? "Static V0"
        : alias === "v7_demo"
          ? "Live V7-demo (@champion)"
          : "Champion V6 (@champion)";
    pill.innerHTML = `<span class="status-dot"></span> ${escapeHtml(aliasLabel)} · ${intentCount} intents · OOD ${thr}`;
  }

  if (infPill) {
    const modalInfo = health.modal || {};
    const modeText =
      srv.inference_mode === "local_fallback_only"
        ? "Local Fallback Only"
        : modalInfo.connected === true
          ? `Live Modal GPU T4 ✓ (${modalInfo.app_name || "v6"})`
          : modalInfo.connected === false
            ? "Fallback (Modal chưa nối — xem tooltip)"
            : "Modal GPU + Calibrated Fallback";
    infPill.textContent = `Runtime: ${modeText}`;
    infPill.className = `pill ${modalInfo.connected === true ? "pill-champion" : modalInfo.connected === false ? "pill-v0" : "pill-neutral"}`;
    infPill.title = modalInfo.last_error
      ? `Modal last error: ${modalInfo.last_error}`
      : `Modal app: ${modalInfo.app_name || "intent-auto-66e5db1930067cbe"}`;
  }

  const hasExtras = Array.isArray(srv.extra_learned_intents) && srv.extra_learned_intents.length > 0;
  btnV7?.classList.toggle("hidden", !hasExtras && alias !== "v7_demo");

  document.querySelectorAll("[data-switch-model]").forEach((btn) => {
    btn.classList.toggle("active-switch", btn.dataset.switchModel === alias);
  });

  const activeInfMode = srv.inference_mode || "modal_with_fallback";
  document.querySelectorAll("[data-switch-runtime]").forEach((btn) => {
    btn.classList.toggle("active-switch", btn.dataset.switchRuntime === activeInfMode);
  });

  if (mlflowLink && health.mlflow?.ui_url) {
    mlflowLink.href = health.mlflow.ui_url;
  }

  const schedToggle = document.getElementById("toggle-auto-scheduler");
  if (schedToggle && health.scheduler) {
    schedToggle.checked = Boolean(health.scheduler.enabled);
    syncSchedulerPolling(Boolean(health.scheduler.enabled));
  }
}

function renderMlopsComparePresets() {
  const wrap = document.getElementById("mlops-compare-presets");
  if (!wrap) return;
  wrap.innerHTML = MLOPS_COMPARE_PRESETS.map(
    (p, idx) => `<button type="button" class="preset-btn" data-cmp-preset="${idx}">${escapeHtml(p.label)}</button>`
  ).join("");
}

function renderComparisonFeedback(data) {
  const box = document.getElementById("live-feedback-box");
  if (!box) return;
  box.classList.remove("hidden");

  const renderSide = (title, side, isChamp) => {
    const isGpu = side.inference_source === "live_modal_gpu";
    const srcBadge = `<span class="badge ${isGpu ? "badge-green" : "badge-neutral"}">${isGpu ? "Live Modal GPU" : "Calibrated Fallback"} · ${Number(side.latency_ms || 0).toFixed(0)} ms</span>`;
    return `
    <div class="compare-col ${isChamp ? "compare-champ" : ""}">
      <div class="compare-col-head">
        <strong style="font-size:13px;">${escapeHtml(title)}</strong>
        <span class="badge ${side.is_ood ? "badge-amber" : side.action_type === "URGENT_TICKET" ? "badge-red" : "badge-green"}">${escapeHtml(side.action_type)}</span>
      </div>
      <div class="muted-sm mono">
        ${escapeHtml(side.predicted_intent)} · OOD ${Number(side.ood_score).toFixed(4)} / ${Number(side.ood_threshold).toFixed(4)}
      </div>
      <div style="margin:4px 0;">${srcBadge}</div>
      <p class="muted-sm">${escapeHtml(side.reply_text || "Đã chặn trả lời tự động (OOD_BLOCK — ngoài phạm vi mô hình)")}</p>
    </div>`;
  };

  box.innerHTML = `
    ${
      data.v0_missed_but_champion_solved
        ? `<div class="compare-banner-win">${icon("check", 13)} Minh chứng MLOps: Static V0 (90) bỏ lỡ yêu cầu mới, trong khi Champion đã học mở rộng và xử lý chính xác!</div>`
        : ""
    }
    <div class="muted-sm">Chuẩn hóa EN: <code>${escapeHtml(data.normalized_en_text)}</code> (${escapeHtml(data.translation_provider)})</div>
    <div class="compare-grid">
      ${renderSide("Static V0 (90 intents)", data.v0, false)}
      ${renderSide(`Champion (${data.champion.intent_count} intents)`, data.champion, true)}
    </div>
  `;
}

function syncCycleRowHighlight() {
  document.querySelectorAll("#history-cycles-table-wrap [data-cycle-seq]").forEach((row) => {
    const seq = Number(row.dataset.cycleSeq);
    row.classList.toggle("selected-row", state.selectedCycleSeq === seq);
  });
}

function renderCycleDetailDrawer(cycle, { scrollIntoView = false } = {}) {
  const drawer = document.getElementById("cycle-detail-drawer");
  if (!drawer) return;
  if (!cycle) {
    drawer.classList.add("hidden");
    return;
  }
  drawer.classList.remove("hidden");

  const gatesHtml = ["G1_data", "G2_old", "G3_new", "G4_ood", "G5_serving"]
    .map((gName) => {
      const g = (cycle.gates || {})[gName] || { accepted: false, checks: {}, reasons: [] };
      const checksCount = Object.keys(g.checks || {}).length;
      const passedChecks = Object.values(g.checks || {}).filter(Boolean).length;
      return `
        <div class="gate-card ${g.accepted ? "gate-pass" : "gate-fail"}">
          <div class="gate-card-head">
            <strong>${escapeHtml(gName)}</strong>
            <span class="badge ${g.accepted ? "badge-green" : "badge-red"}">${g.accepted ? "PASS" : "FAIL"}</span>
          </div>
          <div class="muted-sm">Checks: ${passedChecks}/${checksCount}</div>
          ${g.reasons && g.reasons.length ? `<div class="gate-reasons">${escapeHtml(g.reasons.join(", "))}</div>` : ""}
        </div>`;
    })
    .join("");

  drawer.innerHTML = `
    <div class="card-header" style="margin-bottom:8px;">
      <div>
        <strong>Chi tiết 5 cổng G1–G5 · Mốc ${cycle.sequence} (${escapeHtml(cycle.candidate_version)})</strong>
        <div class="muted-sm">OOD delta LCB: <strong>${(Number(cycle.ood_delta_lower) * 100).toFixed(3)} điểm %</strong> · SHA-256: <code>${escapeHtml((cycle.decision_sha256 || "pre-continuation").slice(0, 16))}</code></div>
      </div>
      ${cycle.mlflow_run_url ? `<a class="btn btn-xs btn-primary" href="${escapeHtml(cycle.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 12)} Mở Run trên MLflow UI</a>` : ""}
    </div>
    <div class="gates-grid">${gatesHtml}</div>
  `;

  if (scrollIntoView) {
    drawer.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
}

function selectHistoryCycle(seq, { scrollIntoView = false } = {}) {
  const cycles = state.history?.cycles || [];
  state.selectedCycleSeq = state.selectedCycleSeq === seq && !scrollIntoView ? null : seq;
  syncCycleRowHighlight();
  const chosen = cycles.find((item) => item.sequence === state.selectedCycleSeq) || null;
  renderCycleDetailDrawer(chosen, { scrollIntoView });
}

function renderM7Parity(m7) {
  const box = document.getElementById("m7-parity-box");
  if (!box) return;
  box.innerHTML = `
    <div class="parity-stat-grid">
      <div class="parity-stat">
        <div class="muted-sm">Ứng viên thử nghiệm</div>
        <strong>${escapeHtml(m7.candidate_runtime || "vLLM 0.32.0")}</strong>
      </div>
      <div class="parity-stat">
        <div class="muted-sm">Runtime giữ lại</div>
        <strong>${escapeHtml(m7.production_runtime || "Transformers + PEFT NF4")}</strong>
      </div>
      <div class="parity-stat">
        <div class="muted-sm">Sai số &gt; 1e-4</div>
        <strong class="text-rose">${Number(m7.parity_failures_over_1e4 || 19)} / ${Number(m7.observed_responses || 29)} mẫu</strong>
      </div>
      <div class="parity-stat">
        <div class="muted-sm">Lật quyết định OOD</div>
        <strong class="text-rose">${Number(m7.decision_flips || 1)} (${escapeHtml(m7.flipped_sample_id || "clinc_test_02365")})</strong>
      </div>
    </div>
    <p class="muted-sm">${escapeHtml(m7.summary || "")}</p>
  `;
}

function renderHistoryCyclesTable(cycles) {
  const wrap = document.getElementById("history-cycles-table-wrap");
  if (!wrap) return;
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Mốc req</th>
          <th>Candidate</th>
          <th>Intents</th>
          <th>Old F1</th>
          <th>New F1</th>
          <th>OOD F1</th>
          <th>Quyết định</th>
          <th>MLflow</th>
        </tr>
      </thead>
      <tbody>
        ${cycles
          .map(
            (c) => `
            <tr class="clickable-row ${state.selectedCycleSeq === c.sequence ? "selected-row" : ""}" data-cycle-seq="${c.sequence}">
              <td><strong>${c.sequence}</strong></td>
              <td><code>${escapeHtml(c.candidate_version)}</code></td>
              <td>${c.old_intents} + ${c.new_intents} = <strong>${c.total_intents}</strong></td>
              <td>${formatPct(c.old_champion_f1)} → ${formatPct(c.old_candidate_f1)}</td>
              <td><strong>${formatPct(c.new_candidate_f1)}</strong></td>
              <td>${formatPct(c.ood_champion_f1)} → ${formatPct(c.ood_candidate_f1)}</td>
              <td><span class="badge ${c.accepted ? "badge-green" : "badge-red"}">${c.accepted ? "✓ PROMOTED" : "✕ REJECTED (G4)"}</span></td>
              <td>${
                c.mlflow_run_url
                  ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(c.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} Mở Run</a>`
                  : `<span class="muted-sm">N/A</span>`
              }</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderLiveCyclesTable(liveCycles) {
  const wrap = document.getElementById("live-cycles-table-wrap");
  if (!wrap) return;
  if (!liveCycles.length) {
    wrap.innerHTML = renderEmptyState(
      "layers",
      "Chưa có chu kỳ Live CT nào trong phiên này",
      "Hãy chạy Bước 01 → Bước 02A/02B ở trên hoặc bật Auto-Scheduler để ghi vết trực tiếp lên MLflow."
    );
    return;
  }

  const uiBase = (state.health?.mlflow?.ui_url || "http://127.0.0.1:5001").replace(/\/$/, "");
  const expId = state.history?.experiment_id || "1";
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Cycle ID</th>
          <th>Chế độ</th>
          <th>Kịch bản</th>
          <th>Intents mới</th>
          <th>Kết quả</th>
          <th>MLflow Run</th>
        </tr>
      </thead>
      <tbody>
        ${liveCycles
          .slice(0, 15)
          .map(
            (c) => `
            <tr>
              <td><code>${escapeHtml(c.cycle_id)}</code></td>
              <td>${escapeHtml(c.cycle_mode)}</td>
              <td>${escapeHtml(c.scenario)}</td>
              <td><strong>${escapeHtml((c.new_intents || []).join(", "))}</strong> (${c.new_sample_count} + ${c.replay_sample_count} R10)</td>
              <td><span class="badge ${c.accepted ? "badge-green" : c.scenario === "snapshot_only" ? "badge-blue" : "badge-red"}">${c.scenario === "snapshot_only" ? "SNAPSHOT" : c.accepted ? (c.cycle_mode === "kaggle_2x_t4" ? "✓ PROMOTED (2xT4)" : "PROMOTED") : "REJECTED"}</span></td>
              <td>${
                c.mlflow_run_id
                  ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(`${uiBase}/#/experiments/${expId}/runs/${c.mlflow_run_id}`)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} Run ${escapeHtml(c.mlflow_run_id.slice(0, 8))}</a>`
                  : `<span class="muted-sm">—</span>`
              }</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function renderHistory6000(history) {
  state.history = history;
  const summary = history.summary || {};
  const badgesEl = document.getElementById("history-summary-badges");
  if (badgesEl) {
    badgesEl.innerHTML = `
      <div class="hero-metric-box">
        <div class="hero-metric-val">${Number(summary.events_processed || 6000).toLocaleString("vi-VN")}</div>
        <div class="hero-metric-lbl">Request GPU thật</div>
      </div>
      <div class="hero-metric-box">
        <div class="hero-metric-val" style="color:#34d399;">90 → 117</div>
        <div class="hero-metric-lbl">2 Promote (V5, V6)</div>
      </div>
      <div class="hero-metric-box">
        <div class="hero-metric-val" style="color:#fb7185;">5 / 7</div>
        <div class="hero-metric-lbl">Auto-Reject tại G4</div>
      </div>
      <div class="hero-metric-box">
        <div class="hero-metric-val" style="color:#7dd3fc;">${Number(summary.review_resolved || 1150).toLocaleString("vi-VN")}</div>
        <div class="hero-metric-lbl">Nhãn rà soát sạch</div>
      </div>
    `;
  }

  renderHistory6000Svg(
    document.getElementById("chart-history-6000"),
    history.windows || [],
    history.cycles || [],
    (seq) => selectHistoryCycle(seq, { scrollIntoView: true })
  );
  renderM7Parity(history.m7_parity_gate || {});
  renderHistoryCyclesTable(history.cycles || []);
  renderLiveCyclesTable(history.live_cycles || []);
}

function renderTriggerStatus(trigger) {
  const grid = document.getElementById("trigger-policy-checklist");
  const readyBadge = document.getElementById("trigger-ready-badge");
  const summaryPill = document.getElementById("trigger-summary-pill");
  const tabBadge = document.getElementById("mlops-live-trigger-badge");
  if (!grid || !trigger || !trigger.conditions) return;

  const c = trigger.conditions;
  const eligibleList = Object.entries(c.min_per_intent?.eligible_intents || {})
    .map(([k, v]) => `${k} (${v})`)
    .join(", ");
  const unlearnedList = Object.entries(trigger.unlearned_confirmed_counts || {})
    .map(([k, v]) => `${k}: ${v}`)
    .join(", ");

  const items = [
    {
      step: "ĐIỀU KIỆN 01",
      met: Boolean(c.window_ready?.met),
      title: c.window_ready?.label || "Cửa sổ giám sát đạt 250 tương tác",
      metric: `${Number(c.window_ready?.current || 0)} / ${Number(c.window_ready?.required || 250)} mẫu`,
      detail: c.window_ready?.met
        ? "Đã có ít nhất 1 cửa sổ đủ 250 tương tác"
        : "Bấm nút nạp Bộ Test 250 câu để hoàn tất cửa sổ",
    },
    {
      step: "ĐIỀU KIỆN 02",
      met: Boolean(c.drift_alert?.met),
      title: c.drift_alert?.label || "Tỷ lệ OOD cửa sổ ≥ 8%",
      metric: `${formatPct(c.drift_alert?.current)} / ${formatPct(c.drift_alert?.required || 0.08)}`,
      detail: c.drift_alert?.met
        ? "Phát hiện OOD Drift vượt ngưỡng khóa luận văn"
        : "Hệ thống đang ổn định dưới ngưỡng 8%",
    },
    {
      step: "ĐIỀU KIỆN 03",
      met: Boolean(c.min_per_intent?.met),
      title: c.min_per_intent?.label || "Mỗi intent mới đã duyệt ≥ 5 mẫu",
      metric: eligibleList ? `${Object.keys(c.min_per_intent.eligible_intents).length} intent đạt` : "0 intent đạt",
      detail: eligibleList
        ? `Đạt chuẩn: ${eligibleList}`
        : unlearnedList
          ? `Đang có: ${unlearnedList} (cần ≥ 5/intent)`
          : "Vào /staff để CSKH duyệt cụm OOD (1-Click)",
    },
    {
      step: "ĐIỀU KIỆN 04",
      met: Boolean(c.min_total_new?.met),
      title: c.min_total_new?.label || "Tổng mẫu mới đủ chuẩn ≥ 20 mẫu",
      metric: `${Number(c.min_total_new?.current || 0)} / ${Number(c.min_total_new?.required || 20)} mẫu`,
      detail: c.min_total_new?.met
        ? "Đủ dữ liệu để chạy QLoRA + Replay R10"
        : "Cần tổng cộng ≥ 20 mẫu mới đã CSKH xác nhận",
    },
  ];

  const metCount = items.filter((it) => it.met).length;
  const ready = Boolean(trigger.ready_to_retrain);
  const badgeTone = ready ? "badge-green" : metCount >= 2 ? "badge-amber" : "badge-neutral";

  if (readyBadge) {
    readyBadge.className = `badge ${badgeTone}`;
    readyBadge.textContent = ready ? "✓ ĐỦ 4/4 TRIGGER · SẴN SÀNG" : `${metCount}/4 điều kiện đạt`;
  }
  if (summaryPill) {
    summaryPill.className = `badge ${badgeTone}`;
    summaryPill.textContent = ready ? "✓ 4 / 4 ĐẠT CHUẨN KÍCH HOẠT" : `${metCount} / 4 điều kiện`;
  }
  if (tabBadge) {
    tabBadge.className = `badge ${badgeTone}`;
    tabBadge.textContent = `${metCount}/4 Trigger`;
  }

  grid.innerHTML = items
    .map(
      (it) => `
        <div class="trigger-item ${it.met ? "trigger-met" : "trigger-unmet"}">
          <div class="trigger-item-top">
            <span class="trigger-step-tag">${it.step}</span>
            <span class="badge ${it.met ? "badge-green" : "badge-neutral"}">${it.met ? "✓ ĐẠT" : "○ CHƯA"}</span>
          </div>
          <div class="trigger-title">${escapeHtml(it.title)}</div>
          <div class="trigger-metric">${escapeHtml(it.metric)}</div>
          <div class="trigger-detail">${escapeHtml(it.detail)}</div>
        </div>`
    )
    .join("");
}

function renderObservabilityGrid(obs) {
  const grid = document.getElementById("mlops-observability-grid");
  if (!grid || !obs) return;
  const gpuLat = obs.latency_modal_gpu || {};
  const allLat = obs.latency_all || {};
  grid.innerHTML = `
    <div class="obs-tile">
      <div class="obs-label">Latency P50 / P95 (Toàn hệ thống)</div>
      <div class="obs-val">${Number(allLat.p50_ms || 0).toFixed(1)} ms / ${Number(allLat.p95_ms || 0).toFixed(1)} ms</div>
      <div class="muted-sm">Trung bình: ${Number(allLat.avg_ms || 0).toFixed(1)} ms · Tổng ${Number(obs.total_requests || 0)} req</div>
    </div>
    <div class="obs-tile">
      <div class="obs-label">Latency Modal GPU T4 (P50 / P95)</div>
      <div class="obs-val text-emerald">${Number(gpuLat.p50_ms || 0).toFixed(1)} ms / ${Number(gpuLat.p95_ms || 0).toFixed(1)} ms</div>
      <div class="muted-sm">Live GPU: ${Number(obs.live_modal_gpu_count || 0)} req · Cold-starts: ${Number(obs.cold_start_count || 0)}</div>
    </div>
    <div class="obs-tile">
      <div class="obs-label">Tỷ lệ Fallback Cục bộ (Live Web)</div>
      <div class="obs-val">${formatPct(obs.live_web_fallback_rate || 0)}</div>
      <div class="muted-sm">Tổng fallback (gồm seed/batch): ${Number(obs.local_fallback_count || 0)} (${formatPct(obs.fallback_rate || 0)})</div>
    </div>
    <div class="obs-tile">
      <div class="obs-label">Vận hành &amp; Đặt chỗ đã lưu</div>
      <div class="obs-val">${Number(obs.bookings_count || 0)} đơn · ${Number(obs.open_tickets || 0)} ticket mở</div>
      <div class="muted-sm">Chu kỳ Live CT: ${Number(obs.live_cycles_count || 0)} · Active: ${escapeHtml(obs.active_alias || "v6")}</div>
    </div>
  `;
}

function renderLiveCtResult(title, payload) {
  const box = document.getElementById("live-ct-result");
  if (!box) return;
  box.classList.remove("hidden");

  if (payload.gates) {
    const gatesHtml = ["G1_data", "G2_old", "G3_new", "G4_ood", "G5_serving"]
      .map((gName) => {
        const g = payload.gates[gName] || {};
        const extra =
          gName === "G1_data" && g.checks
            ? `<div class="muted-sm">Consent: ${g.checks.consent_verified ? "✓" : "✕"} · PII Clean: ${g.checks.pii_redacted ? "✓" : "✕"} · Leakage 0: ${g.checks.leakage ? "✓" : "✕"}</div>`
            : "";
        return `<div class="gate-card ${g.accepted ? "gate-pass" : "gate-fail"}"><div><strong>${gName}</strong>: ${g.accepted ? "✓ PASS" : "✕ FAIL"}</div>${extra}</div>`;
      })
      .join("");
    const artifactsNote = Array.isArray(payload.snapshot_artifacts) && payload.snapshot_artifacts.length
      ? `<div class="muted-sm">Snapshot artifacts đã đẩy MLflow: <code>${escapeHtml(payload.snapshot_artifacts.join(", "))}</code> · Trigger 4/4: <strong>${payload.trigger_policy_met ? "Đạt chuẩn" : "Chạy kiểm chứng thủ công"}</strong></div>`
      : "";
    box.innerHTML = `
      <div class="card-header" style="margin-bottom:8px;">
        <strong>${escapeHtml(title)}</strong>
        <span class="badge ${payload.accepted ? "badge-green" : "badge-red"}">${escapeHtml(payload.gate_status)}</span>
      </div>
      <div class="muted-sm">Candidate: <code>${escapeHtml(payload.candidate_version)}</code> · Snapshot SHA: <code>${escapeHtml(String(payload.snapshot_sha256 || "").slice(0, 16))}</code> · New intents: <strong>${escapeHtml((payload.new_intents || []).join(", "))}</strong></div>
      ${artifactsNote}
      <div class="muted-sm">MLflow Run: <code>${escapeHtml(payload.mlflow_run_id)}</code> (v${escapeHtml(payload.mlflow_model_version)}) · <a href="${escapeHtml(payload.mlflow_run_url)}" target="_blank" rel="noopener noreferrer" class="text-brand" style="font-weight:700;">Mở Run trên MLflow UI ↗</a></div>
      <div class="gates-grid">${gatesHtml}</div>
    `;
  } else {
    const filesHtml = Array.isArray(payload.artifact_files) && payload.artifact_files.length
      ? `<div class="muted-sm">Tệp bất biến đã ghi trên đĩa: <code>${escapeHtml(payload.artifact_files.join(", "))}</code> · Rò rỉ held-out: <strong>${Number(payload.leakage_count || 0)}</strong></div>`
      : "";
    box.innerHTML = `
      <div class="card-header" style="margin-bottom:8px;">
        <strong>${escapeHtml(title)}</strong>
        <span class="badge badge-blue">IMMUTABLE SNAPSHOT</span>
      </div>
      <div class="muted-sm">Snapshot SHA-256: <code>${escapeHtml(payload.snapshot_sha256)}</code></div>
      <div class="muted-sm">New intents: <strong>${escapeHtml((payload.new_intents || []).join(", "))}</strong> (${payload.new_sample_count} mẫu mới + ${payload.replay_sample_count} mẫu replay ${escapeHtml(payload.replay_policy)})</div>
      ${filesHtml}
    `;
  }
}

function syncSchedulerPolling(enabled) {
  if (enabled && !state.schedulerPollTimer) {
    state.schedulerPollTimer = setInterval(async () => {
      try {
        const prevAlias = state.health?.serving_state?.active_alias;
        const health = await apiJson("/api/health");
        renderMlopsTopBar(health);
        if (prevAlias !== health.serving_state?.active_alias) {
          showToast(`Auto-Scheduler đã cập nhật model sang ${health.serving_state?.active_alias}!`, "success");
          await refreshMlopsPortal();
        } else {
          const [hist, trigger] = await Promise.all([
            apiJson("/api/mlops/history-6000"),
            apiJson("/api/mlops/trigger-status"),
          ]);
          renderHistory6000(hist);
          renderTriggerStatus(trigger);
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 2500);
  } else if (!enabled && state.schedulerPollTimer) {
    clearInterval(state.schedulerPollTimer);
    state.schedulerPollTimer = null;
  }
}

function formatDurationMinutes(seconds) {
  if (seconds == null || Number.isNaN(Number(seconds)) || Number(seconds) < 0) return "Đang ước lượng...";
  const s = Math.round(Number(seconds));
  if (s < 60) return `${s}s`;
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return `${mins}p ${String(rem).padStart(2, "0")}s (~${(s / 60).toFixed(1)} phút)`;
}

function renderKaggleProgress(progress) {
  const card = document.getElementById("kaggle-live-progress-card");
  if (!card) return;
  if (!progress || progress.status === "idle" || (!progress.active && !progress.step_label && !progress.kaggle_training_ref)) {
    card.classList.add("hidden");
    return;
  }

  card.classList.remove("hidden");
  const isRunning = progress.status === "running" || Boolean(progress.active);
  const isError = progress.status === "error" || progress.status === "failed";
  const isPromoted = progress.gate_status === "PROMOTED";
  const pct = Math.max(0, Math.min(100, Number(progress.percent || 0)));
  const gpuCount = Number(progress.gpu_count || 2);
  const gpuLabel = `${gpuCount}x ${progress.gpu_name || "Tesla T4"} (DDP world_size=${progress.world_size || gpuCount})`;
  const toneClass = isError ? "badge-red" : isRunning ? "badge-blue" : isPromoted ? "badge-green" : "badge-amber";
  const toneText = isError
    ? "LỖI PIPELINE"
    : isRunning
      ? `ĐANG CHẠY · BƯỚC ${progress.step_index || 1}/${progress.total_steps || 7}`
      : isPromoted
        ? "✓ HOÀN TẤT & AUTO-PROMOTE"
        : progress.gate_status || "HOÀN TẤT";

  const metricsHtml = progress.metrics && Object.keys(progress.metrics).length
    ? `<div class="kaggle-metrics-strip">
        ${progress.metrics.old_intent_f1 != null ? `<span>Old F1: <strong>${formatPct(progress.metrics.old_intent_f1)}</strong></span>` : ""}
        ${progress.metrics.new_intent_f1 != null ? `<span>New F1: <strong>${formatPct(progress.metrics.new_intent_f1)}</strong></span>` : ""}
        ${progress.metrics.harmonic_f1 != null ? `<span>Harmonic F1: <strong>${formatPct(progress.metrics.harmonic_f1)}</strong></span>` : ""}
        ${progress.metrics.peak_vram_gb != null ? `<span>Peak VRAM/GPU: <strong>${Number(progress.metrics.peak_vram_gb).toFixed(2)} GB</strong></span>` : ""}
      </div>`
    : "";

  card.innerHTML = `
    <div class="card-header" style="margin-bottom:10px;">
      <div>
        <div class="kaggle-progress-kicker">LIVE KAGGLE MULTI-GPU CONTINUAL PIPELINE</div>
        <h2 style="margin:2px 0 0;">${escapeHtml(progress.step_label || "Đang đồng bộ tiến trình Retrain")}</h2>
      </div>
      <div class="kaggle-progress-badges">
        <span class="badge badge-neutral">${escapeHtml(gpuLabel)}</span>
        <span class="badge ${toneClass}">${escapeHtml(toneText)}</span>
      </div>
    </div>
    <div class="kaggle-bar-wrap">
      <div class="kaggle-bar-track">
        <div class="kaggle-bar-fill ${isError ? "fill-error" : isPromoted ? "fill-success" : ""}" style="width:${pct.toFixed(1)}%"></div>
      </div>
      <span class="kaggle-bar-pct">${pct.toFixed(1)}%</span>
    </div>
    <div class="kaggle-progress-meta">
      <div><strong>Chi tiết:</strong> ${escapeHtml(progress.detail || "Đang xử lý...")}</div>
      <div class="kaggle-time-row">
        <span>Đã chạy: <strong>${formatDurationMinutes(progress.elapsed_sec || 0)}</strong></span>
        ${isRunning ? `<span>· Ước tính còn lại: <strong>${formatDurationMinutes(progress.eta_sec)}</strong></span>` : ""}
        ${progress.kaggle_training_ref ? `<span>· Kernel: <code>${escapeHtml(progress.kaggle_training_ref)}</code></span>` : ""}
        ${progress.candidate_version ? `<span>· Candidate: <code>${escapeHtml(progress.candidate_version)}</code></span>` : ""}
      </div>
      ${metricsHtml}
      ${
        progress.mlflow_run_url
          ? `<div style="margin-top:6px;">
              <a class="btn btn-xs btn-mlflow" href="${escapeHtml(progress.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} Mở Run trên MLflow UI</a>
              ${progress.mlflow_model_version ? `<span class="muted-sm" style="margin-left:8px;">MLflow Registry: <strong>intent-classifier v${escapeHtml(progress.mlflow_model_version)}</strong> ${isPromoted ? "(@champion)" : ""}</span>` : ""}
            </div>`
          : ""
      }
    </div>
  `;

  syncKagglePolling(isRunning);
}

function syncKagglePolling(isRunning) {
  if (isRunning && !state.kagglePollTimer) {
    state.kagglePollTimer = setInterval(async () => {
      try {
        const progress = await apiJson("/api/mlops/retrain-progress");
        const prev = state.lastKaggleStatus;
        state.lastKaggleStatus = progress.status;
        renderKaggleProgress(progress);
        if (prev === "running" && progress.status !== "running") {
          showToast(
            progress.gate_status === "PROMOTED"
              ? `Kaggle 2x T4 Retrain hoàn tất & tự động Promote (${progress.candidate_version})!`
              : `Kaggle 2x T4 Retrain hoàn tất: ${progress.gate_status || progress.status}`,
            progress.gate_status === "PROMOTED" ? "success" : "info"
          );
          await refreshMlopsPortal();
        }
      } catch {
        // Ignore transient poll errors
      }
    }, 3000);
  } else if (!isRunning && state.kagglePollTimer) {
    clearInterval(state.kagglePollTimer);
    state.kagglePollTimer = null;
  }
}

export async function refreshMlopsPortal() {
  const [health, history, trigger, obs, progress] = await Promise.all([
    apiJson("/api/health"),
    apiJson("/api/mlops/history-6000"),
    apiJson("/api/mlops/trigger-status"),
    apiJson("/api/mlops/observability").catch(() => null),
    apiJson("/api/mlops/retrain-progress").catch(() => null),
  ]);
  renderMlopsTopBar(health);
  renderHistory6000(history);
  renderTriggerStatus(trigger);
  if (obs) renderObservabilityGrid(obs);
  if (progress) {
    state.lastKaggleStatus = progress.status;
    renderKaggleProgress(progress);
  }
}

async function runWithButtonLock(btn, fn) {
  if (!btn || btn.disabled) return;
  btn.disabled = true;
  try {
    await fn();
  } finally {
    btn.disabled = false;
  }
}

function bindMlopsEvents() {
  document.querySelectorAll("[data-mlops-subview]").forEach((btn) => {
    btn.addEventListener("click", () => switchMlopsSubView(btn.dataset.mlopsSubview));
  });

  window.addEventListener("hashchange", () => {
    const hash = window.location.hash.replace(/^#/, "");
    if (hash === "live" || hash === "evidence") {
      switchMlopsSubView(hash, { updateHash: false });
    }
  });

  document.getElementById("btn-mlops-refresh")?.addEventListener("click", async () => {
    try {
      await refreshMlopsPortal();
      showToast("Đã đồng bộ lại trạng thái MLOps", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.querySelectorAll("[data-switch-model]").forEach((btn) => {
    btn.addEventListener("click", () =>
      runWithButtonLock(btn, async () => {
        try {
          await apiJson("/api/mlops/switch-model", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ active_alias: btn.dataset.switchModel }),
          });
          showToast(`Đã chuyển model phục vụ toàn hệ thống sang ${btn.dataset.switchModel}`, "success");
          await refreshMlopsPortal();
        } catch (err) {
          showToast(err.message, "error");
        }
      })
    );
  });

  document.querySelectorAll("[data-switch-runtime]").forEach((btn) => {
    btn.addEventListener("click", () =>
      runWithButtonLock(btn, async () => {
        try {
          const alias = state.health?.serving_state?.active_alias || "v6";
          const mode = btn.dataset.switchRuntime;
          await apiJson("/api/mlops/switch-model", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ active_alias: alias, inference_mode: mode }),
          });
          showToast(
            mode === "local_fallback_only"
              ? "Đã chuyển sang chế độ Offline Local Fallback (an toàn khi mất mạng)"
              : "Đã bật lại chế độ Modal GPU T4 + Fallback",
            "info"
          );
          await refreshMlopsPortal();
        } catch (err) {
          showToast(err.message, "error");
        }
      })
    );
  });

  // Event delegation for 7-cycle history table rows
  document.getElementById("history-cycles-table-wrap")?.addEventListener("click", (e) => {
    if (e.target.closest("a")) return;
    const row = e.target.closest("[data-cycle-seq]");
    if (!row) return;
    selectHistoryCycle(Number(row.dataset.cycleSeq), { scrollIntoView: false });
  });

  // Event delegation for Compare presets
  document.getElementById("mlops-compare-presets")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-cmp-preset]");
    if (!btn) return;
    const p = MLOPS_COMPARE_PRESETS[Number(btn.dataset.cmpPreset)];
    const input = document.getElementById("mlops-compare-input");
    if (p && input) {
      input.value = p.text;
      input.focus();
    }
  });

  document.getElementById("mlops-compare-input")?.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      document.getElementById("btn-compare-v0-v6")?.click();
    }
  });

  document.getElementById("btn-compare-v0-v6")?.addEventListener("click", async (e) => {
    const text = document.getElementById("mlops-compare-input")?.value.trim();
    if (!text) {
      showToast("Vui lòng nhập câu để so sánh V0 vs Champion.", "error");
      return;
    }
    const stopLoading = startLoadingWithColdStart(
      document.getElementById("mlops-compare-loading"),
      "Đang chạy so sánh song song V0 vs Champion...",
      "Đang đánh thức GPU Modal T4 cho Champion V6, vui lòng chờ vài giây..."
    );
    await runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/comments/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text }),
        });
        renderComparisonFeedback(res);
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        stopLoading();
      }
    });
  });

  document.getElementById("btn-run-trigger-pack")?.addEventListener("click", async (e) => {
    const stopLoading = startLoadingWithColdStart(
      document.getElementById("trigger-pack-loading"),
      "Đang nạp 250 câu test CLINC150 thật qua Router & gom cụm OOD...",
      "Đang chạy phân loại & gom cụm 250 mẫu CLINC150..."
    );
    await runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/mlops/run-trigger-pack", { method: "POST" });
        if (res.trigger_status) renderTriggerStatus(res.trigger_status);
        showToast(
          `Đã nạp ${res.processed_count} câu test chuẩn CLINC150 (${res.ood_count} OOD) — đã đạt cửa sổ 250 & Drift ≥ 8%! Mời qua /staff duyệt 3 cụm OOD.`,
          "success"
        );
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      } finally {
        stopLoading();
      }
    });
  });

  document.getElementById("btn-burst")?.addEventListener("click", async (e) => {
    await runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/comments/burst", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ count: 25 }),
        });
        showToast(
          `Đã phát ${res.processed_count} tương tác chiến dịch (${res.ood_count} OOD) · Drift Alert: ${res.analytics.drift_alert ? "BẬT" : "Tắt"}`,
          "success"
        );
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
  });

  document.getElementById("csv-file-input")?.addEventListener("change", async (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    const formData = new FormData();
    formData.append("file", file);
    try {
      const res = await apiJson("/api/comments/import-csv", {
        method: "POST",
        body: formData,
      });
      showToast(`Đã import ${res.processed_count} tương tác từ CSV (${res.ood_count} OOD)`, "success");
      await refreshMlopsPortal();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      e.target.value = "";
    }
  });

  // 4-step Live CT buttons with double-click lock
  document.getElementById("btn-ct-snapshot")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/mlops/cycle/snapshot", { method: "POST" });
        state.lastSnapshotSha = res.snapshot_sha256;
        renderLiveCtResult("Bước 01: Đã đóng gói Immutable Snapshot (Replay R10)", res);
        showToast("Đã tạo Immutable Snapshot thành công", "success");
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    })
  );

  document.getElementById("btn-ct-reject")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/mlops/cycle/run-gate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scenario: "reject_g4",
            cycle_mode: "manual_step",
            snapshot_sha256: state.lastSnapshotSha,
          }),
        });
        renderLiveCtResult("Bước 02A: Kiểm định G1–G5 (Kịch bản Suy thoái OOD)", res);
        showToast("Cổng G4 đã chặn bản candidate suy thoái OOD! Production giữ nguyên.", "info");
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    })
  );

  document.getElementById("btn-ct-promote")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/mlops/cycle/run-gate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scenario: "promote_pass",
            cycle_mode: "manual_step",
            snapshot_sha256: state.lastSnapshotSha,
          }),
        });
        renderLiveCtResult("Bước 02B: Kiểm định G1–G5 (Đạt chuẩn & Auto-Promote)", res);
        showToast("Đã Promote lên MLflow & cập nhật toàn hệ thống! Quay lại Cổng Khách hàng (/) để thử ngay.", "success");
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    })
  );

  document.getElementById("btn-ct-rollback")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/mlops/rollback", { method: "POST" });
        showToast(`Đã 1-Click Rollback về Champion V6 (MLflow v${res.mlflow_champion_version || "7"})`, "success");
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    })
  );

  document.getElementById("toggle-auto-scheduler")?.addEventListener("change", async (e) => {
    const enabled = Boolean(e.target.checked);
    try {
      await apiJson("/api/mlops/scheduler", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled, interval_seconds: 10 }),
      });
      syncSchedulerPolling(enabled);
      showToast(enabled ? "Đã bật Auto-Scheduler (mỗi 10 giây)" : "Đã tắt Auto-Scheduler", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btn-reset-demo")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        await apiJson("/api/demo/reset", { method: "POST" });
        state.lastSnapshotSha = null;
        document.getElementById("live-feedback-box")?.classList.add("hidden");
        document.getElementById("live-ct-result")?.classList.add("hidden");
        showToast("Đã reset toàn bộ Demo về trạng thái sạch ban đầu (Champion V6)", "success");
        await refreshMlopsPortal();
      } catch (err) {
        showToast(err.message, "error");
      }
    })
  );
}

export async function initMlopsPortal() {
  renderMlopsComparePresets();
  bindMlopsEvents();
  const initialHash = window.location.hash.replace(/^#/, "");
  switchMlopsSubView(initialHash === "live" ? "live" : "evidence", { updateHash: false });
  await refreshMlopsPortal();
}
