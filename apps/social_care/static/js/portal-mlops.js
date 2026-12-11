import { renderHistory6000Svg } from "./charts.js";
import { icon } from "./icons.js";
import {
  apiJson,
  authorInitials,
  avatarBg,
  escapeHtml,
  formatPct,
  formatShortTimestamp,
  openNotificationsModal,
  renderEmptyState,
  showToast,
  startLoadingWithColdStart,
} from "./utils.js";

const MLOPS_COMPARE_PRESETS = [
  { label: "Hành lý xách tay (V6 mới)", text: "Hành lý xách tay đi Đà Nẵng được mang tối đa mấy kg?" },
  { label: "Restaurant booking (V5 mới)", text: "Does your coastal restaurant accept reservations for tonight?" },
  { label: "Thẻ bị từ chối (V5 mới)", text: "Thẻ của tôi vừa bị từ chối thanh toán khi đặt vé!" },
  { label: "Tra đơn hàng (V5 mới)", text: "Kiểm tra giúp mình trạng thái đơn hàng vừa đặt với." },
  { label: "Đặt khách sạn (OOD với V6)", text: "Tìm giúp mình phòng khách sạn có đánh giá tốt gần biển Đà Nẵng" },
];

const state = {
  activeSubView: "evidence", // 'evidence' | 'versions' | 'live'
  health: null,
  history: null,
  versionsPayload: null,
  lastNotifPayload: null,
  lastSeenNotifId: null,
  selectedCycleSeq: null,
  lastSnapshotSha: null,
  schedulerPollTimer: null,
  globalPollTimer: null,
  lastProgressStatus: null,
  activeTrainingDataModal: null,
};

function switchMlopsSubView(view, { updateHash = true } = {}) {
  const normalized = ["evidence", "versions", "live"].includes(view) ? view : "evidence";
  state.activeSubView = normalized;

  document.querySelectorAll("[data-mlops-subview]").forEach((btn) => {
    const active = btn.dataset.mlopsSubview === normalized;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  ["evidence", "versions", "live"].forEach((key) => {
    document.getElementById(`mlops-pane-${key}`)?.classList.toggle("hidden", normalized !== key);
  });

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
  const mlflowModelsLink = document.getElementById("mlflow-models-link");

  if (pill) {
    pill.className = `pill ${alias === "v0" ? "pill-v0" : alias === "v7_demo" ? "pill-v7" : "pill-champion"}`;
    const aliasLabel =
      alias === "v0"
        ? "Static V0"
        : alias === "v7_demo"
          ? `Live V7-demo (@champion v${srv.mlflow_champion_version || "?"})`
          : `Champion V6 (@champion v${srv.mlflow_champion_version || "7"})`;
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

  if (health.mlflow?.ui_url) {
    const uiBase = health.mlflow.ui_url.replace(/\/$/, "");
    if (mlflowLink) mlflowLink.href = uiBase;
    if (mlflowModelsLink) {
      mlflowModelsLink.href = `${uiBase}/#/models/${encodeURIComponent(health.mlflow.model_name || "intent-classifier")}`;
    }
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

  const inspectRef = cycle.mlflow_model_version || cycle.candidate_version;
  drawer.innerHTML = `
    <div class="card-header" style="margin-bottom:8px;">
      <div>
        <strong>Chi tiết 5 cổng G1–G5 · Mốc ${cycle.sequence} (${escapeHtml(cycle.candidate_version)})</strong>
        <div class="muted-sm">OOD delta LCB: <strong>${(Number(cycle.ood_delta_lower) * 100).toFixed(3)} điểm %</strong> · SHA-256: <code>${escapeHtml((cycle.decision_sha256 || "pre-continuation").slice(0, 16))}</code></div>
      </div>
      <div class="portal-nav-pills">
        <button type="button" class="btn btn-xs btn-outline" data-inspect-training-data="${escapeHtml(inspectRef)}">
          ${icon("database", 12)} Xem dữ liệu train thêm (+${Number(cycle.new_intents || 0)} intents)
        </button>
        ${cycle.mlflow_run_url ? `<a class="btn btn-xs btn-primary" href="${escapeHtml(cycle.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 12)} Mở Run trên MLflow UI</a>` : ""}
      </div>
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
          <th>Dữ liệu &amp; MLflow</th>
        </tr>
      </thead>
      <tbody>
        ${cycles
          .map((c) => {
            const inspectRef = c.mlflow_model_version || c.candidate_version;
            return `
            <tr class="clickable-row ${state.selectedCycleSeq === c.sequence ? "selected-row" : ""}" data-cycle-seq="${c.sequence}">
              <td><strong>${c.sequence}</strong></td>
              <td><code>${escapeHtml(c.candidate_version)}</code></td>
              <td>${c.old_intents} + ${c.new_intents} = <strong>${c.total_intents}</strong></td>
              <td>${formatPct(c.old_champion_f1)} → ${formatPct(c.old_candidate_f1)}</td>
              <td><strong>${formatPct(c.new_candidate_f1)}</strong></td>
              <td>${formatPct(c.ood_champion_f1)} → ${formatPct(c.ood_candidate_f1)}</td>
              <td><span class="badge ${c.accepted ? "badge-green" : "badge-red"}">${c.accepted ? "✓ PROMOTED" : "✕ REJECTED (G4)"}</span></td>
              <td>
                <div class="portal-nav-pills">
                  <button type="button" class="btn btn-xs btn-outline" data-inspect-training-data="${escapeHtml(inspectRef)}">
                    ${icon("database", 11)} Dữ liệu
                  </button>
                  ${
                    c.mlflow_run_url
                      ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(c.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} Run</a>`
                      : ""
                  }
                </div>
              </td>
            </tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;
}

function renderMlflowVersionsTable(versionsPayload) {
  state.versionsPayload = versionsPayload;
  const versions = versionsPayload?.versions || [];
  const badge = document.getElementById("mlops-versions-count-badge");
  if (badge) {
    badge.textContent = `${versions.length} phiên bản`;
  }

  const wrap = document.getElementById("mlflow-versions-table-wrap");
  if (!wrap) return;
  if (!versions.length) {
    wrap.innerHTML = renderEmptyState(
      "database",
      "Chưa đọc được danh sách phiên bản từ MLflow",
      "Kiểm tra kết nối MLflow Tracking Server hoặc nhấn Làm mới."
    );
    return;
  }

  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>MLflow Version</th>
          <th>Tên mô hình &amp; Nguồn</th>
          <th>Trạng thái</th>
          <th>Dữ liệu đã train thêm</th>
          <th>Thao tác</th>
        </tr>
      </thead>
      <tbody>
        ${versions
          .map((v) => {
            const aliasBadges = (v.aliases || [])
              .map((a) => {
                const cls = a === "champion" ? "badge-green" : a === "rollback" ? "badge-blue" : "badge-neutral";
                return `<span class="badge ${cls}">@${escapeHtml(a)}</span>`;
              })
              .join(" ");

            const gateClass =
              v.gate_status === "PROMOTED"
                ? "badge-green"
                : v.gate_status === "BASELINE"
                  ? "badge-blue"
                  : "badge-red";
            const isBaseline = v.training_data_context === "baseline_stage0";
            const intentsPreview = (v.added_intents || []).slice(0, 4);
            const extraIntentsCount = Math.max(0, (v.added_intents || []).length - intentsPreview.length);
            const intentsHtml = intentsPreview.length
              ? `<div class="intent-chip-list">
                  ${intentsPreview.map((lbl) => `<span class="intent-mini-chip">${escapeHtml(lbl)}</span>`).join("")}
                  ${extraIntentsCount > 0 ? `<span class="intent-mini-chip chip-more">+${extraIntentsCount} nữa</span>` : ""}
                </div>`
              : `<span class="muted-sm">—</span>`;

            const datasetTag =
              Array.isArray(v.datasets) && v.datasets.length
                ? `<div class="muted-sm mono">MLflow Dataset: ${escapeHtml(v.datasets[0].name)}</div>`
                : "";
            const reviewersLine = v.reviewers_summary
              ? `<div class="version-reviewers-line">${icon("users", 11)} <span>Người duyệt: <strong>${escapeHtml(v.reviewers_summary)}</strong></span></div>`
              : "";

            return `
              <tr class="${v.is_champion ? "version-row-champion" : ""}">
                <td>
                  <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                    <strong>v${escapeHtml(v.version)}</strong>
                    ${aliasBadges}
                  </div>
                  ${v.sequence_trigger ? `<div class="muted-sm">Mốc req ${escapeHtml(v.sequence_trigger)}</div>` : ""}
                </td>
                <td>
                  <code>${escapeHtml(v.source_model_version)}</code>
                  <div class="muted-sm">${escapeHtml(v.ingestion_mode || "")}</div>
                </td>
                <td>
                  <span class="badge ${gateClass}">${escapeHtml(v.gate_status)}</span>
                  ${v.failed_gates && v.failed_gates !== "none" ? `<div class="muted-sm text-rose">${escapeHtml(v.failed_gates)}</div>` : ""}
                </td>
                <td>
                  <div>
                    <strong>${isBaseline ? "Baseline:" : "+"} ${Number(v.added_sample_count || 0).toLocaleString("vi-VN")} mẫu</strong>
                    <span class="muted-sm">(${Number(v.added_intent_count || 0)} intents${v.replay_sample_count ? ` · +${Number(v.replay_sample_count)} Replay R10` : ""})</span>
                  </div>
                  ${intentsHtml}
                  ${reviewersLine}
                  ${datasetTag}
                </td>
                <td>
                  <div class="portal-nav-pills">
                    <button type="button" class="btn btn-xs btn-primary" data-inspect-training-data="${escapeHtml(v.version)}">
                      ${icon("database", 11)} Xem dữ liệu train thêm
                    </button>
                    ${
                      v.mlflow_run_url
                        ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(v.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} MLflow Run</a>`
                        : ""
                    }
                  </div>
                </td>
              </tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;
}

function getTdReviewerKey(row) {
  return String(row?.reviewed_by_email || row?.reviewed_by || "").trim();
}

function renderTrainingDataModalContent(
  data,
  { intentFilter = "ALL", reviewerFilter = "ALL", searchQuery = "", visibleLimit = 150 } = {}
) {
  const body = document.getElementById("training-data-modal-body");
  if (!body || !data) return;

  const allRows = Array.isArray(data.rows) ? data.rows : [];
  const intentCounts = data.intent_counts || {};
  const reviewers = Array.isArray(data.reviewers) ? data.reviewers : [];
  const q = searchQuery.trim().toLowerCase();

  let filtered = allRows;
  if (intentFilter && intentFilter !== "ALL") {
    filtered = filtered.filter((r) => r.label === intentFilter);
  }
  if (reviewerFilter && reviewerFilter !== "ALL") {
    filtered = filtered.filter((r) => getTdReviewerKey(r) === reviewerFilter);
  }
  if (q) {
    filtered = filtered.filter(
      (r) =>
        String(r.text || "").toLowerCase().includes(q) ||
        String(r.original_text || "").toLowerCase().includes(q) ||
        String(r.label || "").toLowerCase().includes(q) ||
        String(r.sample_id || "").toLowerCase().includes(q) ||
        String(r.reviewed_by || "").toLowerCase().includes(q) ||
        String(r.reviewed_by_email || "").toLowerCase().includes(q)
    );
  }

  const isBaseline = data.context === "baseline_stage0";
  const aliasHtml = (data.aliases || [])
    .map((a) => `<span class="badge ${a === "champion" ? "badge-green" : "badge-blue"}">@${escapeHtml(a)}</span>`)
    .join(" ");

  const intentPillsHtml = [
    `<button type="button" class="filter-pill ${intentFilter === "ALL" ? "active" : ""}" data-td-intent="ALL">Tất cả (${allRows.length})</button>`,
    ...Object.entries(intentCounts)
      .slice(0, 24)
      .map(
        ([lbl, cnt]) =>
          `<button type="button" class="filter-pill ${intentFilter === lbl ? "active" : ""}" data-td-intent="${escapeHtml(lbl)}">${escapeHtml(lbl)} (${cnt})</button>`
      ),
  ].join("");

  const reviewersBarHtml = reviewers.length
    ? `
      <div class="td-reviewers-strip" data-td-reviewers-summary="1">
        <div class="td-reviewers-label">${icon("users", 13)} <strong>Người duyệt dữ liệu (${reviewers.length} nhân viên):</strong></div>
        <div class="feed-filter-pills">
          <button type="button" class="filter-pill ${reviewerFilter === "ALL" ? "active" : ""}" data-td-reviewer="ALL">Tất cả người duyệt</button>
          ${reviewers
            .map((rv) => {
              const key = String(rv.reviewed_by_email || rv.reviewed_by || "").trim();
              const labelText = `${rv.reviewed_by}${rv.reviewed_by_email ? ` · ${rv.reviewed_by_email}` : ""} (${rv.sample_count})`;
              return `<button type="button" class="filter-pill ${reviewerFilter === key ? "active" : ""}" data-td-reviewer="${escapeHtml(key)}">${escapeHtml(labelText)}</button>`;
            })
            .join("")}
        </div>
      </div>`
    : "";

  const shownRows = filtered.slice(0, visibleLimit);
  const tableHtml = shownRows.length
    ? `
      <div class="table-wrap td-table-scroll">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Sample ID</th>
              <th>Nhãn Intent</th>
              <th>Nội dung câu huấn luyện</th>
              <th>Người duyệt &amp; Thời gian</th>
              <th>Nguồn &amp; Bảo mật</th>
            </tr>
          </thead>
          <tbody>
            ${shownRows
              .map((r, idx) => {
                const diffOrig =
                  r.original_text &&
                  r.text &&
                  r.original_text.trim().toLowerCase() !== r.text.trim().toLowerCase();
                const hasReviewer = Boolean(r.reviewed_by || r.reviewed_by_email || r.reviewed_at);
                const rName = String(r.reviewed_by || r.reviewed_by_email || "").trim();
                const reviewerCellHtml = hasReviewer
                  ? `
                    <div class="td-audit-cell">
                      <div class="td-audit-person">
                        <span class="audit-avatar audit-avatar-sm" style="background:${avatarBg(rName)}">${escapeHtml(authorInitials(rName))}</span>
                        <div>
                          <div class="td-audit-name">${escapeHtml(rName || "Chuyên viên CSKH")}</div>
                          ${r.reviewed_by_email ? `<div class="muted-sm mono">${escapeHtml(r.reviewed_by_email)}</div>` : ""}
                        </div>
                      </div>
                      ${
                        r.reviewed_at
                          ? `<div class="td-audit-time" title="${escapeHtml(r.reviewed_at)}">${icon("clock", 11)} ${escapeHtml(formatShortTimestamp(r.reviewed_at))}</div>`
                          : ""
                      }
                    </div>`
                  : `<div class="muted-sm">${isBaseline ? "Bộ dữ liệu gốc Stage-0" : "Lịch sử 6.000 req / Hệ thống"}</div>`;

                return `
                  <tr>
                    <td class="muted-sm">${idx + 1}</td>
                    <td><code>${escapeHtml(r.sample_id || "-")}</code></td>
                    <td><span class="badge badge-brand">${escapeHtml(r.label)}</span></td>
                    <td>
                      <div style="font-weight:500;">${escapeHtml(r.text)}</div>
                      ${diffOrig ? `<div class="muted-sm">Gốc: ${escapeHtml(r.original_text)}</div>` : ""}
                    </td>
                    <td>${reviewerCellHtml}</td>
                    <td>
                      <div class="muted-sm">${escapeHtml(r.source || "hitl_confirmed")}</div>
                      <span class="badge badge-pii">${r.pii_redacted !== false ? "PII sạch" : "Cần rà"}</span>
                    </td>
                  </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>
      ${
        filtered.length > visibleLimit
          ? `<div style="margin-top:10px;text-align:center;">
              <button type="button" class="btn btn-xs btn-outline" id="btn-td-load-more">
                Hiển thị thêm (${shownRows.length} / ${filtered.length} câu)
              </button>
            </div>`
          : ""
      }`
    : renderEmptyState(
        "database",
        "Không có câu huấn luyện nào khớp bộ lọc",
        "Thử đổi bộ lọc intent, người duyệt hoặc xóa từ khóa tìm kiếm."
      );

  body.innerHTML = `
    <div class="modal-body">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
            <h3 class="modal-title" style="margin:0;">
              ${icon("database", 16)} Dữ liệu ${isBaseline ? "huấn luyện gốc (Stage-0)" : "đã train thêm"} · MLflow v${escapeHtml(data.version)}
            </h3>
            ${aliasHtml}
            <span class="badge ${data.gate_status === "PROMOTED" ? "badge-green" : data.gate_status === "BASELINE" ? "badge-blue" : "badge-red"}">${escapeHtml(data.gate_status || "")}</span>
          </div>
          <p class="muted-sm">
            Model: <code>${escapeHtml(data.source_model_version)}</code> · Dataset MLflow: <code>${escapeHtml(data.dataset_name || "")}</code>
            ${data.snapshot_sha256 ? ` · SHA-256: <code>${escapeHtml(data.snapshot_sha256.slice(0, 16))}</code>` : ""}
          </p>
        </div>
        <div class="portal-nav-pills">
          <button type="button" class="btn btn-xs btn-outline" id="btn-td-export-csv">${icon("download", 12)} Tải CSV</button>
          ${data.mlflow_run_url ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(data.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 12)} MLflow Artifacts</a>` : ""}
          <button type="button" class="btn btn-xs btn-outline" id="btn-close-td-modal">${icon("x", 13)} Đóng</button>
        </div>
      </div>

      <div class="td-summary-strip">
        <div class="td-stat">
          <span class="muted-sm">${isBaseline ? "Tổng mẫu Stage-0" : "Số câu train thêm"}</span>
          <strong>${allRows.length.toLocaleString("vi-VN")} câu</strong>
        </div>
        <div class="td-stat">
          <span class="muted-sm">${isBaseline ? "Số intent gốc" : "Số intent mới thêm"}</span>
          <strong>${(data.added_intents || []).length} intents</strong>
        </div>
        <div class="td-stat">
          <span class="muted-sm">Replay R10 (Chống quên)</span>
          <strong>${Number(data.replay_sample_count || 0).toLocaleString("vi-VN")} mẫu</strong>
        </div>
        <div class="td-stat">
          <span class="muted-sm">Người duyệt / Nguồn</span>
          <strong>${reviewers.length ? `${reviewers.length} nhân viên HITL` : isBaseline ? "Stage-0 Baseline" : "Lịch sử 6.000 req"}</strong>
        </div>
      </div>

      ${reviewersBarHtml}

      <div class="td-filter-bar">
        <div class="feed-filter-pills td-intent-pills">${intentPillsHtml}</div>
        <div class="feed-search-wrap feed-search-wide">
          ${icon("info", 13)}
          <input type="search" id="td-search-input" value="${escapeHtml(searchQuery)}" placeholder="Tìm câu huấn luyện, nhãn intent, người duyệt, sample_id..." />
        </div>
      </div>

      ${tableHtml}
    </div>
  `;
}

function downloadTrainingDataCsv(data) {
  const rows = Array.isArray(data?.rows) ? data.rows : [];
  if (!rows.length) return;
  const cols = [
    "sample_id",
    "label",
    "domain",
    "text",
    "original_text",
    "source",
    "reviewed_by",
    "reviewed_by_email",
    "reviewed_at",
    "pii_redacted",
    "consent_verified",
  ];
  const escCsv = (val) => `"${String(val ?? "").replace(/"/g, '""')}"`;
  const lines = [
    cols.join(","),
    ...rows.map((r) => cols.map((k) => escCsv(r[k])).join(",")),
  ];
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `mlflow-v${data.version || "data"}-added-training-data.csv`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

async function openTrainingDataModal(versionRef) {
  const backdrop = document.getElementById("training-data-modal");
  const body = document.getElementById("training-data-modal-body");
  if (!backdrop || !body) return;

  backdrop.classList.remove("hidden");
  body.innerHTML = `<div class="modal-body"><div class="loading-hint"><span class="spinner"></span><span>Đang tải dữ liệu đã train thêm cho phiên bản ${escapeHtml(versionRef)}...</span></div></div>`;

  const closeModal = () => {
    backdrop.classList.add("hidden");
    state.activeTrainingDataModal = null;
    document.removeEventListener("keydown", onEsc);
  };
  const onEsc = (e) => {
    if (e.key === "Escape") closeModal();
  };
  document.addEventListener("keydown", onEsc);
  backdrop.onclick = (e) => {
    if (e.target === backdrop) closeModal();
  };

  try {
    const data = await apiJson(`/api/mlops/versions/${encodeURIComponent(versionRef)}/training-data`);
    state.activeTrainingDataModal = {
      data,
      intentFilter: "ALL",
      reviewerFilter: "ALL",
      searchQuery: "",
      visibleLimit: 150,
    };

    const redraw = () => {
      const m = state.activeTrainingDataModal;
      if (!m) return;
      renderTrainingDataModalContent(m.data, {
        intentFilter: m.intentFilter,
        reviewerFilter: m.reviewerFilter,
        searchQuery: m.searchQuery,
        visibleLimit: m.visibleLimit,
      });
      document.getElementById("btn-close-td-modal")?.addEventListener("click", closeModal);
      document.getElementById("btn-td-export-csv")?.addEventListener("click", () => downloadTrainingDataCsv(m.data));
      document.getElementById("btn-td-load-more")?.addEventListener("click", () => {
        m.visibleLimit += 200;
        redraw();
      });
      body.querySelectorAll("[data-td-intent]").forEach((btn) => {
        btn.addEventListener("click", () => {
          m.intentFilter = btn.dataset.tdIntent || "ALL";
          m.visibleLimit = 150;
          redraw();
        });
      });
      body.querySelectorAll("[data-td-reviewer]").forEach((btn) => {
        btn.addEventListener("click", () => {
          m.reviewerFilter = btn.dataset.tdReviewer || "ALL";
          m.visibleLimit = 150;
          redraw();
        });
      });
      const searchEl = document.getElementById("td-search-input");
      searchEl?.addEventListener("input", (e) => {
        m.searchQuery = e.target.value || "";
        m.visibleLimit = 150;
        const pos = e.target.selectionStart || m.searchQuery.length;
        redraw();
        const nextInput = document.getElementById("td-search-input");
        if (nextInput) {
          nextInput.focus();
          nextInput.setSelectionRange(pos, pos);
        }
      });
    };

    redraw();
  } catch (err) {
    body.innerHTML = `
      <div class="modal-body">
        <div class="card-header">
          <h3 class="modal-title" style="margin:0;">Không tải được dữ liệu train thêm</h3>
          <button type="button" class="btn btn-xs btn-outline" id="btn-close-td-err">Đóng</button>
        </div>
        <p class="text-rose">${escapeHtml(err.message)}</p>
      </div>`;
    document.getElementById("btn-close-td-err")?.addEventListener("click", closeModal);
  }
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
  const versionsByVer = new Map();
  for (const v of state.versionsPayload?.versions || []) {
    versionsByVer.set(String(v.version), v);
    if (v.mlflow_run_id) versionsByVer.set(String(v.mlflow_run_id), v);
  }
  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Cycle ID</th>
          <th>Chế độ</th>
          <th>Kịch bản</th>
          <th>Intents mới &amp; Người duyệt</th>
          <th>Kết quả</th>
          <th>Dữ liệu &amp; MLflow</th>
        </tr>
      </thead>
      <tbody>
        ${liveCycles
          .slice(0, 15)
          .map((c) => {
            const inspectRef = c.mlflow_model_version || c.mlflow_run_id || c.cycle_id;
            const matchedVer =
              versionsByVer.get(String(c.mlflow_model_version || "")) ||
              versionsByVer.get(String(c.mlflow_run_id || "")) ||
              null;
            const revLine = matchedVer?.reviewers_summary
              ? `<div class="version-reviewers-line">${icon("users", 11)} <span>Duyệt bởi: <strong>${escapeHtml(matchedVer.reviewers_summary)}</strong></span></div>`
              : "";
            return `
            <tr>
              <td><code>${escapeHtml(c.cycle_id)}</code></td>
              <td>${escapeHtml(c.cycle_mode)}</td>
              <td>${escapeHtml(c.scenario)}</td>
              <td>
                <div><strong>${escapeHtml((c.new_intents || []).join(", "))}</strong> (${c.new_sample_count} + ${c.replay_sample_count} R10)</div>
                ${revLine}
              </td>
              <td><span class="badge ${c.accepted ? "badge-green" : c.scenario === "snapshot_only" ? "badge-blue" : "badge-red"}">${c.scenario === "snapshot_only" ? "SNAPSHOT" : c.accepted ? (c.cycle_mode === "kaggle_2x_t4" ? "✓ PROMOTED (2xT4)" : "✓ ĐỔI CHAMPION") : "✕ GIỮ CHAMPION"}</span></td>
              <td>
                <div class="portal-nav-pills">
                  ${
                    c.scenario !== "snapshot_only"
                      ? `<button type="button" class="btn btn-xs btn-outline" data-inspect-training-data="${escapeHtml(inspectRef)}">${icon("database", 11)} Dữ liệu</button>`
                      : ""
                  }
                  ${
                    c.mlflow_run_id
                      ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(`${uiBase}/#/experiments/${expId}/runs/${c.mlflow_run_id}`)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} Run ${escapeHtml(c.mlflow_run_id.slice(0, 8))}</a>`
                      : `<span class="muted-sm">—</span>`
                  }
                </div>
              </td>
            </tr>`;
          })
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
          : "Vào /staff#review để CSKH duyệt từng câu OOD",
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

  const reviewersList = Array.isArray(payload.reviewers) ? payload.reviewers : [];
  const reviewersHtml = reviewersList.length
    ? `<div class="live-ct-reviewers">${icon("users", 12)} <span>Người duyệt dữ liệu huấn luyện:</span> ${reviewersList
        .map(
          (rv) =>
            `<span class="reviewer-mini-chip">${escapeHtml(rv.reviewed_by)}${rv.reviewed_by_email ? ` (${escapeHtml(rv.reviewed_by_email)})` : ""}: <strong>${Number(rv.sample_count || 0)} câu</strong></span>`
        )
        .join("")}</div>`
    : "";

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
    const verdictHtml = payload.accepted
      ? `<div class="ct-verdict-chip verdict-changed">${icon("award", 13)} <strong>ĐÃ THAY ĐỔI CHAMPION:</strong> ${escapeHtml(payload.previous_champion || "V6")} → <strong>${escapeHtml(payload.current_champion || `v${payload.mlflow_model_version}`)}</strong></div>`
      : `<div class="ct-verdict-chip verdict-unchanged">${icon("shield", 13)} <strong>CHƯA THAY ĐỔI CHAMPION:</strong> Bị chặn tại ${(payload.failed_gates || []).join(", ") || "Gate"} · Giữ nguyên <strong>${escapeHtml(payload.current_champion || "V6")}</strong></div>`;

    box.innerHTML = `
      <div class="card-header" style="margin-bottom:8px;">
        <strong>${escapeHtml(title)}</strong>
        <div class="portal-nav-pills">
          <span class="badge ${payload.accepted ? "badge-green" : "badge-red"}">${escapeHtml(payload.gate_status)}</span>
          ${
            payload.mlflow_model_version
              ? `<button type="button" class="btn btn-xs btn-primary" data-inspect-training-data="${escapeHtml(payload.mlflow_model_version)}">${icon("database", 11)} Xem dữ liệu train thêm</button>`
              : ""
          }
        </div>
      </div>
      ${verdictHtml}
      <div class="muted-sm">Candidate: <code>${escapeHtml(payload.candidate_version)}</code> · Snapshot SHA: <code>${escapeHtml(String(payload.snapshot_sha256 || "").slice(0, 16))}</code> · New intents: <strong>${escapeHtml((payload.new_intents || []).join(", "))}</strong></div>
      ${reviewersHtml}
      <div class="muted-sm">MLflow Run: <code>${escapeHtml(payload.mlflow_run_id)}</code> (v${escapeHtml(payload.mlflow_model_version)}) · Artifact dữ liệu: <code>${escapeHtml(payload.training_data_artifact || "training_data/added_training_data.csv")}</code> · <a href="${escapeHtml(payload.mlflow_run_url)}" target="_blank" rel="noopener noreferrer" class="text-brand" style="font-weight:700;">Mở Run trên MLflow UI ↗</a></div>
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
      ${reviewersHtml}
      ${filesHtml}
    `;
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

function renderRetrainAndChampionStatus(notifPayload) {
  state.lastNotifPayload = notifPayload;
  const progress = notifPayload?.retrain_progress || {};
  const notifications = Array.isArray(notifPayload?.notifications) ? notifPayload.notifications : [];
  const latestChamp = notifPayload?.latest_champion_event || null;
  const srv = notifPayload?.serving_state || state.health?.serving_state || {};

  const isRunning = progress.status === "running" || Boolean(progress.active);
  const isError = progress.status === "error" || progress.status === "failed";

  // 1) Update Topbar Notification Bell & Runtime Strip Pills
  const notifBadge = document.getElementById("mlops-notif-badge");
  if (notifBadge) {
    notifBadge.textContent = String(notifications.length);
    notifBadge.className = `badge ${isRunning ? "badge-blue" : notifications.length > 0 ? "badge-brand" : "badge-neutral"}`;
  }

  const retrainPill = document.getElementById("mlops-retrain-status-pill");
  if (retrainPill) {
    if (isRunning) {
      retrainPill.className = "pill pill-v7 pill-pulsing";
      retrainPill.innerHTML = `<span class="status-dot"></span> Đang Retrain (${Number(progress.percent || 0).toFixed(0)}%)`;
    } else if (isError) {
      retrainPill.className = "pill pill-v0";
      retrainPill.innerHTML = `<span class="status-dot"></span> Retrain gặp lỗi`;
    } else if (progress.status === "completed") {
      retrainPill.className = "pill pill-champion";
      retrainPill.innerHTML = `<span class="status-dot"></span> Retrain hoàn tất`;
    } else {
      retrainPill.className = "pill pill-neutral";
      retrainPill.textContent = "Retrain: Sẵn sàng";
    }
  }

  const champPill = document.getElementById("mlops-champion-change-pill");
  if (champPill) {
    if (latestChamp) {
      if (latestChamp.event_type === "CHAMPION_PROMOTED") {
        champPill.className = "pill pill-champion";
        champPill.innerHTML = `<span class="status-dot"></span> ✓ Đã đổi Champion (v${escapeHtml(latestChamp.mlflow_model_version || "?")})`;
      } else if (latestChamp.event_type === "CHAMPION_ROLLBACK") {
        champPill.className = "pill pill-v7";
        champPill.innerHTML = `<span class="status-dot"></span> ↩ Đã Rollback Champion (v${escapeHtml(latestChamp.mlflow_model_version || "7")})`;
      } else {
        champPill.className = "pill pill-v0";
        champPill.innerHTML = `<span class="status-dot"></span> Chưa đổi Champion (Giữ nguyên)`;
      }
    } else {
      champPill.className = "pill pill-neutral";
      champPill.textContent = `Champion: Chưa thay đổi (v${srv.mlflow_champion_version || "7"})`;
    }
  }

  // 2) Live Retrain Progress Card (#kaggle-live-progress-card)
  const card = document.getElementById("kaggle-live-progress-card");
  if (card) {
    if (!isRunning && !isError && !(progress.status === "completed" && progress.kaggle_training_ref)) {
      card.classList.add("hidden");
    } else {
      card.classList.remove("hidden");
      const isPromoted = progress.gate_status === "PROMOTED";
      const pct = Math.max(0, Math.min(100, Number(progress.percent || 0)));
      const gpuCount = Number(progress.gpu_count || 1);
      const isKaggle = progress.pipeline_kind === "kaggle_2x_t4" || Boolean(progress.kaggle_training_ref);
      const kickerText = isKaggle
        ? "ĐANG CHẠY RETRAIN · KAGGLE 2x TESLA T4 GPU CONTINUAL PIPELINE"
        : progress.pipeline_kind === "auto_scheduler"
          ? "ĐANG CHẠY RETRAIN TỰ ĐỘNG · AUTO-SCHEDULER CONTINUAL PIPELINE"
          : "ĐANG CHẠY RETRAIN · LIVE CONTINUAL TRAINING & QUALITY GATES";
      const hardwareLabel = isKaggle
        ? `${gpuCount}x ${progress.gpu_name || "Tesla T4"} (DDP world_size=${progress.world_size || gpuCount})`
        : progress.gpu_name || "Live CT Pipeline";
      const toneClass = isError ? "badge-red" : isRunning ? "badge-blue" : isPromoted ? "badge-green" : "badge-amber";
      const toneText = isError
        ? "LỖI RETRAIN"
        : isRunning
          ? `ĐANG RETRAIN · BƯỚC ${progress.step_index || 1}/${progress.total_steps || 4}`
          : isPromoted
            ? "✓ HOÀN TẤT & ĐÃ ĐỔI CHAMPION"
            : "HOÀN TẤT · GIỮ NGUYÊN CHAMPION";

      const metricsHtml =
        progress.metrics && Object.keys(progress.metrics).length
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
            <div class="kaggle-progress-kicker">
              ${isRunning ? '<span class="pulse-dot"></span> ' : ""}${escapeHtml(kickerText)}
            </div>
            <h2 style="margin:3px 0 0;">${escapeHtml(progress.step_label || "Đang tiến hành Retrain mô hình...")}</h2>
          </div>
          <div class="kaggle-progress-badges">
            <span class="badge badge-neutral">${escapeHtml(hardwareLabel)}</span>
            <span class="badge ${toneClass}">${escapeHtml(toneText)}</span>
          </div>
        </div>
        <div class="kaggle-bar-wrap">
          <div class="kaggle-bar-track">
            <div class="kaggle-bar-fill ${isRunning ? "fill-running" : isError ? "fill-error" : isPromoted ? "fill-success" : ""}" style="width:${pct.toFixed(1)}%"></div>
          </div>
          <span class="kaggle-bar-pct">${pct.toFixed(1)}%</span>
        </div>
        <div class="kaggle-progress-meta">
          <div><strong>Chi tiết tiến trình:</strong> ${escapeHtml(progress.detail || "Đang xử lý...")}</div>
          <div class="kaggle-time-row">
            <span>Đã chạy: <strong>${formatDurationMinutes(progress.elapsed_sec || 0)}</strong></span>
            ${isRunning ? `<span>· Ước tính còn lại: <strong>${formatDurationMinutes(progress.eta_sec)}</strong></span>` : ""}
            ${Array.isArray(progress.new_intents) && progress.new_intents.length ? `<span>· Intents mới: <strong>${escapeHtml(progress.new_intents.join(", "))}</strong> (${Number(progress.new_sample_count || 0)} mẫu)</span>` : ""}
            ${progress.kaggle_training_ref ? `<span>· Kernel: <code>${escapeHtml(progress.kaggle_training_ref)}</code></span>` : ""}
          </div>
          ${metricsHtml}
        </div>
      `;
    }
  }

  // 3) Dedicated Champion Change / Unchanged Notification Banner (#champion-change-banner)
  const champBanner = document.getElementById("champion-change-banner");
  if (!champBanner) return;

  if (latestChamp) {
    const isPromoted = latestChamp.event_type === "CHAMPION_PROMOTED";
    const isRollback = latestChamp.event_type === "CHAMPION_ROLLBACK";
    const changed = Boolean(latestChamp.champion_changed);
    const toneCls = isPromoted ? "champ-banner-promoted" : isRollback ? "champ-banner-rollback" : "champ-banner-unchanged";
    const verdictBadge = isPromoted
      ? `<span class="badge badge-green">${icon("award", 12)} ĐÃ THAY ĐỔI CHAMPION</span>`
      : isRollback
        ? `<span class="badge badge-blue">${icon("rotateCcw", 12)} ĐÃ ROLLBACK CHAMPION</span>`
        : `<span class="badge badge-amber">${icon("shield", 12)} CHƯA THAY ĐỔI CHAMPION</span>`;

    const inspectBtn =
      latestChamp.mlflow_model_version && !isRollback
        ? `<button type="button" class="btn btn-xs btn-primary" data-inspect-training-data="${escapeHtml(latestChamp.mlflow_model_version)}">${icon("database", 12)} Xem dữ liệu train thêm</button>`
        : "";
    const runLink = latestChamp.mlflow_run_url
      ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(latestChamp.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 12)} MLflow Run</a>`
      : "";

    champBanner.className = `card champion-status-banner ${toneCls}`;
    champBanner.innerHTML = `
      <div class="champ-banner-left">
        <div class="champ-banner-top">
          ${verdictBadge}
          <strong>${escapeHtml(latestChamp.title || "")}</strong>
          <span class="muted-sm">· ${escapeHtml(formatShortTimestamp(latestChamp.created_at))}</span>
        </div>
        <div class="champ-banner-msg">${escapeHtml(latestChamp.message || "")}</div>
        <div class="champ-banner-diff muted-sm">
          <span>Champion trước: <strong>${escapeHtml(latestChamp.previous_champion || "V6")}</strong></span>
          <span>→</span>
          <span>Champion hiện tại: <strong>${escapeHtml(latestChamp.current_champion || "V6")}</strong></span>
          <span>· Thay đổi Champion: <strong>${changed ? "CÓ" : "KHÔNG (Giữ nguyên)"}</strong></span>
        </div>
      </div>
      <div class="champ-banner-actions">
        ${inspectBtn}
        ${runLink}
        <button type="button" class="btn btn-xs btn-outline" data-open-notif-center="1">${icon("bell", 12)} Lịch sử (${notifications.length})</button>
      </div>
    `;
  } else {
    const aliasLabel = String(srv.active_alias || "v6").toUpperCase();
    const mvLabel = srv.mlflow_champion_version || "7";
    const intentsCount = Number(srv.intent_count || 117);
    champBanner.className = "card champion-status-banner champ-banner-idle";
    champBanner.innerHTML = `
      <div class="champ-banner-left">
        <div class="champ-banner-top">
          <span class="badge badge-neutral">${icon("shieldCheck", 12)} CHƯA THAY ĐỔI CHAMPION</span>
          <strong>Champion hiện tại: ${escapeHtml(aliasLabel)} (MLflow v${escapeHtml(mvLabel)} · ${intentsCount} intents)</strong>
        </div>
        <div class="muted-sm">
          Chưa có phiên Retrain nào diễn ra trong phiên demo này. Khi chạy Retrain (Bước 02A/02B, Auto-Scheduler hoặc Kaggle 2×T4), tiến trình trực tiếp và thông báo <strong>Đã thay đổi / Chưa thay đổi Champion</strong> sẽ hiển thị nổi bật tại đây.
        </div>
      </div>
      <div class="champ-banner-actions">
        <button type="button" class="btn btn-xs btn-outline" data-inspect-training-data="${escapeHtml(mvLabel)}">${icon("database", 12)} Xem dữ liệu v${escapeHtml(mvLabel)}</button>
        <button type="button" class="btn btn-xs btn-outline" data-open-notif-center="1">${icon("bell", 12)} Nhật ký thông báo</button>
      </div>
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
          showToast(`Auto-Scheduler đã cập nhật Champion sang ${health.serving_state?.active_alias}!`, "success");
          await refreshMlopsPortal();
        } else {
          const [hist, trigger, notifData] = await Promise.all([
            apiJson("/api/mlops/history-6000"),
            apiJson("/api/mlops/trigger-status"),
            apiJson("/api/mlops/notifications").catch(() => null),
          ]);
          renderHistory6000(hist);
          renderTriggerStatus(trigger);
          if (notifData) renderRetrainAndChampionStatus(notifData);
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

function startGlobalNotificationPolling() {
  if (state.globalPollTimer) return;
  state.globalPollTimer = setInterval(async () => {
    if (document.visibilityState !== "visible") return;
    try {
      const notifData = await apiJson("/api/mlops/notifications");
      const progress = notifData.retrain_progress || {};
      const prevStatus = state.lastProgressStatus;
      state.lastProgressStatus = progress.status || "idle";

      const latest = (notifData.notifications || [])[0] || null;
      const isNewNotif = latest && state.lastSeenNotifId && latest.notification_id !== state.lastSeenNotifId;
      if (latest) state.lastSeenNotifId = latest.notification_id;

      renderRetrainAndChampionStatus(notifData);

      if ((prevStatus === "running" && progress.status !== "running") || isNewNotif) {
        if (latest && latest.event_type !== "RETRAIN_STARTED") {
          showToast(
            latest.title || "Cập nhật trạng thái Champion",
            latest.champion_changed ? "success" : "info"
          );
        }
        await refreshMlopsPortal();
      }
    } catch {
      // Ignore transient poll errors
    }
  }, 3000);
}

export async function refreshMlopsPortal() {
  const [health, history, trigger, obs, versions, notifData] = await Promise.all([
    apiJson("/api/health"),
    apiJson("/api/mlops/history-6000"),
    apiJson("/api/mlops/trigger-status"),
    apiJson("/api/mlops/observability").catch(() => null),
    apiJson("/api/mlops/versions").catch(() => null),
    apiJson("/api/mlops/notifications").catch(() => null),
  ]);
  renderMlopsTopBar(health);
  if (versions) renderMlflowVersionsTable(versions);
  renderHistory6000(history);
  renderTriggerStatus(trigger);
  if (obs) renderObservabilityGrid(obs);
  if (notifData) {
    state.lastProgressStatus = notifData.retrain_progress?.status || "idle";
    const latest = (notifData.notifications || [])[0];
    if (latest && !state.lastSeenNotifId) state.lastSeenNotifId = latest.notification_id;
    renderRetrainAndChampionStatus(notifData);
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

async function runLiveGateWithProgress(scenario, title) {
  // Show immediate "Retrain in progress" banner and poll backend live stages while running!
  renderRetrainAndChampionStatus({
    ...(state.lastNotifPayload || {}),
    retrain_progress: {
      status: "running",
      active: true,
      pipeline_kind: "live_fast_ct",
      step_index: 1,
      total_steps: 4,
      step_label: "Đang khởi tạo chu kỳ Retrain & đóng gói Immutable Snapshot...",
      percent: 14.0,
      gpu_name: "Live CT Fast-Backend (Staging)",
      elapsed_sec: 0,
      eta_sec: 2.5,
      detail: "Đang khóa dữ liệu mới đã duyệt và kiểm định 5 cổng G1–G5...",
    },
  });

  const fastPoll = setInterval(async () => {
    try {
      const notifData = await apiJson("/api/mlops/notifications");
      renderRetrainAndChampionStatus(notifData);
    } catch {
      // ignore transient poll
    }
  }, 350);

  try {
    const res = await apiJson("/api/mlops/cycle/run-gate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        scenario,
        cycle_mode: "manual_step",
        snapshot_sha256: state.lastSnapshotSha,
        step_delay_seconds: 0.65,
      }),
    });
    renderLiveCtResult(title, res);
    if (res.notification?.notification_id) {
      state.lastSeenNotifId = res.notification.notification_id;
    }
    showToast(
      res.champion_changed
        ? `✓ ĐÃ THAY ĐỔI CHAMPION → MLflow v${res.mlflow_model_version}! Quay lại Cổng Khách hàng (/) để kiểm chứng ngay.`
        : `🛡️ CHƯA THAY ĐỔI CHAMPION — Cổng ${(res.failed_gates || []).join(", ") || "G4"} đã chặn bản candidate, giữ nguyên Production!`,
      res.champion_changed ? "success" : "info"
    );
    await refreshMlopsPortal();
  } finally {
    clearInterval(fastPoll);
  }
}

function bindMlopsEvents() {
  document.querySelectorAll("[data-mlops-subview]").forEach((btn) => {
    btn.addEventListener("click", () => switchMlopsSubView(btn.dataset.mlopsSubview));
  });

  window.addEventListener("hashchange", () => {
    const hash = window.location.hash.replace(/^#/, "");
    if (["live", "evidence", "versions"].includes(hash)) {
      switchMlopsSubView(hash, { updateHash: false });
    }
  });

  document.getElementById("btn-mlops-refresh")?.addEventListener("click", async () => {
    try {
      await refreshMlopsPortal();
      showToast("Đã đồng bộ lại trạng thái MLOps & MLflow", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("btn-refresh-versions")?.addEventListener("click", async () => {
    try {
      const versions = await apiJson("/api/mlops/versions");
      renderMlflowVersionsTable(versions);
      showToast("Đã cập nhật danh sách phiên bản MLflow", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  const openNotifHandler = async () => {
    try {
      const payload = await apiJson("/api/mlops/notifications");
      renderRetrainAndChampionStatus(payload);
      openNotificationsModal(payload, { onInspectVersion: openTrainingDataModal });
    } catch (err) {
      showToast(err.message, "error");
    }
  };
  document.getElementById("btn-mlops-notifications")?.addEventListener("click", openNotifHandler);

  // Global event delegation inside #portal-mlops for "Xem dữ liệu train thêm" & Notification Center triggers
  document.getElementById("portal-mlops")?.addEventListener("click", (e) => {
    const inspectBtn = e.target.closest("[data-inspect-training-data]");
    if (inspectBtn) {
      e.stopPropagation();
      const ref = inspectBtn.dataset.inspectTrainingData;
      if (ref) openTrainingDataModal(ref);
      return;
    }
    if (e.target.closest("[data-open-notif-center]")) {
      openNotifHandler();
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
    if (e.target.closest("a") || e.target.closest("button")) return;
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
          `Đã nạp ${res.processed_count} câu test chuẩn CLINC150 (${res.ood_count} OOD) — đã đạt cửa sổ 250 & Drift ≥ 8%! Mời qua /staff#review duyệt từng câu OOD.`,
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

  // 4-step Live CT buttons with live progress & Champion change notifications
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
        await runLiveGateWithProgress("reject_g4", "Bước 02A: Kiểm định G1–G5 (Kịch bản Suy thoái OOD)");
      } catch (err) {
        showToast(err.message, "error");
        await refreshMlopsPortal();
      }
    })
  );

  document.getElementById("btn-ct-promote")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        await runLiveGateWithProgress("promote_pass", "Bước 02B: Kiểm định G1–G5 (Đạt chuẩn & Auto-Promote)");
      } catch (err) {
        showToast(err.message, "error");
        await refreshMlopsPortal();
      }
    })
  );

  document.getElementById("btn-ct-rollback")?.addEventListener("click", (e) =>
    runWithButtonLock(e.currentTarget, async () => {
      try {
        const res = await apiJson("/api/mlops/rollback", { method: "POST" });
        if (res.notification?.notification_id) {
          state.lastSeenNotifId = res.notification.notification_id;
        }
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
        state.lastSeenNotifId = null;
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
  switchMlopsSubView(
    ["live", "versions", "evidence"].includes(initialHash) ? initialHash : "evidence",
    { updateHash: false }
  );
  await refreshMlopsPortal();
  startGlobalNotificationPolling();
}
