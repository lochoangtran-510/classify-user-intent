import { renderDemoWindowsSvg } from "./charts.js";
import { icon } from "./icons.js";
import {
  apiJson,
  authorInitials,
  avatarBg,
  escapeHtml,
  formatPct,
  formatShortTimestamp,
  getCurrentAuthUser,
  openNotificationsModal,
  openSwitchAccountModal,
  renderEmptyState,
  renderRichCardsHtml,
  showToast,
} from "./utils.js";

const COMMON_INTENT_SUGGESTIONS = [
  "book_hotel",
  "exchange_rate",
  "international_fees",
  "transfer",
  "account_blocked",
  "confirm_reservation",
  "bill_due",
  "credit_limit_change",
  "calories",
  "timezone",
];

const state = {
  activeSubView: "ops", // 'ops' | 'review' | 'tickets' | 'analytics'
  staffFilter: "ALL",
  staffSearchQuery: "",
  staffMessages: [],
  loadedOnce: false,
  openReplyCommentId: null,
  lastClustersPayload: null,
  selectedClusterId: "ALL", // 'ALL' or specific cluster_id
  reviewStatusFilter: "PENDING", // 'PENDING' | 'CONFIRMED' | 'DISMISSED' | 'ALL'
  reviewReviewerFilter: "ALL",
  reviewSearchQuery: "",
  reviewViewMode: "list", // 'list' | 'focus_card'
  focusItemIndex: 0,
  reviewFullscreen: false,
  currentUser: null,
  lastNotifPayload: null,
  lastSeenNotifId: null,
  dismissedBannerKey: null,
  notifPollTimer: null,
};

function syncReviewFocusMode() {
  const isReview = state.activeSubView === "review";
  document.body.classList.toggle("staff-review-focus-mode", isReview);
  if (!isReview && state.reviewFullscreen) {
    state.reviewFullscreen = false;
  }
  document.body.classList.toggle("staff-review-fullscreen", isReview && state.reviewFullscreen);

  const fsBtn = document.getElementById("btn-toggle-review-fullscreen");
  if (fsBtn) {
    fsBtn.innerHTML = state.reviewFullscreen
      ? `${icon("minimize", 13)} <span>Thu gọn</span>`
      : `${icon("maximize", 13)} <span>Toàn màn hình</span>`;
  }
}

function switchStaffSubView(view, { updateHash = true } = {}) {
  const normalized = ["ops", "review", "tickets", "analytics"].includes(view) ? view : "ops";
  state.activeSubView = normalized;
  document.querySelectorAll("[data-staff-subview]").forEach((btn) => {
    const active = btn.dataset.staffSubview === normalized;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  ["ops", "review", "tickets", "analytics"].forEach((key) => {
    document.getElementById(`staff-pane-${key}`)?.classList.toggle("hidden", key !== normalized);
  });
  syncReviewFocusMode();
  if (updateHash) {
    window.history.replaceState(null, "", `#${normalized}`);
  }
}

function renderStaffSkeletons() {
  const kpis = document.getElementById("care-kpis");
  if (kpis && !state.loadedOnce) {
    kpis.innerHTML = Array.from({ length: 4 })
      .map(() => `<div class="skeleton skeleton-kpi"></div>`)
      .join("");
  }
}

function renderStaffOmnichannelCard(c) {
  const isOod = Boolean(Number(c.is_ood));
  const isDm = c.channel === "private_dm";
  const redirected = Boolean(Number(c.privacy_redirected));
  const oodScore = Number(c.ood_score || 0);
  const oodThr = Math.max(Number(c.ood_threshold || 0.120858), 0.0001);
  const meterPct = Math.min(100, Math.round((oodScore / (oodThr * 1.6)) * 100));
  const meterColor = isOod ? "#d97706" : c.action_type === "URGENT_TICKET" ? "#dc2626" : "#059669";

  const channelBadge = isDm
    ? `<span class="badge badge-dm">${icon("lock", 11)} Tin riêng (DM)</span>`
    : `<span class="badge badge-public">${icon("message", 11)} Công khai</span>`;
  const shieldBadge = redirected
    ? `<span class="badge badge-shield">${icon("shield", 11)} Tự ẩn riêng tư</span>`
    : "";
  const piiBadge =
    Number(c.pii_redacted) === 1
      ? `<span class="badge badge-pii">${icon("shieldCheck", 11)} PII đã ẩn danh</span>`
      : "";
  const optOutBadge =
    Number(c.training_consent) === 0
      ? `<span class="badge badge-optout">${icon("ban", 11)} Opt-out train</span>`
      : "";
  const actionBadge =
    c.action_type === "AUTO_REPLY"
      ? `<span class="badge badge-green">${icon("check", 11)} Tự trả lời</span>`
      : c.action_type === "URGENT_TICKET"
        ? `<span class="badge badge-red">${icon("alert", 11)} Ticket ${escapeHtml(c.ticket_id || "")}</span>`
        : `<span class="badge badge-amber">${icon("shield", 11)} Chặn OOD</span>`;

  let replyBlock = "";
  if (c.action_type === "AUTO_REPLY" && c.reply_text) {
    replyBlock = `
      <div class="reply-thread reply-auto">
        <div class="reply-head">${icon("check", 13)} Luma Auto-Reply (${isDm ? "Gửi vào DM kín" : "Trả lời công khai"})</div>
        <div>${escapeHtml(c.reply_text)}</div>
        ${renderRichCardsHtml(c.rich_cards, { compact: false, interactive: false, audience: "staff" })}
      </div>`;
  } else if (c.action_type === "URGENT_TICKET") {
    replyBlock = `
      <div class="reply-thread reply-ticket">
        <div class="reply-head">${icon("alert", 13)} Ticket ${escapeHtml(c.ticket_id || "")} · KHẨN CẤP</div>
        <div>${escapeHtml(c.reply_text || "")}</div>
        ${renderRichCardsHtml(c.rich_cards, { compact: false, interactive: false, audience: "staff" })}
      </div>`;
  } else {
    const optNote =
      Number(c.training_consent) === 0
        ? "Khách chọn Opt-out → KHÔNG lưu vào kho rà soát/huấn luyện lại (Layer-1 Privacy)."
        : "Đã ẩn danh PII (nếu có) và đưa vào tab Duyệt dữ liệu OOD (từng câu) để CSKH kiểm tra.";
    replyBlock = `
      <div class="reply-thread reply-ood">
        <div class="reply-head">${icon("shield", 13)} OOD Guardrail · Khóa Auto-Reply</div>
        <div>${optNote}</div>
      </div>`;
  }

  const translationLine =
    c.detected_lang === "vi"
      ? `<div class="comment-translation"><span class="comment-translation-tag">VI→EN (${escapeHtml(c.translation_provider)})</span><span>${escapeHtml(c.normalized_en_text)}</span></div>`
      : "";

  const isLiveGpu = c.inference_source === "live_modal_gpu";
  const staffRepliedBlock = c.staff_reply_text
    ? `
      <div class="reply-thread reply-staff-manual">
        <div class="reply-head">${icon("headset", 13)} ${escapeHtml(c.staff_replied_by || "Chuyên viên CSKH")} · Đã phản hồi trực tiếp${c.staff_replied_at ? ` · ${escapeHtml(formatShortTimestamp(c.staff_replied_at))}` : ""}</div>
        <div>${escapeHtml(c.staff_reply_text)}</div>
      </div>`
    : "";
  const replyOpen = state.openReplyCommentId === c.comment_id;
  const replyComposerHtml = replyOpen
    ? `
      <div class="staff-reply-form" data-staff-reply-box="${escapeHtml(c.comment_id)}">
        <input type="text" class="staff-reply-input" data-staff-reply-input="${escapeHtml(c.comment_id)}"
               value="${escapeHtml(c.staff_reply_text || "")}"
               placeholder="Nhập phản hồi thủ công từ chuyên viên CSKH gửi tới khách hàng..." />
        <button type="button" class="btn btn-xs btn-primary" data-send-staff-reply="${escapeHtml(c.comment_id)}">Gửi khách</button>
        <button type="button" class="btn btn-xs btn-outline" data-cancel-staff-reply="1">Hủy</button>
      </div>`
    : "";

  return `
    <div class="comment-item">
      <div class="comment-head">
        <div class="comment-user">
          <div class="avatar" style="background:${avatarBg(c.author_name)}">${escapeHtml(authorInitials(c.author_name))}</div>
          <div class="comment-user-meta">
            <div class="comment-author">${escapeHtml(c.author_name)}</div>
            <div class="comment-service-tag">${escapeHtml(c.post_title_vi || c.post_id || "")}</div>
          </div>
        </div>
        <div class="portal-nav-pills">
          ${channelBadge}
          ${shieldBadge}
          ${piiBadge}
          ${optOutBadge}
          ${actionBadge}
        </div>
      </div>
      <div class="comment-original">${escapeHtml(c.original_text)}</div>
      ${translationLine}
      ${replyBlock}
      ${staffRepliedBlock}
      ${replyComposerHtml}
      <div class="comment-telemetry">
        <div class="telemetry-left">
          <span>intent: <strong>${escapeHtml(c.predicted_intent)}</strong></span>
          <span class="ood-meter">
            OOD ${oodScore.toFixed(4)}/${oodThr.toFixed(4)}
            <span class="ood-meter-track"><span class="ood-meter-fill" style="width:${meterPct}%;background:${meterColor};"></span></span>
          </span>
        </div>
        <div class="telemetry-right">
          <button type="button" class="btn btn-xs btn-outline" data-toggle-staff-reply="${escapeHtml(c.comment_id)}">
            ${icon("headset", 11)} ${c.staff_reply_text ? "Sửa phản hồi" : "Phản hồi tay"}
          </button>
          <span>${c.detected_lang === "vi" ? "VI→EN" : "Direct EN"}</span>
          <span><span class="src-dot" style="background:${isLiveGpu ? "#059669" : "#94a3b8"};"></span> ${isLiveGpu ? "Modal GPU" : "Calibrated Fallback"}</span>
          <span>${Number(c.latency_ms || 0).toFixed(0)} ms</span>
        </div>
      </div>
    </div>`;
}

function renderStaffOmnichannelFeed() {
  let items = [...state.staffMessages];
  if (state.staffFilter === "PUBLIC") {
    items = items.filter((m) => m.channel === "public_comment");
  } else if (state.staffFilter === "DM") {
    items = items.filter((m) => m.channel === "private_dm");
  } else if (state.staffFilter === "PRIVACY") {
    items = items.filter((m) => Number(m.privacy_redirected) === 1);
  } else if (state.staffFilter === "URGENT_TICKET" || state.staffFilter === "OOD_BLOCK") {
    items = items.filter((m) => m.action_type === state.staffFilter);
  }

  const q = state.staffSearchQuery.trim().toLowerCase();
  if (q) {
    items = items.filter(
      (m) =>
        String(m.original_text || "").toLowerCase().includes(q) ||
        String(m.normalized_en_text || "").toLowerCase().includes(q) ||
        String(m.predicted_intent || "").toLowerCase().includes(q) ||
        String(m.author_name || "").toLowerCase().includes(q)
    );
  }

  const countEl = document.getElementById("staff-inbox-count");
  if (countEl) countEl.textContent = `${items.length} / ${state.staffMessages.length} tương tác`;

  const wrap = document.getElementById("staff-omnichannel-feed");
  if (!wrap) return;
  if (!items.length) {
    wrap.innerHTML = renderEmptyState(
      "inbox",
      "Không có tương tác khớp bộ lọc",
      "Hãy thử đổi bộ lọc kênh hoặc xóa từ khóa tìm kiếm."
    );
    return;
  }
  wrap.innerHTML = items.slice(0, 60).map(renderStaffOmnichannelCard).join("");
}

function renderTopIntentsBars(topIntents) {
  const box = document.getElementById("chart-top-intents");
  if (!box) return;
  if (!topIntents.length) {
    box.innerHTML = renderEmptyState(
      "activity",
      "Chưa có dữ liệu chủ đề",
      "Khi khách hàng tương tác, phân bổ chủ đề sẽ hiện tại đây."
    );
    return;
  }
  const maxCount = Math.max(...topIntents.map((d) => Number(d.count)), 1);
  box.innerHTML = `
    <div class="intent-bars">
      ${topIntents
        .map((d) => {
          const pct = Math.max(6, Math.round((Number(d.count) / maxCount) * 100));
          return `
            <div class="intent-bar-row">
              <div class="intent-bar-name" title="${escapeHtml(d.intent)}">${escapeHtml(d.intent)}</div>
              <div class="intent-bar-track"><div class="intent-bar-fill" style="width:${pct}%"></div></div>
              <div class="intent-bar-count">${Number(d.count)}</div>
            </div>`;
        })
        .join("")}
    </div>`;
}

function renderActionBreakdown(breakdown) {
  const box = document.getElementById("chart-action-breakdown");
  if (!box) return;
  const auto = Number(breakdown.AUTO_REPLY || 0);
  const ticket = Number(breakdown.URGENT_TICKET || 0);
  const ood = Number(breakdown.OOD_BLOCK || 0);
  const total = Math.max(auto + ticket + ood, 1);

  box.innerHTML = `
    <div class="action-bar-track" role="img" aria-label="Tỷ lệ phân luồng hành động">
      <div class="action-seg-auto" style="width:${(auto / total) * 100}%"></div>
      <div class="action-seg-ticket" style="width:${(ticket / total) * 100}%"></div>
      <div class="action-seg-ood" style="width:${(ood / total) * 100}%"></div>
    </div>
    <div class="action-legend-grid">
      <div class="action-stat-tile">
        <div class="action-stat-head"><span class="src-dot" style="background:#059669;"></span> Auto-Reply</div>
        <div class="action-stat-num text-emerald">${auto} <span class="action-stat-pct">(${formatPct(auto / total)})</span></div>
      </div>
      <div class="action-stat-tile">
        <div class="action-stat-head"><span class="src-dot" style="background:#dc2626;"></span> Ticket CSKH</div>
        <div class="action-stat-num text-rose">${ticket} <span class="action-stat-pct">(${formatPct(ticket / total)})</span></div>
      </div>
      <div class="action-stat-tile">
        <div class="action-stat-head"><span class="src-dot" style="background:#d97706;"></span> OOD Block</div>
        <div class="action-stat-num text-amber">${ood} <span class="action-stat-pct">(${formatPct(ood / total)})</span></div>
      </div>
    </div>`;
}

function renderAnalytics(analytics) {
  const drift = Boolean(analytics.drift_alert);
  ["nav-drift-badge", "care-drift-pill"].forEach((id) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.className = `badge ${drift ? "badge-red" : "badge-green"}`;
    el.textContent = drift ? "DRIFT_ALERT" : "STABLE";
  });

  const pubCnt = Number(analytics.channel_breakdown?.public_comment || 0);
  const dmCnt = Number(analytics.channel_breakdown?.private_dm || 0);
  const openTickets = Number(analytics.open_tickets || 0);

  const ticketTabBadge = document.getElementById("staff-tickets-badge");
  if (ticketTabBadge) {
    ticketTabBadge.textContent = String(openTickets);
    ticketTabBadge.className = `badge ${openTickets > 0 ? "badge-red" : "badge-neutral"}`;
  }

  document.getElementById("care-kpis").innerHTML = `
    <div class="kpi-card" style="--kpi-accent:var(--brand);">
      <div class="kpi-label">Tổng tương tác đa kênh</div>
      <div class="kpi-value">${Number(analytics.total_comments || 0)}</div>
      <div class="kpi-sub">Công khai: ${pubCnt} · DM riêng: ${dmCnt}</div>
    </div>
    <div class="kpi-card" style="--kpi-accent:var(--emerald);">
      <div class="kpi-label">Tỷ lệ tự động trả lời</div>
      <div class="kpi-value text-emerald">${formatPct(analytics.auto_resolution_rate)}</div>
      <div class="kpi-sub">${Number(analytics.auto_reply_count || 0)} phản hồi an toàn (EN: ${Number(analytics.language_breakdown?.en || 0)} · VI: ${Number(analytics.language_breakdown?.vi || 0)})</div>
    </div>
    <div class="kpi-card" style="--kpi-accent:var(--rose);">
      <div class="kpi-label">Ticket khẩn cấp đang mở</div>
      <div class="kpi-value text-rose">${Number(analytics.open_urgent_tickets || 0)}</div>
      <div class="kpi-sub">Tự ẩn riêng tư: ${Number(analytics.privacy_redirected_count || 0)} · Tổng mở: ${openTickets}</div>
    </div>
    <div class="kpi-card" style="--kpi-accent:${drift ? "var(--rose)" : "var(--emerald)"};">
      <div class="kpi-label">OOD Rate cửa sổ hiện tại</div>
      <div class="kpi-value ${drift ? "text-rose" : "text-emerald"}">${formatPct(analytics.current_window_ood_rate)}</div>
      <div class="kpi-sub">${drift ? "Vượt ngưỡng 8% (Luận văn) → DRIFT_ALERT" : "Ổn định dưới ngưỡng 8% (cửa sổ 250)"}</div>
    </div>
  `;

  renderTopIntentsBars(analytics.top_intents || []);
  renderActionBreakdown(analytics.action_breakdown || {});
  renderDemoWindowsSvg(document.getElementById("chart-demo-windows"), analytics.windows || []);
}

function renderTickets(ticketsPayload) {
  const tickets = ticketsPayload.tickets || [];
  const wrap = document.getElementById("tickets-table-wrap");
  if (!wrap) return;
  if (!tickets.length) {
    wrap.innerHTML = renderEmptyState(
      "check",
      "Không có Ticket khớp bộ lọc",
      "Mọi sự cố thuộc bộ lọc hiện tại đã được xử lý gọn gàng."
    );
    return;
  }

  wrap.innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Mã</th>
          <th>Phòng ban</th>
          <th>Trạng thái</th>
          <th>Nội dung sự cố</th>
          <th>Thao tác</th>
        </tr>
      </thead>
      <tbody>
        ${tickets
          .slice(0, 40)
          .map((t) => {
            const statusBadge =
              t.status === "RESOLVED"
                ? "badge-green"
                : t.status === "IN_PROGRESS"
                  ? "badge-blue"
                  : "badge-red";
            const actions =
              t.status === "OPEN"
                ? `<button type="button" class="btn btn-xs btn-outline" data-ticket-id="${escapeHtml(t.ticket_id)}" data-ticket-status="IN_PROGRESS">Nhận xử lý</button>`
                : t.status === "IN_PROGRESS"
                  ? `<button type="button" class="btn btn-xs btn-emerald" data-ticket-id="${escapeHtml(t.ticket_id)}" data-ticket-status="RESOLVED">Hoàn tất</button>`
                  : `<span class="muted-sm">Đã đóng</span>`;
            return `
              <tr>
                <td><code>${escapeHtml(t.ticket_id)}</code></td>
                <td>
                  <div style="font-weight:600;">${escapeHtml(t.department)}</div>
                  <span class="badge badge-red">${escapeHtml(t.priority)}</span>
                </td>
                <td><span class="badge ${statusBadge}">${escapeHtml(t.status)}</span></td>
                <td>
                  <div class="ticket-intent-code">${escapeHtml(t.predicted_intent)}</div>
                  <div class="muted-sm">${escapeHtml(t.original_text)}</div>
                  <div class="ticket-note-row">
                    <input type="text" class="ticket-note-input" data-ticket-note-input="${escapeHtml(t.ticket_id)}"
                           value="${escapeHtml(t.assigned_note || "")}" placeholder="Ghi chú xử lý của nhân viên..." />
                    <button type="button" class="btn btn-xs btn-outline" data-save-ticket-note="${escapeHtml(t.ticket_id)}" data-current-status="${escapeHtml(t.status)}">Lưu ghi chú</button>
                  </div>
                </td>
                <td>${actions}</td>
              </tr>`;
          })
          .join("")}
      </tbody>
    </table>
  `;
}

function renderTriggerBridge(trigger) {
  const bridge = document.getElementById("staff-trigger-bridge");
  if (!bridge || !trigger || !trigger.conditions) return;

  const conds = trigger.conditions;
  const metCount = Object.values(conds).filter((c) => Boolean(c?.met)).length;
  const ready = Boolean(trigger.ready_to_retrain);

  bridge.className = `trigger-bridge-banner ${ready ? "bridge-ready" : ""}`;
  bridge.innerHTML = `
    <div>
      <strong>${ready ? "✓ Đủ 4/4 điều kiện kích hoạt Retrain!" : `Tiến độ Trigger Policy: ${metCount} / 4 điều kiện`}</strong>
      <div class="muted-sm">
        Cửa sổ: ${Number(conds.window_ready?.current || 0)}/250 · OOD: ${formatPct(conds.drift_alert?.current)} · Mẫu mới duyệt từng câu: ${Number(conds.min_total_new?.current || 0)}/20
      </div>
    </div>
    <a class="btn btn-xs ${ready ? "btn-emerald" : "btn-primary"}" href="/mlops#live">
      <span>Qua /mlops Retrain →</span>
    </a>
  `;
}

function getAllFlattenedReviewItems() {
  const clusters = state.lastClustersPayload?.clusters || [];
  const items = [];
  for (const c of clusters) {
    const clusterItems = Array.isArray(c.items) ? c.items : [];
    for (const it of clusterItems) {
      items.push({
        ...it,
        cluster_id: c.cluster_id,
        cluster_suggested_label: c.suggested_label || "new_intent_candidate",
        cluster_size: c.size,
      });
    }
  }
  return items;
}

function renderActiveReviewerBar() {
  const labelEl = document.getElementById("review-active-reviewer-label");
  if (!labelEl) return;
  const user = state.currentUser || getCurrentAuthUser();
  if (user) {
    const name = user.name || user.email || "Chuyên viên CSKH";
    labelEl.innerHTML = `${icon("user", 13)} <span>Đang duyệt: <strong>${escapeHtml(name)}</strong>${user.email ? ` <span class="mono">(${escapeHtml(user.email)})</span>` : ""}</span>`;
  } else {
    labelEl.innerHTML = `${icon("user", 13)} <span>Đang duyệt: <strong>Chuyên viên CSKH</strong> (chưa chọn tài khoản riêng)</span>`;
  }
}

function getReviewerKey(item) {
  return String(item?.reviewed_by_email || item?.reviewed_by || "").trim();
}

function renderReviewAuditTrailHtml(it) {
  const reviewerName = String(it?.reviewed_by || "").trim() || "Chuyên viên CSKH";
  const reviewerEmail = String(it?.reviewed_by_email || "").trim();
  const reviewedAt = String(it?.reviewed_at || "").trim();
  const formattedTime = reviewedAt ? formatShortTimestamp(reviewedAt) : "Chưa ghi nhận thời gian";

  return `
    <div class="review-audit-trail" data-reviewer-audit="1">
      <span class="audit-avatar" style="background:${avatarBg(reviewerName)}">${escapeHtml(authorInitials(reviewerName))}</span>
      <span class="audit-reviewer-block">
        <span class="audit-label">Người duyệt:</span>
        <strong class="audit-reviewer-name">${escapeHtml(reviewerName)}</strong>
        ${reviewerEmail ? `<span class="audit-reviewer-email mono">${escapeHtml(reviewerEmail)}</span>` : ""}
      </span>
      <span class="audit-sep">·</span>
      <span class="audit-time-block" title="${escapeHtml(reviewedAt)}">
        ${icon("clock", 12)}
        <span class="audit-label">Lúc:</span>
        <strong class="audit-timestamp">${escapeHtml(formattedTime)}</strong>
      </span>
    </div>`;
}

function populateReviewerFilterDropdown(allItems) {
  const sel = document.getElementById("review-reviewer-filter");
  if (!sel) return;
  const counts = new Map();
  for (const it of allItems) {
    if (!["CONFIRMED", "DISMISSED"].includes(String(it.review_status || ""))) continue;
    const key = getReviewerKey(it);
    if (!key) continue;
    const prev = counts.get(key) || {
      key,
      name: String(it.reviewed_by || key),
      email: String(it.reviewed_by_email || ""),
      count: 0,
    };
    prev.count += 1;
    counts.set(key, prev);
  }

  const entries = [...counts.values()].sort((a, b) => b.count - a.count || a.name.localeCompare(b.name));
  if (state.reviewReviewerFilter !== "ALL" && !counts.has(state.reviewReviewerFilter)) {
    state.reviewReviewerFilter = "ALL";
  }

  const options = [
    `<option value="ALL">Tất cả người duyệt${entries.length ? ` (${entries.length} nhân viên)` : ""}</option>`,
    ...entries.map(
      (r) =>
        `<option value="${escapeHtml(r.key)}">${escapeHtml(r.name)}${r.email ? ` (${escapeHtml(r.email)})` : ""} — ${r.count} câu</option>`
    ),
  ];
  sel.innerHTML = options.join("");
  sel.value = state.reviewReviewerFilter;
}

function getFilteredReviewItems() {
  let items = getAllFlattenedReviewItems();
  if (state.selectedClusterId && state.selectedClusterId !== "ALL") {
    items = items.filter((it) => it.cluster_id === state.selectedClusterId);
  }
  if (state.reviewStatusFilter && state.reviewStatusFilter !== "ALL") {
    items = items.filter(
      (it) => String(it.review_status || "PENDING").toUpperCase() === state.reviewStatusFilter
    );
  }
  if (state.reviewReviewerFilter && state.reviewReviewerFilter !== "ALL") {
    items = items.filter((it) => getReviewerKey(it) === state.reviewReviewerFilter);
  }
  const q = state.reviewSearchQuery.trim().toLowerCase();
  if (q) {
    items = items.filter(
      (it) =>
        String(it.original_text || "").toLowerCase().includes(q) ||
        String(it.normalized_en_text || "").toLowerCase().includes(q) ||
        String(it.cluster_suggested_label || "").toLowerCase().includes(q) ||
        String(it.confirmed_label || "").toLowerCase().includes(q) ||
        String(it.review_id || "").toLowerCase().includes(q) ||
        String(it.reviewed_by || "").toLowerCase().includes(q) ||
        String(it.reviewed_by_email || "").toLowerCase().includes(q)
    );
  }
  return items;
}

function populateIntentDatalist(clusters) {
  const dl = document.getElementById("ood-intent-suggestions");
  if (!dl) return;
  const set = new Set(COMMON_INTENT_SUGGESTIONS);
  for (const c of clusters || []) {
    if (c.suggested_label) set.add(String(c.suggested_label));
    for (const it of c.items || []) {
      if (it.confirmed_label) set.add(String(it.confirmed_label));
    }
  }
  dl.innerHTML = [...set]
    .sort()
    .map((lbl) => `<option value="${escapeHtml(lbl)}"></option>`)
    .join("");
}

function renderOodReviewItems() {
  const container = document.getElementById("ood-review-items-container");
  const contextBox = document.getElementById("review-cluster-context");
  if (!container) return;

  const clusters = state.lastClustersPayload?.clusters || [];
  const selectedCluster =
    state.selectedClusterId !== "ALL"
      ? clusters.find((c) => c.cluster_id === state.selectedClusterId) || null
      : null;

  const allFlattened = getAllFlattenedReviewItems();
  populateReviewerFilterDropdown(allFlattened);

  const allInScope =
    selectedCluster
      ? (selectedCluster.items || []).map((it) => ({
          ...it,
          cluster_id: selectedCluster.cluster_id,
          cluster_suggested_label: selectedCluster.suggested_label,
        }))
      : allFlattened;

  const pendingCnt = allInScope.filter((it) => (it.review_status || "PENDING") === "PENDING").length;
  const confirmedCnt = allInScope.filter((it) => it.review_status === "CONFIRMED").length;
  const dismissedCnt = allInScope.filter((it) => it.review_status === "DISMISSED").length;

  // Reviewer breakdown for reviewed items in current scope
  const reviewerSummaryMap = new Map();
  for (const it of allInScope) {
    if (!["CONFIRMED", "DISMISSED"].includes(String(it.review_status || ""))) continue;
    const name = String(it.reviewed_by || it.reviewed_by_email || "").trim();
    if (!name) continue;
    reviewerSummaryMap.set(name, (reviewerSummaryMap.get(name) || 0) + 1);
  }
  const reviewerSummaryHtml = reviewerSummaryMap.size
    ? `<div class="review-ctx-reviewers">${icon("users", 12)} <span>Đã duyệt bởi:</span> ${[
        ...reviewerSummaryMap.entries(),
      ]
        .sort((a, b) => b[1] - a[1])
        .map(([n, cnt]) => `<span class="reviewer-mini-chip">${escapeHtml(n)} (${cnt})</span>`)
        .join("")}</div>`
    : "";

  // Update status filter pill counts
  const countsMap = {
    PENDING: `Chờ duyệt (${pendingCnt})`,
    CONFIRMED: `Đã duyệt (${confirmedCnt})`,
    DISMISSED: `Đã bỏ qua (${dismissedCnt})`,
    ALL: `Tất cả (${allInScope.length})`,
  };
  document.querySelectorAll("[data-review-status-filter]").forEach((pill) => {
    const key = pill.dataset.reviewStatusFilter;
    if (countsMap[key]) pill.textContent = countsMap[key];
    pill.classList.toggle("active", key === state.reviewStatusFilter);
  });

  if (contextBox) {
    if (selectedCluster) {
      contextBox.innerHTML = `
        <div class="review-ctx-left">
          <span class="badge badge-blue">${escapeHtml(selectedCluster.cluster_id)}</span>
          <span>Nhãn gợi ý của cụm: <code>${escapeHtml(selectedCluster.suggested_label)}</code></span>
          <span class="muted-sm">· Avg OOD ${Number(selectedCluster.avg_ood_score || 0).toFixed(4)}</span>
          ${reviewerSummaryHtml}
        </div>
        <div class="review-ctx-right muted-sm">
          ${icon("shieldCheck", 13)} Duyệt từng câu riêng lẻ — lưu đầy đủ danh tính nhân viên &amp; thời gian duyệt.
        </div>`;
    } else {
      contextBox.innerHTML = `
        <div class="review-ctx-left">
          <span class="badge badge-brand">Tất cả các cụm (${clusters.length} cụm)</span>
          <span>Tổng cộng <strong>${allInScope.length}</strong> câu OOD · Chờ duyệt: <strong>${pendingCnt}</strong> · Đã duyệt: <strong>${confirmedCnt}</strong> · Bỏ qua: <strong>${dismissedCnt}</strong></span>
          ${reviewerSummaryHtml}
        </div>
        <div class="review-ctx-right muted-sm">
          ${icon("shieldCheck", 13)} Kiểm tra &amp; xác nhận từng câu một — ghi nhận rõ ai duyệt &amp; lúc mấy giờ.
        </div>`;
    }
  }

  const filtered = getFilteredReviewItems();
  if (!filtered.length) {
    container.innerHTML = renderEmptyState(
      "check",
      state.reviewStatusFilter === "PENDING"
        ? "Không còn câu nào chờ duyệt trong bộ lọc hiện tại"
        : "Không tìm thấy câu OOD nào khớp bộ lọc",
      state.reviewStatusFilter === "PENDING"
        ? "Bạn có thể chọn cụm khác ở cột trái, hoặc chuyển sang tab 'Đã duyệt' để xem lại các mẫu đã xác nhận."
        : "Thử đổi trạng thái lọc hoặc xóa từ khóa tìm kiếm."
    );
    return;
  }

  if (state.reviewViewMode === "focus_card") {
    if (state.focusItemIndex >= filtered.length) state.focusItemIndex = 0;
    if (state.focusItemIndex < 0) state.focusItemIndex = filtered.length - 1;
    const it = filtered[state.focusItemIndex];
    const st = String(it.review_status || "PENDING");
    const defaultLabel = it.confirmed_label || it.cluster_suggested_label || "";
    const showTranslation =
      it.normalized_en_text &&
      it.original_text &&
      it.normalized_en_text.trim().toLowerCase() !== it.original_text.trim().toLowerCase();

    const quickChoices = [...new Set([it.cluster_suggested_label, ...COMMON_INTENT_SUGGESTIONS])]
      .filter(Boolean)
      .slice(0, 7);

    const actionsHtml =
      st === "PENDING"
        ? `
          <div class="focus-card-label-row">
            <label for="focus-item-label-input">Nhãn Intent xác nhận cho riêng câu này:</label>
            <input type="text" id="focus-item-label-input" class="focus-label-input"
                   list="ood-intent-suggestions"
                   data-item-label="${escapeHtml(it.review_id)}"
                   value="${escapeHtml(defaultLabel)}"
                   placeholder="Nhập hoặc chọn nhãn intent..." />
          </div>
          <div class="focus-quick-chips">
            <span class="muted-sm">Gợi ý nhanh:</span>
            ${quickChoices
              .map(
                (lbl) =>
                  `<button type="button" class="preset-btn" data-fill-item-label="${escapeHtml(it.review_id)}" data-label-val="${escapeHtml(lbl)}">${escapeHtml(lbl)}</button>`
              )
              .join("")}
          </div>
          <div class="focus-card-actions">
            <button type="button" class="btn btn-emerald" data-confirm-item="${escapeHtml(it.review_id)}">
              ${icon("check", 15)} <span>Duyệt câu này (Enter)</span>
            </button>
            <button type="button" class="btn btn-ghost-danger" data-dismiss-item="${escapeHtml(it.review_id)}">
              ${icon("ban", 15)} <span>Bỏ qua câu sai / spam</span>
            </button>
          </div>`
        : `
          <div class="focus-reviewed-wrap">
            <div class="focus-reviewed-bar">
              <span class="badge ${st === "CONFIRMED" ? "badge-green" : "badge-neutral"}">
                ${st === "CONFIRMED" ? `✓ ĐÃ DUYỆT: ${escapeHtml(it.confirmed_label || "")}` : "✕ ĐÃ BỎ QUA"}
              </span>
              <button type="button" class="btn btn-xs btn-outline" data-reset-item="${escapeHtml(it.review_id)}">
                ${icon("rotateCcw", 12)} Hoàn tác về Chờ duyệt
              </button>
            </div>
            ${renderReviewAuditTrailHtml(it)}
          </div>`;

    container.innerHTML = `
      <div class="focus-review-card">
        <div class="focus-card-nav">
          <div class="portal-nav-pills">
            <span class="badge badge-brand">Câu ${state.focusItemIndex + 1} / ${filtered.length}</span>
            <span class="badge badge-blue">${escapeHtml(it.cluster_id)}</span>
            <span class="badge badge-pii">${icon("shieldCheck", 11)} PII sạch</span>
            <span class="muted-sm mono">OOD ${Number(it.ood_score || 0).toFixed(4)} · ${escapeHtml(it.review_id)}</span>
          </div>
          <div class="portal-nav-pills">
            <button type="button" class="btn btn-xs btn-outline" data-focus-nav="prev" ${filtered.length <= 1 ? "disabled" : ""}>
              ${icon("chevronLeft", 13)} Câu trước
            </button>
            <button type="button" class="btn btn-xs btn-outline" data-focus-nav="next" ${filtered.length <= 1 ? "disabled" : ""}>
              Câu tiếp ${icon("chevronRight", 13)}
            </button>
          </div>
        </div>

        <div class="focus-card-quote">
          <div class="focus-quote-label">Nội dung câu khách hàng:</div>
          <div class="focus-quote-text">“${escapeHtml(it.original_text || it.normalized_en_text || "")}”</div>
          ${
            showTranslation
              ? `<div class="focus-quote-en"><span class="comment-translation-tag">Chuẩn hóa EN</span><span>${escapeHtml(it.normalized_en_text)}</span></div>`
              : ""
          }
        </div>

        ${actionsHtml}
      </div>`;
    return;
  }

  // Default: Wide Item-by-Item Review List (every individual sentence directly reviewable)
  container.innerHTML = `
    <div class="review-items-list">
      ${filtered
        .map((it, idx) => {
          const st = String(it.review_status || "PENDING");
          const defaultLabel = it.confirmed_label || it.cluster_suggested_label || "";
          const showTranslation =
            it.normalized_en_text &&
            it.original_text &&
            it.normalized_en_text.trim().toLowerCase() !== it.original_text.trim().toLowerCase();

          const controlsHtml =
            st === "PENDING"
              ? `
                <div class="review-item-controls">
                  <div class="review-label-field">
                    <span class="review-field-caption">Nhãn cho câu này:</span>
                    <input type="text"
                           class="review-item-label-input"
                           list="ood-intent-suggestions"
                           data-item-label="${escapeHtml(it.review_id)}"
                           value="${escapeHtml(defaultLabel)}"
                           aria-label="Nhãn intent cho câu ${escapeHtml(it.review_id)}" />
                  </div>
                  <div class="review-item-btns">
                    <button type="button" class="btn btn-sm btn-emerald" data-confirm-item="${escapeHtml(it.review_id)}">
                      ${icon("check", 13)} <span>Duyệt câu này</span>
                    </button>
                    <button type="button" class="btn btn-sm btn-ghost-danger" data-dismiss-item="${escapeHtml(it.review_id)}" title="Bỏ qua câu sai chủ đề / spam">
                      ${icon("ban", 13)} <span>Bỏ qua</span>
                    </button>
                  </div>
                </div>`
              : `
                <div class="review-item-reviewed">
                  <span class="badge ${st === "CONFIRMED" ? "badge-green" : "badge-neutral"}">
                    ${st === "CONFIRMED" ? `${icon("check", 11)} Đã duyệt: ${escapeHtml(it.confirmed_label || "")}` : `${icon("ban", 11)} Đã bỏ qua`}
                  </span>
                  <button type="button" class="btn btn-xs btn-outline" data-reset-item="${escapeHtml(it.review_id)}" title="Đưa câu này về trạng thái Chờ duyệt để sửa lại">
                    ${icon("rotateCcw", 11)} Hoàn tác
                  </button>
                </div>`;

          return `
            <div class="review-item-card ${st === "CONFIRMED" ? "item-confirmed" : st === "DISMISSED" ? "item-dismissed" : ""}" data-review-row="${escapeHtml(it.review_id)}">
              <div class="review-item-body">
                <div class="review-item-meta">
                  <span class="review-item-idx">#${idx + 1}</span>
                  <span class="badge badge-blue">${escapeHtml(it.cluster_suggested_label)}</span>
                  <span class="badge badge-pii">${icon("shieldCheck", 10)} PII sạch</span>
                  <span class="muted-sm mono">OOD ${Number(it.ood_score || 0).toFixed(4)} · ${escapeHtml(it.review_id)} · ${escapeHtml(it.cluster_id)}</span>
                </div>
                <div class="review-item-text">“${escapeHtml(it.original_text || it.normalized_en_text || "")}”</div>
                ${
                  showTranslation
                    ? `<div class="review-item-en"><span class="comment-translation-tag">EN</span><span>${escapeHtml(it.normalized_en_text)}</span></div>`
                    : ""
                }
                ${st !== "PENDING" ? renderReviewAuditTrailHtml(it) : ""}
              </div>
              ${controlsHtml}
            </div>`;
        })
        .join("")}
    </div>`;
}

function renderOodClusters(payload) {
  state.lastClustersPayload = payload;
  const clusters = payload.clusters || [];
  const readyCount = Number(payload.ready_sample_count || 0);
  const unlearned = payload.unlearned_confirmed_counts || {};
  const readyLabel = Object.entries(unlearned)
    .map(([k, v]) => `${k}: ${v}`)
    .join(", ");

  const totalPendingItems = clusters.reduce((sum, c) => sum + Number(c.pending_count || 0), 0);
  const totalItems = clusters.reduce((sum, c) => sum + Number(c.size || 0), 0);

  const opsBadge = document.getElementById("staff-ood-badge");
  if (opsBadge) {
    opsBadge.textContent = `${totalPendingItems} mẫu chờ`;
    opsBadge.className = `badge ${totalPendingItems > 0 ? "badge-amber" : "badge-green"}`;
  }

  const readyPill = document.getElementById("hitl-ready-count");
  if (readyPill) {
    readyPill.textContent = readyCount ? `${readyCount} mẫu sẵn sàng (${readyLabel})` : "0 mẫu mới xác nhận";
  }

  // Show a helpful quick link in the Inbox tab when pending OOD utterances exist
  const inboxCallout = document.getElementById("staff-inbox-ood-callout");
  if (inboxCallout) {
    if (totalPendingItems > 0) {
      inboxCallout.classList.remove("hidden");
      inboxCallout.innerHTML = `
        <div class="inbox-ood-callout-left">
          <span class="badge badge-amber">${totalPendingItems} câu OOD chờ duyệt</span>
          <span>Mở tab <strong>Duyệt dữ liệu OOD</strong> ở chế độ toàn màn hình để rà soát và duyệt riêng từng câu.</span>
        </div>
        <button type="button" class="btn btn-xs btn-primary" data-jump-to-review="1">
          ${icon("maximize", 12)} <span>Mở khu Duyệt dữ liệu OOD →</span>
        </button>`;
    } else {
      inboxCallout.classList.add("hidden");
    }
  }

  // If previously selected cluster no longer exists, reset to ALL
  if (
    state.selectedClusterId !== "ALL" &&
    !clusters.some((c) => c.cluster_id === state.selectedClusterId)
  ) {
    state.selectedClusterId = "ALL";
  }

  populateIntentDatalist(clusters);

  const sidebar = document.getElementById("ood-clusters-list");
  if (!sidebar) return;

  if (!clusters.length) {
    sidebar.innerHTML = renderEmptyState(
      "sparkles",
      "Chưa có câu OOD nào",
      "Khi khách hỏi chủ đề mới ngoài phạm vi mô hình, câu hỏi sẽ xuất hiện tại đây để duyệt từng câu."
    );
    renderOodReviewItems();
    return;
  }

  const allActive = state.selectedClusterId === "ALL";
  const allBtn = `
    <button type="button" class="cluster-nav-item ${allActive ? "active" : ""}" data-select-cluster="ALL">
      <div class="cluster-nav-top">
        <strong>Tất cả các cụm</strong>
        <span class="badge ${totalPendingItems > 0 ? "badge-amber" : "badge-green"}">${totalPendingItems} chờ</span>
      </div>
      <div class="muted-sm">${totalItems} câu · ${clusters.length} nhóm ngữ nghĩa</div>
    </button>`;

  const clusterBtns = clusters
    .map((c) => {
      const isActive = state.selectedClusterId === c.cluster_id;
      const pending = Number(c.pending_count || 0);
      const confirmed = Number(c.confirmed_count || 0);
      const size = Math.max(1, Number(c.size || 0));
      const donePct = Math.round(((size - pending) / size) * 100);
      return `
        <button type="button" class="cluster-nav-item ${isActive ? "active" : ""} ${pending === 0 ? "nav-done" : ""}" data-select-cluster="${escapeHtml(c.cluster_id)}">
          <div class="cluster-nav-top">
            <strong class="mono">${escapeHtml(c.suggested_label)}</strong>
            <span class="badge ${pending === 0 ? "badge-green" : "badge-amber"}">${pending === 0 ? "Xong" : `${pending} chờ`}</span>
          </div>
          <div class="muted-sm">${escapeHtml(c.cluster_id)} · ${confirmed}/${size} đã duyệt · OOD ${Number(c.avg_ood_score || 0).toFixed(3)}</div>
          <div class="cluster-mini-bar"><span style="width:${donePct}%"></span></div>
        </button>`;
    })
    .join("");

  sidebar.innerHTML = allBtn + clusterBtns;
  renderOodReviewItems();
}

function renderStaffRetrainNotifications(payload) {
  state.lastNotifPayload = payload;
  const progress = payload?.retrain_progress || {};
  const notifications = Array.isArray(payload?.notifications) ? payload.notifications : [];
  const latestChamp = payload?.latest_champion_event || null;
  const isRunning = progress.status === "running" || Boolean(progress.active);

  const notifBadge = document.getElementById("staff-notif-badge");
  if (notifBadge) {
    notifBadge.textContent = String(notifications.length);
    notifBadge.className = `badge ${isRunning ? "badge-blue" : notifications.length > 0 ? "badge-brand" : "badge-neutral"}`;
  }

  const pill = document.getElementById("staff-retrain-pill");
  if (pill) {
    if (isRunning) {
      pill.classList.remove("hidden");
      pill.className = "badge badge-blue";
      pill.textContent = `Đang Retrain ${Number(progress.percent || 0).toFixed(0)}%`;
    } else if (latestChamp) {
      pill.classList.remove("hidden");
      pill.className = `badge ${latestChamp.champion_changed ? "badge-green" : "badge-amber"}`;
      pill.textContent = latestChamp.champion_changed
        ? "Đã đổi Champion"
        : "Giữ nguyên Champion";
    } else {
      pill.classList.add("hidden");
    }
  }

  const banner = document.getElementById("staff-retrain-banner");
  if (!banner) return;

  if (isRunning) {
    const pct = Math.max(0, Math.min(100, Number(progress.percent || 0)));
    banner.classList.remove("hidden");
    banner.className = "retrain-status-banner banner-running";
    banner.innerHTML = `
      <div class="banner-main">
        <div class="banner-head-row">
          <span class="pulse-dot"></span>
          <strong>ĐANG TIẾN HÀNH RETRAIN MÔ HÌNH (${pct.toFixed(0)}%)</strong>
          <span class="badge badge-blue">Bước ${progress.step_index || 1}/${progress.total_steps || 4}</span>
        </div>
        <div class="muted-sm">${escapeHtml(progress.step_label || "Đang huấn luyện và đánh giá 5 cổng G1–G5...")}${progress.detail ? ` — ${escapeHtml(progress.detail)}` : ""}</div>
        <div class="banner-mini-track"><div class="banner-mini-fill" style="width:${pct}%"></div></div>
      </div>
      <a class="btn btn-xs btn-primary" href="/mlops#live">Xem tiến trình trên /mlops →</a>
    `;
    return;
  }

  if (latestChamp) {
    const key = latestChamp.notification_id;
    if (state.dismissedBannerKey === key) {
      banner.classList.add("hidden");
      return;
    }
    const changed = Boolean(latestChamp.champion_changed);
    banner.classList.remove("hidden");
    banner.className = `retrain-status-banner ${changed ? "banner-changed" : "banner-unchanged"}`;
    banner.innerHTML = `
      <div class="banner-main">
        <div class="banner-head-row">
          ${icon(changed ? "award" : "shield", 15)}
          <strong>${escapeHtml(latestChamp.title || (changed ? "ĐÃ THAY ĐỔI CHAMPION" : "CHƯA THAY ĐỔI CHAMPION"))}</strong>
          <span class="muted-sm">${escapeHtml(formatShortTimestamp(latestChamp.created_at))}</span>
        </div>
        <div class="muted-sm">${escapeHtml(latestChamp.message || "")}</div>
      </div>
      <div class="portal-nav-pills">
        <a class="btn btn-xs btn-outline" href="/mlops#versions">Xem trên /mlops</a>
        <button type="button" class="btn btn-xs btn-outline" data-dismiss-staff-banner="${escapeHtml(key)}">Ẩn</button>
      </div>
    `;
    return;
  }

  banner.classList.add("hidden");
}

function startStaffNotificationPolling() {
  if (state.notifPollTimer) return;
  state.notifPollTimer = setInterval(async () => {
    if (document.visibilityState !== "visible") return;
    try {
      const payload = await apiJson("/api/mlops/notifications");
      const latest = (payload.notifications || [])[0] || null;
      if (latest && state.lastSeenNotifId && latest.notification_id !== state.lastSeenNotifId) {
        showToast(
          latest.title || "Có cập nhật trạng thái Retrain / Champion",
          latest.champion_changed ? "success" : "info"
        );
      }
      if (latest) state.lastSeenNotifId = latest.notification_id;
      renderStaffRetrainNotifications(payload);
    } catch {
      // Ignore transient poll errors
    }
  }, 3500);
}

export async function refreshStaffPortal() {
  const dept = document.getElementById("filter-ticket-dept")?.value || "";
  const status = document.getElementById("filter-ticket-status")?.value || "";
  const params = new URLSearchParams();
  if (dept) params.set("department", dept);
  if (status) params.set("status", status);
  const qs = params.toString() ? `?${params.toString()}` : "";

  const [messagesData, analytics, tickets, clusters, trigger, notifData] = await Promise.all([
    apiJson("/api/messages?limit=200"),
    apiJson("/api/analytics"),
    apiJson(`/api/tickets${qs}`),
    apiJson("/api/ood/clusters"),
    apiJson("/api/mlops/trigger-status"),
    apiJson("/api/mlops/notifications").catch(() => null),
  ]);

  state.loadedOnce = true;
  state.staffMessages = messagesData.messages || [];
  renderStaffOmnichannelFeed();
  renderAnalytics(analytics);
  renderTickets(tickets);
  renderOodClusters(clusters);
  renderTriggerBridge(trigger);
  if (notifData) {
    const latest = (notifData.notifications || [])[0];
    if (latest && !state.lastSeenNotifId) state.lastSeenNotifId = latest.notification_id;
    renderStaffRetrainNotifications(notifData);
  }
}

async function submitSingleItemReview(reviewId, { label, status }) {
  const res = await apiJson("/api/ood/review", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      review_ids: [reviewId],
      confirmed_label: label,
      review_status: status,
    }),
  });
  renderOodClusters(res);
  if (res.trigger_status) {
    renderTriggerBridge(res.trigger_status);
  } else {
    const trigger = await apiJson("/api/mlops/trigger-status");
    renderTriggerBridge(trigger);
  }
  return res;
}

function bindStaffEvents() {
  document.querySelectorAll("[data-staff-subview]").forEach((btn) => {
    btn.addEventListener("click", () => switchStaffSubView(btn.dataset.staffSubview));
  });

  window.addEventListener("hashchange", () => {
    const hash = window.location.hash.replace(/^#/, "");
    if (["ops", "review", "tickets", "analytics"].includes(hash)) {
      switchStaffSubView(hash, { updateHash: false });
    }
  });

  document.getElementById("staff-inbox-ood-callout")?.addEventListener("click", (e) => {
    if (e.target.closest("[data-jump-to-review]")) {
      switchStaffSubView("review");
    }
  });

  document.getElementById("btn-toggle-review-fullscreen")?.addEventListener("click", () => {
    state.reviewFullscreen = !state.reviewFullscreen;
    syncReviewFocusMode();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.reviewFullscreen) {
      state.reviewFullscreen = false;
      syncReviewFocusMode();
      return;
    }
    if (state.activeSubView === "review" && state.reviewViewMode === "focus_card") {
      const activeTag = document.activeElement?.tagName || "";
      if (e.key === "Enter" && activeTag === "INPUT" && document.activeElement?.id === "focus-item-label-input") {
        e.preventDefault();
        document.querySelector("#ood-review-items-container [data-confirm-item]")?.click();
      }
    }
  });

  document.querySelectorAll("[data-review-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.reviewViewMode = btn.dataset.reviewMode === "focus_card" ? "focus_card" : "list";
      state.focusItemIndex = 0;
      document.querySelectorAll("[data-review-mode]").forEach((el) => {
        const active = el.dataset.reviewMode === state.reviewViewMode;
        el.classList.toggle("btn-secondary", active);
        el.classList.toggle("btn-outline", !active);
      });
      renderOodReviewItems();
    });
  });

  document.querySelectorAll("[data-review-status-filter]").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.reviewStatusFilter = pill.dataset.reviewStatusFilter || "PENDING";
      if (state.reviewStatusFilter === "PENDING" && state.reviewReviewerFilter !== "ALL") {
        state.reviewReviewerFilter = "ALL";
        const sel = document.getElementById("review-reviewer-filter");
        if (sel) sel.value = "ALL";
      }
      state.focusItemIndex = 0;
      renderOodReviewItems();
    });
  });

  document.getElementById("review-reviewer-filter")?.addEventListener("change", (e) => {
    state.reviewReviewerFilter = e.target.value || "ALL";
    if (state.reviewReviewerFilter !== "ALL" && state.reviewStatusFilter === "PENDING") {
      state.reviewStatusFilter = "ALL";
    }
    state.focusItemIndex = 0;
    renderOodReviewItems();
  });

  const handleSwitchStaffAccount = async () => {
    const res = await openSwitchAccountModal(["staff", "mlops_admin"], "staff");
    if (res && res.user) {
      state.currentUser = res.user;
      renderActiveReviewerBar();
      await refreshStaffPortal();
    }
  };
  document.getElementById("btn-staff-switch-user")?.addEventListener("click", handleSwitchStaffAccount);
  document.getElementById("btn-review-switch-staff")?.addEventListener("click", handleSwitchStaffAccount);

  document.getElementById("review-search-input")?.addEventListener("input", (e) => {
    state.reviewSearchQuery = e.target.value || "";
    state.focusItemIndex = 0;
    renderOodReviewItems();
  });

  document.getElementById("btn-staff-notifications")?.addEventListener("click", async () => {
    try {
      const payload = await apiJson("/api/mlops/notifications");
      renderStaffRetrainNotifications(payload);
      openNotificationsModal(payload);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.getElementById("staff-retrain-banner")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-dismiss-staff-banner]");
    if (!btn) return;
    state.dismissedBannerKey = btn.dataset.dismissStaffBanner;
    document.getElementById("staff-retrain-banner")?.classList.add("hidden");
  });

  document.getElementById("btn-staff-refresh")?.addEventListener("click", async () => {
    try {
      await refreshStaffPortal();
      showToast("Đã làm mới dữ liệu Bàn CSKH", "info");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  document.querySelectorAll("[data-staff-filter]").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.staffFilter = pill.dataset.staffFilter || "ALL";
      document.querySelectorAll("[data-staff-filter]").forEach((el) => {
        el.classList.toggle("active", el === pill);
      });
      renderStaffOmnichannelFeed();
    });
  });

  document.getElementById("staff-search-input")?.addEventListener("input", (e) => {
    state.staffSearchQuery = e.target.value || "";
    renderStaffOmnichannelFeed();
  });

  document.getElementById("filter-ticket-dept")?.addEventListener("change", refreshStaffPortal);
  document.getElementById("filter-ticket-status")?.addEventListener("change", refreshStaffPortal);

  // Event delegation for Manual Staff Reply on Omnichannel cards
  document.getElementById("staff-omnichannel-feed")?.addEventListener("click", async (e) => {
    const toggleBtn = e.target.closest("[data-toggle-staff-reply]");
    if (toggleBtn) {
      const cid = toggleBtn.dataset.toggleStaffReply;
      state.openReplyCommentId = state.openReplyCommentId === cid ? null : cid;
      renderStaffOmnichannelFeed();
      if (state.openReplyCommentId) {
        document.querySelector(`[data-staff-reply-input="${CSS.escape(cid)}"]`)?.focus();
      }
      return;
    }
    if (e.target.closest("[data-cancel-staff-reply]")) {
      state.openReplyCommentId = null;
      renderStaffOmnichannelFeed();
      return;
    }
    const sendBtn = e.target.closest("[data-send-staff-reply]");
    if (sendBtn) {
      const cid = sendBtn.dataset.sendStaffReply;
      const input = document.querySelector(`[data-staff-reply-input="${CSS.escape(cid)}"]`);
      const text = input ? input.value.trim() : "";
      if (!text) {
        showToast("Vui lòng nhập nội dung phản hồi cho khách hàng.", "error");
        return;
      }
      sendBtn.disabled = true;
      try {
        await apiJson(`/api/messages/${encodeURIComponent(cid)}/reply`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ reply_text: text }),
        });
        state.openReplyCommentId = null;
        showToast("Đã gửi phản hồi trực tiếp từ chuyên viên CSKH tới khách hàng!", "success");
        await refreshStaffPortal();
      } catch (err) {
        showToast(err.message, "error");
        sendBtn.disabled = false;
      }
    }
  });

  // Event delegation for Ticket status & assigned_note updates
  document.getElementById("tickets-table-wrap")?.addEventListener("click", async (e) => {
    const saveNoteBtn = e.target.closest("[data-save-ticket-note]");
    if (saveNoteBtn) {
      const tid = saveNoteBtn.dataset.saveTicketNote;
      const curStatus = saveNoteBtn.dataset.currentStatus || "OPEN";
      const noteInput = document.querySelector(`[data-ticket-note-input="${CSS.escape(tid)}"]`);
      const noteVal = noteInput ? noteInput.value.trim() : "";
      saveNoteBtn.disabled = true;
      try {
        await apiJson(`/api/tickets/${encodeURIComponent(tid)}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ status: curStatus, assigned_note: noteVal }),
        });
        showToast(`Đã lưu ghi chú cho Ticket ${tid}`, "success");
        await refreshStaffPortal();
      } catch (err) {
        showToast(err.message, "error");
        saveNoteBtn.disabled = false;
      }
      return;
    }

    const btn = e.target.closest("[data-ticket-id]");
    if (!btn) return;
    const tid = btn.dataset.ticketId;
    const noteInput = document.querySelector(`[data-ticket-note-input="${CSS.escape(tid)}"]`);
    const noteVal = noteInput ? noteInput.value.trim() : undefined;
    btn.disabled = true;
    try {
      await apiJson(`/api/tickets/${encodeURIComponent(tid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          status: btn.dataset.ticketStatus,
          ...(noteVal !== undefined ? { assigned_note: noteVal } : {}),
        }),
      });
      showToast(`Đã cập nhật Ticket ${tid}`, "success");
      await refreshStaffPortal();
    } catch (err) {
      showToast(err.message, "error");
      btn.disabled = false;
    }
  });

  // Cluster sidebar selection (filter ONLY — strictly NO bulk cluster approval)
  document.getElementById("ood-clusters-list")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-select-cluster]");
    if (!btn) return;
    state.selectedClusterId = btn.dataset.selectCluster || "ALL";
    state.focusItemIndex = 0;
    if (state.lastClustersPayload) renderOodClusters(state.lastClustersPayload);
  });

  // Strict Per-Item Review Actions (Confirm single item, Dismiss single item, Undo single item, 1-by-1 nav)
  document.getElementById("ood-review-items-container")?.addEventListener("click", async (e) => {
    const fillChip = e.target.closest("[data-fill-item-label]");
    if (fillChip) {
      const rid = fillChip.dataset.fillItemLabel;
      const val = fillChip.dataset.labelVal || "";
      const input = document.querySelector(`[data-item-label="${CSS.escape(rid)}"]`);
      if (input) {
        input.value = val;
        input.focus();
      }
      return;
    }

    const navBtn = e.target.closest("[data-focus-nav]");
    if (navBtn) {
      state.focusItemIndex += navBtn.dataset.focusNav === "next" ? 1 : -1;
      renderOodReviewItems();
      return;
    }

    const confirmItemBtn = e.target.closest("[data-confirm-item]");
    if (confirmItemBtn) {
      const rid = confirmItemBtn.dataset.confirmItem;
      const input = document.querySelector(`[data-item-label="${CSS.escape(rid)}"]`);
      const label = input ? input.value.trim() : "";
      if (!label) {
        showToast("Vui lòng nhập nhãn intent cho câu cần duyệt.", "error");
        input?.focus();
        return;
      }
      confirmItemBtn.disabled = true;
      try {
        await submitSingleItemReview(rid, { label, status: "CONFIRMED" });
        const actor = (state.currentUser || getCurrentAuthUser())?.name || "Chuyên viên CSKH";
        showToast(`Đã duyệt câu ${rid} với nhãn "${label}" · Người duyệt: ${actor}`, "success");
      } catch (err) {
        showToast(err.message, "error");
        confirmItemBtn.disabled = false;
      }
      return;
    }

    const dismissItemBtn = e.target.closest("[data-dismiss-item]");
    if (dismissItemBtn) {
      const rid = dismissItemBtn.dataset.dismissItem;
      dismissItemBtn.disabled = true;
      try {
        await submitSingleItemReview(rid, { label: "oos_dismissed", status: "DISMISSED" });
        const actor = (state.currentUser || getCurrentAuthUser())?.name || "Chuyên viên CSKH";
        showToast(`Đã bỏ qua câu ${rid} · Người xử lý: ${actor}`, "info");
      } catch (err) {
        showToast(err.message, "error");
        dismissItemBtn.disabled = false;
      }
      return;
    }

    const resetItemBtn = e.target.closest("[data-reset-item]");
    if (resetItemBtn) {
      const rid = resetItemBtn.dataset.resetItem;
      resetItemBtn.disabled = true;
      try {
        await submitSingleItemReview(rid, { label: "", status: "PENDING" });
        showToast(`Đã hoàn tác câu ${rid} về trạng thái Chờ duyệt`, "info");
      } catch (err) {
        showToast(err.message, "error");
        resetItemBtn.disabled = false;
      }
    }
  });
}

export async function initStaffPortal(authInfo = null) {
  state.currentUser = authInfo?.user || getCurrentAuthUser() || null;
  renderActiveReviewerBar();
  renderStaffSkeletons();
  bindStaffEvents();
  const initialHash = window.location.hash.replace(/^#/, "");
  if (["ops", "review", "tickets", "analytics"].includes(initialHash)) {
    switchStaffSubView(initialHash, { updateHash: false });
  }
  await refreshStaffPortal();
  startStaffNotificationPolling();
}
