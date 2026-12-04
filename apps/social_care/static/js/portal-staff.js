import { renderDemoWindowsSvg } from "./charts.js";
import { icon } from "./icons.js";
import {
  apiJson,
  authorInitials,
  avatarBg,
  escapeHtml,
  formatPct,
  renderEmptyState,
  renderRichCardsHtml,
  showToast,
} from "./utils.js";

const state = {
  activeSubView: "ops", // 'ops' | 'tickets' | 'analytics'
  staffFilter: "ALL",
  staffSearchQuery: "",
  staffMessages: [],
  loadedOnce: false,
  openReplyCommentId: null,
  expandedClusters: new Set(),
};

function switchStaffSubView(view) {
  state.activeSubView = view;
  document.querySelectorAll("[data-staff-subview]").forEach((btn) => {
    const active = btn.dataset.staffSubview === view;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });
  ["ops", "tickets", "analytics"].forEach((key) => {
    document.getElementById(`staff-pane-${key}`)?.classList.toggle("hidden", key !== view);
  });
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
        : "Đã ẩn danh PII (nếu có) và tách vào Radar Cụm OOD bên phải để CSKH rà soát.";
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
        <div class="reply-head">${icon("headset", 13)} ${escapeHtml(c.staff_replied_by || "Chuyên viên CSKH")} · Đã phản hồi trực tiếp</div>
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
    box.innerHTML = renderEmptyState("activity", "Chưa có dữ liệu chủ đề", "Khi khách hàng tương tác, phân bổ chủ đề sẽ hiện tại đây.");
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
      <strong>${ready ? "Đủ 4/4 điều kiện kích hoạt Retrain!" : `Tiến độ Trigger Policy: ${metCount} / 4 điều kiện`}</strong>
      <div class="muted-sm">
        Cửa sổ: ${Number(conds.window_ready?.current || 0)}/250 · OOD: ${formatPct(conds.drift_alert?.current)} · Mẫu mới duyệt: ${Number(conds.min_total_new?.current || 0)}/20
      </div>
    </div>
    <a class="btn btn-xs ${ready ? "btn-emerald" : "btn-primary"}" href="/mlops#live">
      <span>Qua /mlops Retrain →</span>
    </a>
  `;
}

function renderOodClusters(payload) {
  state.lastClustersPayload = payload;
  const clusters = payload.clusters || [];
  const readyCount = Number(payload.ready_sample_count || 0);
  const unlearned = payload.unlearned_confirmed_counts || {};
  const readyLabel = Object.entries(unlearned)
    .map(([k, v]) => `${k}: ${v}`)
    .join(", ");

  const pendingClusters = clusters.filter((c) => Number(c.pending_count) > 0).length;
  const opsBadge = document.getElementById("staff-ood-badge");
  if (opsBadge) {
    opsBadge.textContent = `${pendingClusters} cụm chờ`;
    opsBadge.className = `badge ${pendingClusters > 0 ? "badge-amber" : "badge-green"}`;
  }

  const readyPill = document.getElementById("hitl-ready-count");
  if (readyPill) {
    readyPill.textContent = readyCount ? `${readyCount} mẫu sẵn sàng (${readyLabel})` : "0 mẫu mới xác nhận";
  }

  const list = document.getElementById("ood-clusters-list");
  if (!list) return;
  if (!clusters.length) {
    list.innerHTML = renderEmptyState(
      "sparkles",
      "Chưa có cụm OOD nào đang chờ duyệt",
      "Khi khách hỏi dịch vụ ngoài phạm vi hiện tại, hệ thống sẽ tự động gom cụm tại đây."
    );
    return;
  }

  list.innerHTML = clusters
    .map((c) => {
      const samplesHtml = (c.representative_originals || c.representative_texts || [])
        .map((txt) => `<li>“${escapeHtml(txt)}”</li>`)
        .join("");
      const isDone = Number(c.pending_count) === 0;
      const isExpanded = state.expandedClusters.has(c.cluster_id);
      const statusBadge = isDone
        ? `<span class="badge badge-green">${icon("check", 11)} Đã duyệt (${c.confirmed_count}/${c.size})</span>`
        : `<span class="badge badge-amber">Chờ duyệt: ${c.pending_count}/${c.size}</span>`;

      const controlsHtml = isDone
        ? `<div class="muted-sm">Cụm này đã hoàn tất rà soát và sẵn sàng đưa vào Snapshot huấn luyện.</div>`
        : `<div class="cluster-actions">
             <input type="text" value="${escapeHtml(c.suggested_label)}" data-cluster-input="${escapeHtml(c.cluster_id)}" aria-label="Nhãn intent cho cụm" />
             <button type="button" class="btn btn-xs btn-primary" data-confirm-cluster="${escapeHtml(c.cluster_id)}">
               ${icon("check", 12)} Xác nhận (1-Click)
             </button>
             <button type="button" class="btn btn-xs btn-ghost-danger" data-dismiss-cluster="${escapeHtml(c.cluster_id)}" title="Bỏ qua cụm spam/nhiễu không đưa vào tập huấn luyện">
               ${icon("ban", 12)} Bỏ qua
             </button>
           </div>`;

      const itemsList = Array.isArray(c.items) ? c.items : [];
      const expandedItemsHtml = isExpanded
        ? `
          <div class="cluster-items-drawer">
            ${itemsList
              .map((it) => {
                const st = String(it.review_status || "PENDING");
                const stClass = st === "CONFIRMED" ? "badge-green" : st === "DISMISSED" ? "badge-neutral" : "badge-amber";
                const itemControls =
                  st === "PENDING"
                    ? `
                      <div class="cluster-item-actions">
                        <input type="text" class="cluster-item-label-input" data-item-label="${escapeHtml(it.review_id)}" value="${escapeHtml(c.suggested_label)}" aria-label="Nhãn cho mẫu lẻ" />
                        <button type="button" class="btn btn-xs btn-primary" data-confirm-item="${escapeHtml(it.review_id)}">Duyệt mẫu</button>
                        <button type="button" class="btn btn-xs btn-ghost-danger" data-dismiss-item="${escapeHtml(it.review_id)}">Bỏ</button>
                      </div>`
                    : `<span class="badge ${stClass}">${escapeHtml(st)}${it.confirmed_label ? `: ${escapeHtml(it.confirmed_label)}` : ""}</span>`;
                return `
                  <div class="cluster-single-row">
                    <div class="cluster-single-text">
                      <div>${escapeHtml(it.original_text || it.normalized_en_text || "")}</div>
                      <div class="muted-sm mono">OOD ${Number(it.ood_score || 0).toFixed(4)} · ${escapeHtml(it.review_id)}</div>
                    </div>
                    ${itemControls}
                  </div>`;
              })
              .join("")}
          </div>`
        : "";

      return `
        <div class="cluster-card ${isDone ? "cluster-done" : ""}">
          <div class="cluster-top">
            <div>
              <strong>${escapeHtml(c.cluster_id)}</strong>
              <span class="muted-sm"> · ${c.size} mẫu · Avg OOD ${Number(c.avg_ood_score).toFixed(4)}</span>
            </div>
            <div class="portal-nav-pills">
              <button type="button" class="btn btn-xs btn-outline" data-toggle-cluster-items="${escapeHtml(c.cluster_id)}">
                ${isExpanded ? "Thu gọn" : `Chi tiết (${itemsList.length})`}
              </button>
              ${statusBadge}
            </div>
          </div>
          <ul class="cluster-samples">${samplesHtml}</ul>
          ${controlsHtml}
          ${expandedItemsHtml}
        </div>`;
    })
    .join("");
}

export async function refreshStaffPortal() {
  const dept = document.getElementById("filter-ticket-dept")?.value || "";
  const status = document.getElementById("filter-ticket-status")?.value || "";
  const params = new URLSearchParams();
  if (dept) params.set("department", dept);
  if (status) params.set("status", status);
  const qs = params.toString() ? `?${params.toString()}` : "";

  const [messagesData, analytics, tickets, clusters, trigger] = await Promise.all([
    apiJson("/api/messages?limit=200"),
    apiJson("/api/analytics"),
    apiJson(`/api/tickets${qs}`),
    apiJson("/api/ood/clusters"),
    apiJson("/api/mlops/trigger-status"),
  ]);

  state.loadedOnce = true;
  state.staffMessages = messagesData.messages || [];
  renderStaffOmnichannelFeed();
  renderAnalytics(analytics);
  renderTickets(tickets);
  renderOodClusters(clusters);
  renderTriggerBridge(trigger);
}

function bindStaffEvents() {
  document.querySelectorAll("[data-staff-subview]").forEach((btn) => {
    btn.addEventListener("click", () => switchStaffSubView(btn.dataset.staffSubview));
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

  // Event delegation for OOD Cluster Expand, Cluster Confirm/Dismiss, and Per-Item Confirm/Dismiss
  document.getElementById("ood-clusters-list")?.addEventListener("click", async (e) => {
    const expandBtn = e.target.closest("[data-toggle-cluster-items]");
    if (expandBtn) {
      const cid = expandBtn.dataset.toggleClusterItems;
      if (state.expandedClusters.has(cid)) {
        state.expandedClusters.delete(cid);
      } else {
        state.expandedClusters.add(cid);
      }
      if (state.lastClustersPayload) renderOodClusters(state.lastClustersPayload);
      return;
    }

    const confirmItemBtn = e.target.closest("[data-confirm-item]");
    if (confirmItemBtn) {
      const rid = confirmItemBtn.dataset.confirmItem;
      const input = document.querySelector(`[data-item-label="${CSS.escape(rid)}"]`);
      const label = input ? input.value.trim() : "";
      if (!label) {
        showToast("Vui lòng nhập nhãn cho mẫu cần duyệt.", "error");
        return;
      }
      confirmItemBtn.disabled = true;
      try {
        const res = await apiJson("/api/ood/review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ review_ids: [rid], confirmed_label: label, review_status: "CONFIRMED" }),
        });
        showToast(`Đã duyệt mẫu lẻ ${rid} với nhãn "${label}"`, "success");
        renderOodClusters(res);
        const trigger = await apiJson("/api/mlops/trigger-status");
        renderTriggerBridge(trigger);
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
        const res = await apiJson("/api/ood/review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            review_ids: [rid],
            confirmed_label: "oos_dismissed",
            review_status: "DISMISSED",
          }),
        });
        showToast(`Đã bỏ qua mẫu lẻ ${rid}`, "info");
        renderOodClusters(res);
        const trigger = await apiJson("/api/mlops/trigger-status");
        renderTriggerBridge(trigger);
      } catch (err) {
        showToast(err.message, "error");
        dismissItemBtn.disabled = false;
      }
      return;
    }

    const confirmBtn = e.target.closest("[data-confirm-cluster]");
    if (confirmBtn) {
      const cid = confirmBtn.dataset.confirmCluster;
      const input = document.querySelector(`[data-cluster-input="${CSS.escape(cid)}"]`);
      const label = input ? input.value.trim() : "";
      if (!label) {
        showToast("Vui lòng nhập nhãn intent trước khi xác nhận.", "error");
        return;
      }
      confirmBtn.disabled = true;
      try {
        const res = await apiJson("/api/ood/review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cluster_id: cid, confirmed_label: label, review_status: "CONFIRMED" }),
        });
        showToast(`Đã xác nhận ${res.updated_count} mẫu với nhãn "${label}"`, "success");
        renderOodClusters(res);
        const trigger = await apiJson("/api/mlops/trigger-status");
        renderTriggerBridge(trigger);
      } catch (err) {
        showToast(err.message, "error");
        confirmBtn.disabled = false;
      }
      return;
    }

    const dismissBtn = e.target.closest("[data-dismiss-cluster]");
    if (dismissBtn) {
      const cid = dismissBtn.dataset.dismissCluster;
      dismissBtn.disabled = true;
      try {
        const res = await apiJson("/api/ood/review", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            cluster_id: cid,
            confirmed_label: "oos_dismissed",
            review_status: "DISMISSED",
          }),
        });
        showToast(`Đã bỏ qua ${res.updated_count} mẫu spam/ngoài phạm vi`, "info");
        renderOodClusters(res);
        const trigger = await apiJson("/api/mlops/trigger-status");
        renderTriggerBridge(trigger);
      } catch (err) {
        showToast(err.message, "error");
        dismissBtn.disabled = false;
      }
    }
  });
}

export async function initStaffPortal() {
  renderStaffSkeletons();
  bindStaffEvents();
  await refreshStaffPortal();
}
