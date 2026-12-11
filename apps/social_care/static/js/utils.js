import { icon } from "./icons.js";

const AVATAR_GRADIENTS = [
  "linear-gradient(135deg, #2563eb, #06b6d4)",
  "linear-gradient(135deg, #059669, #10b981)",
  "linear-gradient(135deg, #7c3aed, #ec4899)",
  "linear-gradient(135deg, #d97706, #f97316)",
  "linear-gradient(135deg, #0f766e, #0284c7)",
  "linear-gradient(135deg, #be123c, #f43f5e)",
];

const richCardStore = new Map();
let richCardSeq = 0;

export function escapeHtml(raw) {
  return String(raw ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

export function authorInitials(name) {
  const parts = String(name || "KH")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (!parts.length) return "KH";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
}

export function avatarBg(name) {
  let hash = 0;
  const str = String(name || "");
  for (let i = 0; i < str.length; i += 1) {
    hash = (hash * 31 + str.charCodeAt(i)) >>> 0;
  }
  return AVATAR_GRADIENTS[hash % AVATAR_GRADIENTS.length];
}

export function formatPct(val) {
  return `${(Number(val || 0) * 100).toFixed(1)}%`;
}

export function showToast(message, type = "info") {
  const container = document.getElementById("toast-container");
  if (!container) return;
  const node = document.createElement("div");
  node.className = `toast ${type === "error" ? "toast-error" : type === "success" ? "toast-success" : ""}`;
  node.textContent = message;
  container.appendChild(node);
  setTimeout(() => node.remove(), 4200);
}

export async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `HTTP ${res.status}`);
  }
  return data;
}

/**
 * Strip internal MLOps jargon on the customer-facing storefront while keeping
 * full technical tags intact on the Staff & MLOps portals.
 */
export function normalizeCustomerBadge(badge) {
  const raw = String(badge || "");
  if (!raw) return "";
  if (raw.includes("MLOps V7") || raw.includes("V7")) {
    return "Dịch vụ mới";
  }
  return raw;
}

export function normalizeCustomerReplyText(replyText) {
  const raw = String(replyText || "");
  return raw
    .replace("đã được kích hoạt sau chu kỳ cập nhật MLOps!", "đã sẵn sàng trên Luma!")
    .replace("is now live after our latest MLOps promotion!", "is now available on Luma!");
}

export function renderRichCardsHtml(cards, options = {}) {
  const { compact = false, interactive = false, audience = "staff" } = options;
  if (!Array.isArray(cards) || !cards.length) return "";

  return `
    <div class="rich-cards-strip ${compact ? "rich-cards-compact" : ""}">
      ${cards
        .map((card) => {
          const rawBadge = String(card.badge || "");
          const isV7 = rawBadge.includes("V7");
          const displayBadge = audience === "customer" ? normalizeCustomerBadge(rawBadge) : rawBadge;
          const displayRating =
            audience === "customer" && String(card.rating || "").includes("V7")
              ? "Mới ra mắt"
              : card.rating;

          let cardIdAttr = "";
          if (interactive) {
            richCardSeq += 1;
            const key = `rc-${richCardSeq}`;
            richCardStore.set(key, {
              ...card,
              displayBadge,
              displayRating,
            });
            cardIdAttr = `data-rich-card-id="${key}"`;
          }

          const tag = interactive ? "button" : "div";
          const typeAttr = interactive ? 'type="button"' : "";
          const ctaMap = {
            restaurant: "Giữ bàn →",
            hotel: "Chọn phòng →",
            flight: "Xem vé →",
            car: "Đặt xe →",
          };
          const ctaText = interactive && ctaMap[card.kind] ? ctaMap[card.kind] : "";

          return `
            <${tag} ${typeAttr} class="rich-card ${interactive ? "rich-card-interactive" : ""}" ${cardIdAttr}>
              <img class="rich-card-thumb" src="${escapeHtml(card.image_url || "/static/images/cover_dining.jpg")}" alt="${escapeHtml(card.title || "")}" loading="lazy" />
              <div class="rich-card-body">
                <div>
                  <div class="rich-card-head">
                    <div class="rich-card-title">${escapeHtml(card.title || "")}</div>
                    ${displayBadge ? `<span class="rich-card-badge ${isV7 ? "badge-v7-new" : ""}">${escapeHtml(displayBadge)}</span>` : ""}
                  </div>
                  ${card.subtitle ? `<div class="rich-card-sub">${escapeHtml(card.subtitle)}</div>` : ""}
                </div>
                <div>
                  <div class="rich-card-foot">
                    ${card.price ? `<span class="rich-card-price">${escapeHtml(card.price)}</span>` : ""}
                    ${displayRating ? `<span class="rich-card-rating">${escapeHtml(displayRating)}</span>` : ""}
                  </div>
                  ${
                    card.meta || ctaText
                      ? `<div class="rich-card-meta"><span>${escapeHtml(card.meta || "")}</span>${ctaText ? `<span class="rich-card-cta">${ctaText}</span>` : ""}</div>`
                      : ""
                  }
                </div>
              </div>
            </${tag}>`;
        })
        .join("")}
    </div>`;
}

export function getRichCardById(key) {
  return richCardStore.get(key) || null;
}

export function openRichCardModal(card, { customerName = "Khách hàng", onBooked = null } = {}) {
  const backdrop = document.getElementById("rich-card-modal");
  const body = document.getElementById("rich-card-modal-body");
  if (!backdrop || !body || !card) return;

  const actionLabelByKind = {
    restaurant: "Xác nhận giữ bàn ưu tiên",
    hotel: "Giữ phòng cuối tuần này",
    flight: "Giữ chỗ chuyến bay",
    car: "Đăng ký nhận xe tại sân bay",
  };
  const actionLabel = actionLabelByKind[card.kind] || "Lưu thông tin dịch vụ";

  body.innerHTML = `
    <div class="modal-cover">
      <img src="${escapeHtml(card.image_url || "/static/images/cover_dining.jpg")}" alt="${escapeHtml(card.title || "")}" />
      <button type="button" class="modal-close-btn" id="btn-modal-close-x" aria-label="Đóng cửa sổ">
        ${icon("x", 16)}
      </button>
    </div>
    <div class="modal-body">
      <div class="modal-meta-row">
        ${card.displayBadge ? `<span class="badge badge-brand">${escapeHtml(card.displayBadge)}</span>` : ""}
        ${card.displayRating ? `<span class="rich-card-rating">${escapeHtml(card.displayRating)}</span>` : ""}
      </div>
      <h3 class="modal-title">${escapeHtml(card.title || "")}</h3>
      ${card.subtitle ? `<p class="muted-sm">${escapeHtml(card.subtitle)}</p>` : ""}
      <div class="modal-info-box">
        ${card.price ? `<div><strong>Mức giá / Ưu đãi:</strong> <span class="text-brand">${escapeHtml(card.price)}</span></div>` : ""}
        ${card.meta ? `<div style="margin-top:4px;"><strong>Chi tiết:</strong> ${escapeHtml(card.meta)}</div>` : ""}
        <div style="margin-top:4px;"><strong>Khách hàng:</strong> ${escapeHtml(customerName)}</div>
      </div>
      <div class="modal-actions">
        <button type="button" class="btn btn-outline" id="btn-modal-cancel">Đóng</button>
        <button type="button" class="btn btn-primary" id="btn-modal-confirm">
          ${icon("check", 14)}
          <span>${escapeHtml(actionLabel)}</span>
        </button>
      </div>
    </div>
  `;

  const closeModal = () => {
    backdrop.classList.add("hidden");
    document.removeEventListener("keydown", onEsc);
  };
  const onEsc = (e) => {
    if (e.key === "Escape") closeModal();
  };

  backdrop.classList.remove("hidden");
  document.addEventListener("keydown", onEsc);
  backdrop.onclick = (e) => {
    if (e.target === backdrop) closeModal();
  };
  document.getElementById("btn-modal-close-x")?.addEventListener("click", closeModal);
  document.getElementById("btn-modal-cancel")?.addEventListener("click", closeModal);
  document.getElementById("btn-modal-confirm")?.addEventListener("click", async (e) => {
    const confirmBtn = e.currentTarget;
    confirmBtn.disabled = true;
    try {
      const res = await apiJson("/api/bookings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          customer_name: customerName,
          kind: card.kind || "service",
          title: card.title || "Dịch vụ Luma",
          price: card.price || "",
          meta: card.meta || card.subtitle || "",
        }),
      });
      closeModal();
      const bkId = res.booking?.booking_id || "BK";
      showToast(`Đã lưu đặt chỗ ${bkId}: "${card.title}" cho ${customerName}!`, "success");
      if (typeof onBooked === "function") await onBooked(res.booking);
    } catch (err) {
      showToast(err.message, "error");
      confirmBtn.disabled = false;
    }
  });
}

let currentAuthUser = null;

export function getCurrentAuthUser() {
  return currentAuthUser;
}

function syncPortalAuthHeader(portalName, user) {
  currentAuthUser = user || null;
  const userPill = document.getElementById(`${portalName}-auth-user`);
  const logoutBtn = document.getElementById(`btn-${portalName}-logout`);
  if (userPill) {
    if (user) {
      userPill.textContent = user.name ? `${user.name} · ${user.email}` : `${user.email} (${user.role})`;
      userPill.classList.remove("hidden");
    } else {
      userPill.classList.add("hidden");
    }
  }
  if (logoutBtn) {
    logoutBtn.classList.toggle("hidden", !user);
    logoutBtn.onclick = async () => {
      await apiJson("/api/auth/logout", { method: "POST" });
      currentAuthUser = null;
      window.location.reload();
    };
  }
}

function openAuthModalFlow({ requiredRoles, portalName, currentMe = null, allowCancel = false }) {
  const modal = document.getElementById("rbac-auth-modal");
  const titleEl = document.getElementById("auth-modal-title");
  const descEl = document.getElementById("auth-modal-desc");
  const roleBadge = document.getElementById("auth-role-badge");
  const emailInput = document.getElementById("auth-email");
  const passInput = document.getElementById("auth-password");
  const errEl = document.getElementById("auth-error-msg");
  const form = document.getElementById("rbac-login-form");
  const cancelBtn = document.getElementById("btn-auth-cancel");

  const isMlops = portalName === "mlops";
  if (titleEl) {
    titleEl.textContent = allowCancel
      ? "Chuyển đổi tài khoản nhân viên"
      : isMlops
        ? "Đăng nhập MLOps Admin (/mlops)"
        : "Đăng nhập Bàn Nhân viên CSKH (/staff)";
  }
  if (roleBadge) {
    roleBadge.textContent = isMlops ? "Yêu cầu vai trò: mlops_admin" : "Yêu cầu vai trò: staff / mlops_admin";
  }
  if (descEl) {
    if (allowCancel && currentAuthUser) {
      descEl.textContent = `Đang đăng nhập là ${currentAuthUser.name || currentAuthUser.email} (${currentAuthUser.email}). Chọn nhân viên khác để kiểm chứng nhật ký người duyệt câu OOD.`;
    } else if (currentMe?.authenticated && currentMe?.user) {
      descEl.textContent = `Bạn đang đăng nhập là ${currentMe.user.email} (${currentMe.user.role}) — không đủ quyền vào cổng này. Vui lòng đăng nhập tài khoản phù hợp.`;
    } else {
      descEl.textContent =
        "Khu vực vận hành được bảo vệ bởi phiên đăng nhập ký HMAC-SHA256 và phân quyền vai trò (staff / mlops_admin). Danh tính tài khoản đăng nhập sẽ tự động gắn vào lịch sử duyệt dữ liệu OOD.";
    }
  }
  if (errEl) errEl.classList.add("hidden");
  if (cancelBtn) cancelBtn.classList.toggle("hidden", !allowCancel);
  if (emailInput) {
    if (allowCancel && currentAuthUser?.email === "staff@luma.vn") {
      emailInput.value = "staff2@luma.vn";
    } else if (!emailInput.value) {
      emailInput.value = isMlops ? "mlops@luma.vn" : "staff@luma.vn";
    }
  }
  if (passInput && allowCancel) {
    passInput.value = "";
  }

  modal?.classList.remove("hidden");

  return new Promise((resolve) => {
    const closeCancel = () => {
      modal?.classList.add("hidden");
      document.removeEventListener("keydown", onEsc);
      resolve(null);
    };
    const onEsc = (e) => {
      if (allowCancel && e.key === "Escape") closeCancel();
    };
    if (allowCancel) {
      document.addEventListener("keydown", onEsc);
      if (cancelBtn) cancelBtn.onclick = closeCancel;
      if (modal) {
        modal.onclick = (e) => {
          if (e.target === modal) closeCancel();
        };
      }
    } else if (modal) {
      modal.onclick = null;
    }

    const submitLogin = async (email, password) => {
      if (errEl) errEl.classList.add("hidden");
      try {
        const res = await apiJson("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ email, password }),
        });
        if (!res.user || !requiredRoles.includes(res.user.role)) {
          throw new Error(
            `Tài khoản ${res.user?.email || email} (${res.user?.role || ""}) không đủ quyền truy cập cổng này.`
          );
        }
        modal?.classList.add("hidden");
        document.removeEventListener("keydown", onEsc);
        syncPortalAuthHeader(portalName, res.user);
        showToast(`Đăng nhập thành công: ${res.user.name}`, "success");
        resolve({ rbac_enforced: Boolean(currentMe?.rbac_enforced ?? true), authenticated: true, user: res.user });
      } catch (err) {
        if (errEl) {
          errEl.textContent = err.message;
          errEl.classList.remove("hidden");
        }
      }
    };

    if (form) {
      form.onsubmit = async (e) => {
        e.preventDefault();
        await submitLogin(emailInput?.value.trim() || "", passInput?.value || "");
      };
    }

    const quickMap = {
      staff: { email: "staff@luma.vn", password: "luma-staff" },
      staff2: { email: "staff2@luma.vn", password: "luma-staff" },
      mlops_admin: { email: "mlops@luma.vn", password: "luma-admin" },
    };

    modal?.querySelectorAll("[data-quick-login]").forEach((btn) => {
      btn.onclick = async () => {
        const target = quickMap[btn.dataset.quickLogin] || quickMap.staff;
        if (emailInput) emailInput.value = target.email;
        if (passInput) passInput.value = target.password;
        await submitLogin(target.email, target.password);
      };
    });
  });
}

export async function openSwitchAccountModal(requiredRoles, portalName) {
  return openAuthModalFlow({ requiredRoles, portalName, allowCancel: true });
}

export async function ensurePortalAuth(requiredRoles, portalName) {
  const me = await apiJson("/api/auth/me");
  if (!me.rbac_enforced) {
    syncPortalAuthHeader(portalName, me.user);
    return me;
  }

  if (me.authenticated && me.user && requiredRoles.includes(me.user.role)) {
    syncPortalAuthHeader(portalName, me.user);
    return me;
  }

  return openAuthModalFlow({ requiredRoles, portalName, currentMe: me, allowCancel: false });
}

export function bindCtrlEnter(textareaEl, formEl) {
  if (!textareaEl || !formEl) return;
  textareaEl.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      formEl.requestSubmit();
    }
  });
}

/**
 * Show a reassuring cold-start notice if a Modal GPU inference takes > 3.5 seconds.
 */
export function startLoadingWithColdStart(hintEl, initialText, coldStartText) {
  if (!hintEl) return () => {};
  const labelSpan = hintEl.querySelector("[data-loading-text]") || hintEl.lastElementChild;
  if (labelSpan) labelSpan.textContent = initialText;
  hintEl.classList.remove("hidden");
  const timer = setTimeout(() => {
    if (labelSpan) labelSpan.textContent = coldStartText;
  }, 3500);
  return () => {
    clearTimeout(timer);
    hintEl.classList.add("hidden");
    if (labelSpan) labelSpan.textContent = initialText;
  };
}

export function renderEmptyState(iconName, title, description) {
  return `
    <div class="empty-state">
      <div class="empty-state-icon">${icon(iconName, 18)}</div>
      <strong>${escapeHtml(title)}</strong>
      <p>${escapeHtml(description)}</p>
    </div>`;
}

export function formatShortTimestamp(isoString) {
  if (!isoString) return "";
  try {
    const d = new Date(isoString);
    if (Number.isNaN(d.getTime())) return String(isoString).slice(0, 19);
    return d.toLocaleTimeString("vi-VN", { hour: "2-digit", minute: "2-digit", second: "2-digit" }) +
      " · " +
      d.toLocaleDateString("vi-VN");
  } catch {
    return String(isoString).slice(0, 19);
  }
}

export function openNotificationsModal(payload, { onInspectVersion = null } = {}) {
  const backdrop = document.getElementById("mlops-notifications-modal");
  const body = document.getElementById("mlops-notifications-modal-body");
  if (!backdrop || !body) return;

  const progress = payload?.retrain_progress || {};
  const notifications = Array.isArray(payload?.notifications) ? payload.notifications : [];
  const latestChamp = payload?.latest_champion_event || null;
  const srv = payload?.serving_state || {};
  const isRunning = progress.status === "running" || Boolean(progress.active);

  const runningSection = isRunning
    ? `
      <div class="notif-live-strip">
        <div class="notif-live-head">
          <span class="pulse-dot"></span>
          <strong>ĐANG TIẾN HÀNH RETRAIN (${Number(progress.percent || 0).toFixed(0)}%)</strong>
        </div>
        <div class="muted-sm">${escapeHtml(progress.step_label || "Đang xử lý...")}</div>
        ${progress.detail ? `<div class="muted-sm">${escapeHtml(progress.detail)}</div>` : ""}
      </div>`
    : "";

  const latestSummary = latestChamp
    ? `
      <div class="notif-verdict-summary ${latestChamp.champion_changed ? "verdict-changed" : "verdict-unchanged"}">
        <div class="notif-verdict-head">
          <strong>${latestChamp.champion_changed ? "✓ ĐÃ THAY ĐỔI CHAMPION" : "🛡️ CHƯA THAY ĐỔI CHAMPION (GIỮ NGUYÊN)"}</strong>
          <span class="muted-sm">${escapeHtml(formatShortTimestamp(latestChamp.created_at))}</span>
        </div>
        <div>${escapeHtml(latestChamp.message || "")}</div>
      </div>`
    : `
      <div class="notif-verdict-summary verdict-idle">
        <strong>Champion hiện tại: ${escapeHtml(String(srv.active_alias || "v6").toUpperCase())} (MLflow v${escapeHtml(srv.mlflow_champion_version || "7")} · ${Number(srv.intent_count || 117)} intents)</strong>
        <div class="muted-sm">Chưa có chu kỳ Retrain hoặc thay đổi Champion nào trong phiên làm việc này.</div>
      </div>`;

  const listHtml = notifications.length
    ? notifications
        .map((n) => {
          const isChanged = Boolean(n.champion_changed);
          const badgeClass =
            n.event_type === "CHAMPION_PROMOTED"
              ? "badge-green"
              : n.event_type === "CHAMPION_UNCHANGED"
                ? "badge-amber"
                : n.event_type === "CHAMPION_ROLLBACK"
                  ? "badge-blue"
                  : n.event_type === "RETRAIN_STARTED"
                    ? "badge-brand"
                    : "badge-neutral";
          const badgeLabel =
            n.event_type === "CHAMPION_PROMOTED"
              ? "ĐÃ ĐỔI CHAMPION"
              : n.event_type === "CHAMPION_UNCHANGED"
                ? "GIỮ NGUYÊN CHAMPION"
                : n.event_type === "CHAMPION_ROLLBACK"
                  ? "ROLLBACK CHAMPION"
                  : n.event_type === "RETRAIN_STARTED"
                    ? "BẮT ĐẦU RETRAIN"
                    : n.event_type;
          const inspectBtn =
            typeof onInspectVersion === "function" && n.mlflow_model_version && n.event_type !== "CHAMPION_ROLLBACK"
              ? `<button type="button" class="btn btn-xs btn-outline" data-notif-inspect-ver="${escapeHtml(n.mlflow_model_version)}">${icon("database", 11)} Xem dữ liệu train thêm</button>`
              : "";
          const mlflowBtn = n.mlflow_run_url
            ? `<a class="btn btn-xs btn-mlflow" href="${escapeHtml(n.mlflow_run_url)}" target="_blank" rel="noopener noreferrer">${icon("external", 11)} MLflow Run</a>`
            : "";

          return `
            <div class="notif-item ${isChanged ? "notif-item-changed" : ""}">
              <div class="notif-item-top">
                <span class="badge ${badgeClass}">${escapeHtml(badgeLabel)}</span>
                <span class="muted-sm">${escapeHtml(formatShortTimestamp(n.created_at))}</span>
              </div>
              <div class="notif-item-title">${escapeHtml(n.title || "")}</div>
              <div class="muted-sm">${escapeHtml(n.message || "")}</div>
              ${
                inspectBtn || mlflowBtn
                  ? `<div class="notif-item-actions">${inspectBtn}${mlflowBtn}</div>`
                  : ""
              }
            </div>`;
        })
        .join("")
    : renderEmptyState(
        "bell",
        "Chưa có thông báo Retrain nào",
        "Khi bắt đầu Retrain hoặc hoàn tất đánh giá 5 cổng G1–G5, thông báo tiến trình và trạng thái đổi Champion sẽ hiển thị tại đây."
      );

  body.innerHTML = `
    <div class="modal-body">
      <div class="card-header" style="margin-bottom:10px;">
        <div>
          <h3 class="modal-title" style="margin:0;">${icon("bell", 16)} Trung tâm Thông báo Retrain &amp; Champion</h3>
          <p class="muted-sm">Theo dõi trực tiếp tiến trình huấn luyện lại và quyết định thay đổi / giữ nguyên @champion</p>
        </div>
        <button type="button" class="btn btn-xs btn-outline" id="btn-close-notif-modal">${icon("x", 13)} Đóng</button>
      </div>
      ${runningSection}
      ${latestSummary}
      <div class="notif-list">${listHtml}</div>
    </div>
  `;

  const closeModal = () => {
    backdrop.classList.add("hidden");
    document.removeEventListener("keydown", onEsc);
  };
  const onEsc = (e) => {
    if (e.key === "Escape") closeModal();
  };

  backdrop.classList.remove("hidden");
  document.addEventListener("keydown", onEsc);
  backdrop.onclick = (e) => {
    if (e.target === backdrop) closeModal();
  };
  document.getElementById("btn-close-notif-modal")?.addEventListener("click", closeModal);
  body.querySelectorAll("[data-notif-inspect-ver]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ver = btn.dataset.notifInspectVer;
      closeModal();
      if (typeof onInspectVersion === "function" && ver) {
        onInspectVersion(ver);
      }
    });
  });
}
