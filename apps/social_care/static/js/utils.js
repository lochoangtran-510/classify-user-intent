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

export async function ensurePortalAuth(requiredRoles, portalName) {
  const me = await apiJson("/api/auth/me");
  const userPill = document.getElementById(`${portalName}-auth-user`);
  const logoutBtn = document.getElementById(`btn-${portalName}-logout`);

  const syncHeaderUser = (user) => {
    if (userPill) {
      if (user) {
        userPill.textContent = `${user.email} (${user.role})`;
        userPill.classList.remove("hidden");
      } else {
        userPill.classList.add("hidden");
      }
    }
    if (logoutBtn) {
      logoutBtn.classList.toggle("hidden", !user);
      logoutBtn.onclick = async () => {
        await apiJson("/api/auth/logout", { method: "POST" });
        window.location.reload();
      };
    }
  };

  if (!me.rbac_enforced) {
    syncHeaderUser(me.user);
    return me;
  }

  if (me.authenticated && me.user && requiredRoles.includes(me.user.role)) {
    syncHeaderUser(me.user);
    return me;
  }

  const modal = document.getElementById("rbac-auth-modal");
  const titleEl = document.getElementById("auth-modal-title");
  const descEl = document.getElementById("auth-modal-desc");
  const roleBadge = document.getElementById("auth-role-badge");
  const emailInput = document.getElementById("auth-email");
  const passInput = document.getElementById("auth-password");
  const errEl = document.getElementById("auth-error-msg");
  const form = document.getElementById("rbac-login-form");

  const isMlops = portalName === "mlops";
  if (titleEl) {
    titleEl.textContent = isMlops
      ? "Đăng nhập MLOps Admin (/mlops)"
      : "Đăng nhập Bàn Nhân viên CSKH (/staff)";
  }
  if (roleBadge) {
    roleBadge.textContent = isMlops ? "Yêu cầu vai trò: mlops_admin" : "Yêu cầu vai trò: staff / mlops_admin";
  }
  if (descEl && me.authenticated && me.user) {
    descEl.textContent = `Bạn đang đăng nhập là ${me.user.email} (${me.user.role}) — không đủ quyền vào cổng này. Vui lòng đăng nhập tài khoản phù hợp.`;
  }
  if (emailInput && !emailInput.value) {
    emailInput.value = isMlops ? "mlops@luma.vn" : "staff@luma.vn";
  }

  modal?.classList.remove("hidden");

  return new Promise((resolve) => {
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
        syncHeaderUser(res.user);
        showToast(`Đăng nhập thành công: ${res.user.name}`, "success");
        resolve({ rbac_enforced: true, authenticated: true, user: res.user });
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

    modal?.querySelectorAll("[data-quick-login]").forEach((btn) => {
      btn.onclick = async () => {
        const targetRole = btn.dataset.quickLogin;
        const email = targetRole === "mlops_admin" ? "mlops@luma.vn" : "staff@luma.vn";
        const password = targetRole === "mlops_admin" ? "luma-admin" : "luma-staff";
        if (emailInput) emailInput.value = email;
        if (passInput) passInput.value = password;
        await submitLogin(email, password);
      };
    });
  });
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
