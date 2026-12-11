import { icon } from "./icons.js";
import {
  apiJson,
  authorInitials,
  avatarBg,
  bindCtrlEnter,
  escapeHtml,
  getRichCardById,
  normalizeCustomerReplyText,
  openRichCardModal,
  renderEmptyState,
  renderRichCardsHtml,
  showToast,
  startLoadingWithColdStart,
} from "./utils.js";

const PUBLIC_PRESETS = [
  {
    iconName: "utensils",
    label: "Nhà hàng giá tốt TP.HCM",
    postId: "post-dining-fine",
    text: "Tôi muốn đặt nhà hàng với giá tốt ở thành phố Hồ Chí Minh",
  },
  {
    iconName: "plane",
    label: "Hành lý xách tay Đà Nẵng",
    postId: "post-travel-flights",
    text: "Hành lý xách tay đi Đà Nẵng được mang tối đa mấy kg?",
  },
  {
    iconName: "building",
    label: "Đặt phòng khách sạn Đà Nẵng",
    postId: "post-travel-flights",
    text: "Tìm giúp mình phòng khách sạn có đánh giá tốt gần biển Đà Nẵng",
  },
  {
    iconName: "creditCard",
    label: "Hỏi về thẻ bị từ chối",
    postId: "post-payment-cards",
    text: "Thẻ của tôi vừa bị từ chối thanh toán khi đặt vé!",
  },
];

const DM_PRESETS = [
  {
    iconName: "package",
    label: "Tra trạng thái đơn hàng",
    postId: "post-payment-cards",
    text: "Kiểm tra giúp mình trạng thái đơn hàng vừa đặt với.",
  },
  {
    iconName: "creditCard",
    label: "Thẻ bị từ chối thanh toán",
    postId: "post-payment-cards",
    text: "Thẻ của tôi vừa bị từ chối thanh toán khi đặt vé!",
  },
  {
    iconName: "globe",
    label: "Chuyển 500 USD ra nước ngoài",
    postId: "post-payment-cards",
    text: "Can I transfer 500 USD from card 4532-1234-5678-9012? Call me 0912345678",
  },
  {
    iconName: "briefcase",
    label: "Báo thất lạc hành lý",
    postId: "post-travel-flights",
    text: "Mình bị mất hành lý ở sân bay Nội Bài, cần hỗ trợ gấp!",
  },
  {
    iconName: "utensils",
    label: "Hủy đặt bàn tối nay",
    postId: "post-dining-fine",
    text: "Cho mình hủy đặt bàn tối nay ở nhà hàng biển nhé.",
  },
];

const CATEGORY_VISUALS = {
  travel: { coverImg: "/static/images/cover_flights.jpg", rating: "4.9 ★" },
  dining: { coverImg: "/static/images/cover_dining.jpg", rating: "4.8 ★" },
  mobility: { coverImg: "/static/images/cover_mobility.jpg", rating: "4.9 ★" },
  payment: { coverImg: "/static/images/cover_payment.jpg", rating: "5.0 ★" },
};

const state = {
  customerView: "public", // 'public' | 'dm'
  customerProfile: "Minh Khoa",
  selectedPostId: null,
  publicSearchQuery: "",
  highlightedCommentId: null,
  posts: [],
  dmMessages: [],
  postsRenderedOnce: false,
};

function switchCustomerView(view) {
  state.customerView = view;
  document.querySelectorAll("[data-customer-view]").forEach((btn) => {
    const isActive = btn.dataset.customerView === view;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });

  document.getElementById("customer-view-public")?.classList.toggle("hidden", view !== "public");
  document.getElementById("customer-view-dm")?.classList.toggle("hidden", view !== "dm");

  // Keep Private DM clean and distraction-free without storefront cards stacked above it.
  document.getElementById("posts-grid")?.classList.toggle("hidden", view === "dm");
  document.getElementById("storefront-hero")?.classList.toggle("hero-compact", view === "dm");

  if (view === "dm") {
    refreshCustomerDmInbox();
  }
}

function renderCustomerPresets() {
  const pubWrap = document.getElementById("public-presets");
  if (pubWrap) {
    pubWrap.innerHTML = PUBLIC_PRESETS.map(
      (p, idx) =>
        `<button type="button" class="preset-btn" data-pub-preset="${idx}">${icon(p.iconName, 13)}<span>${escapeHtml(p.label)}</span></button>`
    ).join("");
  }

  const dmWrap = document.getElementById("dm-presets");
  if (dmWrap) {
    dmWrap.innerHTML = DM_PRESETS.map(
      (p, idx) =>
        `<button type="button" class="preset-btn" data-dm-preset="${idx}">${icon(p.iconName, 13)}<span>${escapeHtml(p.label)}</span></button>`
    ).join("");
  }
}

function renderInitialSkeletons() {
  const grid = document.getElementById("posts-grid");
  if (grid && !state.postsRenderedOnce) {
    grid.innerHTML = Array.from({ length: 4 })
      .map(() => `<div class="skeleton skeleton-post"></div>`)
      .join("");
  }
  const feed = document.getElementById("public-comments-feed");
  if (feed && !state.postsRenderedOnce) {
    feed.innerHTML = Array.from({ length: 3 })
      .map(() => `<div class="skeleton skeleton-line"></div>`)
      .join("");
  }
}

function syncPostCardSelectionUI() {
  const grid = document.getElementById("posts-grid");
  if (!grid) return;
  grid.querySelectorAll(".post-card").forEach((card) => {
    const isSelected = state.selectedPostId === card.dataset.postId;
    card.classList.toggle("selected", isSelected);
    card.setAttribute("aria-pressed", String(isSelected));
    const cta = card.querySelector(".post-cta-link");
    if (cta) cta.textContent = isSelected ? "Đang lọc ✓" : "Xem hỏi đáp →";
  });
}

function renderCustomerPosts(posts) {
  state.posts = posts;

  ["public-post", "dm-post"].forEach((id) => {
    const sel = document.getElementById(id);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = posts
      .map((p) => `<option value="${escapeHtml(p.post_id)}">${escapeHtml(p.title_vi)}</option>`)
      .join("");
    if (prev && posts.some((p) => p.post_id === prev)) {
      sel.value = prev;
    }
  });

  const grid = document.getElementById("posts-grid");
  if (!grid) return;

  // Avoid remounting cover <img> elements if cards already exist — just update counts & selection.
  if (state.postsRenderedOnce && grid.querySelectorAll(".post-card").length === posts.length) {
    posts.forEach((p) => {
      const card = grid.querySelector(`.post-card[data-post-id="${CSS.escape(p.post_id)}"]`);
      if (!card) return;
      const pill = card.querySelector(".post-comment-pill");
      const pubCnt = Number(p.public_comment_count ?? p.comment_count ?? 0);
      if (pill) pill.innerHTML = `${icon("message", 13)}<span>${pubCnt} hỏi đáp</span>`;
    });
    syncPostCardSelectionUI();
    return;
  }

  grid.innerHTML = posts
    .map((p) => {
      const vis = CATEGORY_VISUALS[p.category] || CATEGORY_VISUALS.travel;
      const selected = state.selectedPostId === p.post_id;
      const pubCnt = Number(p.public_comment_count ?? p.comment_count ?? 0);
      return `
      <article class="post-card ${selected ? "selected" : ""}"
               data-post-id="${escapeHtml(p.post_id)}"
               role="button"
               tabindex="0"
               aria-pressed="${selected ? "true" : "false"}">
        <div class="post-cover">
          <img class="post-cover-img" src="${escapeHtml(vis.coverImg)}" alt="${escapeHtml(p.title_vi)}" loading="lazy" />
          <div class="post-cover-top">
            <span class="post-cat-tag">${escapeHtml(p.badge)}</span>
            <span class="post-rating">${vis.rating}</span>
          </div>
          <div class="post-cover-bottom">
            <span class="post-price-pill">${escapeHtml(p.price_label)}</span>
          </div>
        </div>
        <div class="post-body">
          <div>
            <h3>${escapeHtml(p.title_vi)}</h3>
            <p>${escapeHtml(p.summary_vi)}</p>
          </div>
          <div class="post-card-footer">
            <span class="post-comment-pill">${icon("message", 13)}<span>${pubCnt} hỏi đáp</span></span>
            <span class="post-cta-link">${selected ? "Đang lọc ✓" : "Xem hỏi đáp →"}</span>
          </div>
        </div>
      </article>`;
    })
    .join("");

  state.postsRenderedOnce = true;
}

function renderCustomerPublicCommentHtml(c, postTitle) {
  const redirected = Boolean(Number(c.privacy_redirected));
  if (redirected) {
    const isMine = String(c.author_name || "").toLowerCase() === state.customerProfile.toLowerCase();
    return `
      <div class="privacy-shield-card">
        <div class="privacy-shield-head">
          <span>${icon("lock", 13)} Bình luận của ${escapeHtml(c.author_name)} đã được ẩn tự động để bảo mật</span>
          <span class="badge badge-shield">Chuyển sang Hộp thư riêng</span>
        </div>
        <div class="privacy-shield-body">
          Để bảo vệ thông tin thẻ/tài khoản cá nhân, Luma đã tự động chuyển yêu cầu này sang kênh <strong>Tin nhắn riêng CSKH (DM)</strong>${c.ticket_id ? ` và mở phiếu hỗ trợ bảo mật <strong>${escapeHtml(c.ticket_id)}</strong>` : ""}.
          ${isMine ? `<button type="button" class="inline-link-btn" data-open-my-dm="1">Xem trong Hộp thư riêng của bạn →</button>` : ""}
        </div>
      </div>`;
  }

  let replyHtml = "";
  if (c.action_type === "AUTO_REPLY" && c.reply_text) {
    const cleanReply = normalizeCustomerReplyText(c.reply_text);
    replyHtml = `
      <div class="reply-thread reply-auto">
        <div class="reply-head">${icon("check", 13)} Luma Travel &amp; Dining · Phản hồi chính thức</div>
        <div>${escapeHtml(cleanReply)}</div>
        ${renderRichCardsHtml(c.rich_cards, { compact: false, interactive: true, audience: "customer" })}
      </div>`;
  } else if (c.action_type === "OOD_BLOCK") {
    replyHtml = `
      <div class="reply-thread reply-ood">
        <div class="reply-head">${icon("clock", 13)} Luma CSKH · Đang chuyển tư vấn viên</div>
        <div>Cảm ơn bạn đã quan tâm! Yêu cầu này cần tư vấn viên kiểm tra chi tiết, đội ngũ Luma sẽ phản hồi sớm nhất cho bạn.</div>
      </div>`;
  }

  const staffReplyHtml = c.staff_reply_text
    ? `
      <div class="reply-thread reply-staff-manual">
        <div class="reply-head">${icon("headset", 13)} ${escapeHtml(c.staff_replied_by || "Chuyên viên CSKH Luma")} · Phản hồi trực tiếp</div>
        <div>${escapeHtml(c.staff_reply_text)}</div>
      </div>`
    : "";

  const isHighlighted = state.highlightedCommentId && c.comment_id === state.highlightedCommentId;

  return `
    <div class="comment-item ${isHighlighted ? "comment-highlight" : ""}" data-comment-id="${escapeHtml(c.comment_id || "")}">
      <div class="comment-head">
        <div class="comment-user">
          <div class="avatar" style="background:${avatarBg(c.author_name)}">${escapeHtml(authorInitials(c.author_name))}</div>
          <div class="comment-user-meta">
            <div class="comment-author">${escapeHtml(c.author_name)}</div>
            <div class="comment-service-tag">${escapeHtml(postTitle || "Luma Travel & Dining")}</div>
          </div>
        </div>
        <span class="badge badge-public">${icon("message", 12)} Hỏi đáp công khai</span>
      </div>
      <div class="comment-original">${escapeHtml(c.original_text)}</div>
      ${replyHtml}
      ${staffReplyHtml}
    </div>`;
}

function renderCustomerPublicFeed() {
  const posts = state.posts || [];
  const postTitleById = Object.fromEntries(posts.map((p) => [p.post_id, p.title_vi]));
  const clearBtn = document.getElementById("btn-clear-post-filter");
  const subtitle = document.getElementById("public-feed-subtitle");
  clearBtn?.classList.toggle("hidden", !state.selectedPostId);

  let items = [];
  posts.forEach((p) => {
    if (!state.selectedPostId || state.selectedPostId === p.post_id) {
      (p.comments || []).forEach((c) => items.push(c));
    }
  });
  items.sort((a, b) => String(b.created_at).localeCompare(String(a.created_at)));

  const q = state.publicSearchQuery.trim().toLowerCase();
  if (q) {
    items = items.filter(
      (c) =>
        !Number(c.privacy_redirected) &&
        (String(c.original_text || "").toLowerCase().includes(q) ||
          String(c.author_name || "").toLowerCase().includes(q))
    );
  }

  if (subtitle) {
    subtitle.textContent = state.selectedPostId
      ? `Đang lọc hỏi đáp của: ${postTitleById[state.selectedPostId] || state.selectedPostId}`
      : "Chỉ hiển thị câu hỏi công khai · Tin nhắn cá nhân luôn được giữ kín";
  }
  const countPill = document.getElementById("public-count-pill");
  if (countPill) countPill.textContent = `${items.length} hỏi đáp`;

  const feed = document.getElementById("public-comments-feed");
  if (!feed) return;
  if (!items.length) {
    feed.innerHTML = renderEmptyState(
      "message",
      "Chưa có hỏi đáp nào khớp bộ lọc",
      "Hãy thử đổi từ khóa tìm kiếm hoặc đặt câu hỏi mới ở khung bên trái."
    );
    return;
  }

  feed.innerHTML = items
    .slice(0, 50)
    .map((c) => renderCustomerPublicCommentHtml(c, postTitleById[c.post_id]))
    .join("");
}

function renderCustomerDmFeed(messages) {
  state.dmMessages = messages;
  const badge = document.getElementById("customer-dm-badge");
  const ownerActive = document.getElementById("dm-active-customer-name");
  const ownerHead = document.getElementById("dm-inbox-owner");
  const countEl = document.getElementById("dm-thread-count");
  if (badge) badge.textContent = String(messages.length);
  if (ownerActive) ownerActive.textContent = state.customerProfile;
  if (ownerHead) ownerHead.textContent = state.customerProfile;
  if (countEl) countEl.textContent = `${messages.length} tin nhắn riêng`;

  const feed = document.getElementById("dm-chat-feed");
  if (!feed) return;
  if (!messages.length) {
    feed.innerHTML = renderEmptyState(
      "lock",
      `Hộp thư riêng của ${state.customerProfile} đang trống`,
      "Chọn một tình huống mẫu bên trái hoặc gửi yêu cầu hỗ trợ riêng tư về đơn hàng, thẻ hay đặt bàn."
    );
    return;
  }

  const ordered = [...messages].reverse();
  feed.innerHTML = ordered
    .map((m) => {
      const redirectedTag = Number(m.privacy_redirected)
        ? " · Tự động bảo vệ từ bình luận công khai"
        : "";
      let botClass = "dm-auto";
      let botIcon = "check";
      let botTitle = "Trợ lý Luma (Riêng tư)";
      let botBody = normalizeCustomerReplyText(m.reply_text || "");
      if (m.action_type === "URGENT_TICKET") {
        botClass = "dm-ticket";
        botIcon = "alert";
        botTitle = `Phiếu hỗ trợ bảo mật ${m.ticket_id || ""} · Ưu tiên cao`;
      } else if (m.action_type === "OOD_BLOCK") {
        botClass = "dm-ood";
        botIcon = "headset";
        botTitle = "Đã chuyển chuyên viên CSKH trực tiếp";
        botBody =
          "Yêu cầu của bạn cần chuyên viên kiểm tra trực tiếp để đảm bảo an toàn tài khoản. Nhân viên Luma sẽ phản hồi ngay trong hộp thư riêng này.";
      }
      const staffDmHtml = m.staff_reply_text
        ? `
          <div class="dm-bubble-bot-wrap">
            <div class="dm-bubble-bot dm-staff-manual">
              <div class="reply-head">${icon("headset", 13)}<span>${escapeHtml(m.staff_replied_by || "Chuyên viên CSKH Luma")} · Trả lời trực tiếp</span></div>
              <div>${escapeHtml(m.staff_reply_text)}</div>
            </div>
          </div>`
        : "";
      return `
        <div class="dm-exchange">
          <div class="dm-bubble-user-wrap">
            <div class="dm-bubble-user">${escapeHtml(m.original_text)}</div>
            <div class="dm-meta-caption">${escapeHtml(m.author_name)} · ${escapeHtml(m.post_title_vi || "Hỗ trợ riêng tư")}${redirectedTag}</div>
          </div>
          <div class="dm-bubble-bot-wrap">
            <div class="dm-bubble-bot ${botClass}">
              <div class="reply-head">${icon(botIcon, 13)}<span>${escapeHtml(botTitle)}</span></div>
              <div>${escapeHtml(botBody)}</div>
              ${renderRichCardsHtml(m.rich_cards, { compact: true, interactive: true, audience: "customer" })}
            </div>
          </div>
          ${staffDmHtml}
        </div>`;
    })
    .join("");
  feed.scrollTop = feed.scrollHeight;
}

function renderCustomerBookings(bookings) {
  const strip = document.getElementById("customer-bookings-strip");
  if (!strip) return;
  if (!Array.isArray(bookings) || !bookings.length) {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  strip.classList.remove("hidden");
  strip.innerHTML = `
    <div class="bookings-strip-head">
      <strong>${icon("check", 14)} Đơn đặt dịch vụ đã lưu của ${escapeHtml(state.customerProfile)} (${bookings.length})</strong>
      <span class="muted-sm">Lưu bền vững trong cơ sở dữ liệu Luma</span>
    </div>
    <div class="bookings-pill-row">
      ${bookings
        .slice(0, 6)
        .map(
          (b) => `
          <div class="booking-chip">
            <code>${escapeHtml(b.booking_id)}</code>
            <strong>${escapeHtml(b.title)}</strong>
            ${b.price ? `<span class="text-brand">${escapeHtml(b.price)}</span>` : ""}
            <span class="badge badge-green">${escapeHtml(b.status)}</span>
          </div>`
        )
        .join("")}
    </div>`;
}

async function refreshCustomerBookings() {
  try {
    const data = await apiJson(
      `/api/bookings?customer_name=${encodeURIComponent(state.customerProfile)}&limit=10`
    );
    renderCustomerBookings(data.bookings || []);
  } catch {
    // Ignore transient booking fetch errors
  }
}

async function refreshCustomerDmInbox() {
  const data = await apiJson(
    `/api/messages?channel=private_dm&author_name=${encodeURIComponent(state.customerProfile)}&limit=100`
  );
  renderCustomerDmFeed(data.messages || []);
}

export async function refreshCustomerPortal() {
  const [postsData, dmData, bookingsData] = await Promise.all([
    apiJson("/api/posts?channel=public_comment&limit_per_post=60"),
    apiJson(
      `/api/messages?channel=private_dm&author_name=${encodeURIComponent(state.customerProfile)}&limit=100`
    ),
    apiJson(
      `/api/bookings?customer_name=${encodeURIComponent(state.customerProfile)}&limit=10`
    ).catch(() => ({ bookings: [] })),
  ]);
  renderCustomerPosts(postsData.posts || []);
  renderCustomerPublicFeed();
  renderCustomerDmFeed(dmData.messages || []);
  renderCustomerBookings(bookingsData.bookings || []);
}

function bindCustomerEvents() {
  document.querySelectorAll("[data-customer-view]").forEach((btn) => {
    btn.addEventListener("click", () => switchCustomerView(btn.dataset.customerView));
  });

  document.getElementById("btn-hero-public")?.addEventListener("click", () => {
    switchCustomerView("public");
    document.getElementById("public-text")?.focus();
  });
  document.getElementById("btn-hero-dm")?.addEventListener("click", () => {
    switchCustomerView("dm");
    document.getElementById("dm-text")?.focus();
  });
  document.getElementById("btn-inline-open-dm")?.addEventListener("click", () => {
    switchCustomerView("dm");
  });

  document.getElementById("customer-profile-select")?.addEventListener("change", async (e) => {
    state.customerProfile = e.target.value;
    await Promise.all([refreshCustomerDmInbox(), refreshCustomerBookings()]);
    renderCustomerPublicFeed();
  });

  document.getElementById("btn-clear-post-filter")?.addEventListener("click", () => {
    state.selectedPostId = null;
    syncPostCardSelectionUI();
    renderCustomerPublicFeed();
  });

  document.getElementById("public-search-input")?.addEventListener("input", (e) => {
    state.publicSearchQuery = e.target.value || "";
    renderCustomerPublicFeed();
  });

  // Event delegation for Service Cards (click + keyboard Enter/Space)
  const postsGrid = document.getElementById("posts-grid");
  const selectPostCard = (card) => {
    if (!card) return;
    const pid = card.dataset.postId;
    state.selectedPostId = state.selectedPostId === pid ? null : pid;
    if (state.selectedPostId) {
      const pubSel = document.getElementById("public-post");
      const dmSel = document.getElementById("dm-post");
      if (pubSel) pubSel.value = state.selectedPostId;
      if (dmSel) dmSel.value = state.selectedPostId;
    }
    syncPostCardSelectionUI();
    renderCustomerPublicFeed();
  };
  postsGrid?.addEventListener("click", (e) => {
    selectPostCard(e.target.closest(".post-card"));
  });
  postsGrid?.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      const card = e.target.closest(".post-card");
      if (card) {
        e.preventDefault();
        selectPostCard(card);
      }
    }
  });

  // Event delegation for Preset chips
  document.getElementById("public-presets")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-pub-preset]");
    if (!btn) return;
    const preset = PUBLIC_PRESETS[Number(btn.dataset.pubPreset)];
    if (!preset) return;
    document.getElementById("public-post").value = preset.postId;
    const textarea = document.getElementById("public-text");
    textarea.value = preset.text;
    textarea.focus();
  });

  document.getElementById("dm-presets")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-dm-preset]");
    if (!btn) return;
    const preset = DM_PRESETS[Number(btn.dataset.dmPreset)];
    if (!preset) return;
    document.getElementById("dm-post").value = preset.postId;
    const textarea = document.getElementById("dm-text");
    textarea.value = preset.text;
    textarea.focus();
  });

  // Event delegation for Rich Cards & "open my DM" links inside Customer Portal
  document.getElementById("portal-customer")?.addEventListener("click", (e) => {
    const dmBtn = e.target.closest("[data-open-my-dm]");
    if (dmBtn) {
      switchCustomerView("dm");
      return;
    }
    const richCardBtn = e.target.closest("[data-rich-card-id]");
    if (richCardBtn) {
      const card = getRichCardById(richCardBtn.dataset.richCardId);
      if (card) {
        openRichCardModal(card, {
          customerName: state.customerProfile,
          onBooked: refreshCustomerBookings,
        });
      }
    }
  });

  // Ctrl/Cmd + Enter shortcut for both forms
  const publicForm = document.getElementById("public-comment-form");
  const dmForm = document.getElementById("dm-comment-form");
  bindCtrlEnter(document.getElementById("public-text"), publicForm);
  bindCtrlEnter(document.getElementById("dm-text"), dmForm);

  // Submit public comment (no duplicate card rendering!)
  publicForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const textarea = document.getElementById("public-text");
    const text = textarea.value.trim();
    const postId = document.getElementById("public-post").value;
    if (!text) {
      showToast("Vui lòng nhập nội dung câu hỏi.", "error");
      return;
    }
    const btn = document.getElementById("btn-submit-public");
    const stopLoading = startLoadingWithColdStart(
      document.getElementById("public-loading-hint"),
      "Đang gửi câu hỏi tới trợ lý Luma...",
      "Đang đánh thức GPU Modal T4, vui lòng chờ thêm vài giây..."
    );
    btn.disabled = true;
    try {
      const res = await apiJson("/api/comments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          post_id: postId,
          author_name: state.customerProfile,
          channel: "public_comment",
        }),
      });
      textarea.value = "";
      const fb = document.getElementById("public-feedback-box");
      if (Number(res.comment.privacy_redirected)) {
        fb.classList.remove("hidden");
        fb.innerHTML = `
          <div class="privacy-shield-head">${icon("shieldCheck", 14)} Đã tự động bảo vệ quyền riêng tư</div>
          <p class="muted-sm">
            Câu hỏi có chứa thông tin tài khoản/sự cố cá nhân nên đã được chuyển sang <strong>Hộp thư Tin nhắn riêng CSKH</strong>.
            <button type="button" class="inline-link-btn" data-open-my-dm="1">Mở Hộp thư riêng ngay →</button>
          </p>`;
        showToast("Yêu cầu riêng tư đã tự động chuyển sang Hộp thư kín CSKH!", "info");
      } else {
        fb.classList.add("hidden");
        fb.innerHTML = "";
        if (state.selectedPostId && state.selectedPostId !== postId) {
          state.selectedPostId = null;
          syncPostCardSelectionUI();
        }
        state.highlightedCommentId = res.comment.comment_id;
        showToast("Đã gửi câu hỏi — xem phản hồi ngay phía bên phải!", "success");
        setTimeout(() => {
          state.highlightedCommentId = null;
          document.querySelector(".comment-item.comment-highlight")?.classList.remove("comment-highlight");
        }, 3000);
      }
      await refreshCustomerPortal();
      document.getElementById("public-comments-feed")?.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      stopLoading();
      btn.disabled = false;
    }
  });

  // Submit private DM
  dmForm?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const textarea = document.getElementById("dm-text");
    const text = textarea.value.trim();
    const postId = document.getElementById("dm-post").value;
    if (!text) {
      showToast("Vui lòng nhập nội dung tin nhắn riêng.", "error");
      return;
    }
    const btn = document.getElementById("btn-submit-dm");
    const stopLoading = startLoadingWithColdStart(
      document.getElementById("dm-loading-hint"),
      "Đang kết nối trợ lý hỗ trợ bảo mật...",
      "Đang đánh thức GPU Modal T4, vui lòng chờ thêm vài giây..."
    );
    btn.disabled = true;
    try {
      const consentChecked = Boolean(document.getElementById("dm-consent-checkbox")?.checked);
      await apiJson("/api/comments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text,
          post_id: postId,
          author_name: state.customerProfile,
          channel: "private_dm",
          training_consent: consentChecked,
        }),
      });
      textarea.value = "";
      showToast("Đã gửi tin nhắn riêng bảo mật tới CSKH Luma!", "success");
      await refreshCustomerDmInbox();
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      stopLoading();
      btn.disabled = false;
    }
  });
}

export async function initCustomerPortal() {
  renderCustomerPresets();
  renderInitialSkeletons();
  bindCustomerEvents();
  await refreshCustomerPortal();
}
