import { escapeHtml, formatPct } from "./utils.js";

/**
 * Attach instant HTML hover/focus tooltips to interactive SVG points.
 */
function bindSvgTooltips(container) {
  const tooltip = container.querySelector(".chart-tooltip");
  const svg = container.querySelector("svg");
  if (!tooltip || !svg) return;

  const show = (target) => {
    const title = target.dataset.tipTitle || "";
    const sub = target.dataset.tipSub || "";
    if (!title && !sub) return;
    tooltip.innerHTML = `<strong>${escapeHtml(title)}</strong><div class="chart-tooltip-sub">${escapeHtml(sub)}</div>`;
    tooltip.classList.remove("hidden");

    const boxRect = container.getBoundingClientRect();
    const ptRect = target.getBoundingClientRect();
    const left = Math.min(
      Math.max(ptRect.left + ptRect.width / 2 - boxRect.left, 90),
      Math.max(90, boxRect.width - 90)
    );
    const top = Math.max(ptRect.top - boxRect.top, 46);
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  };

  const hide = () => tooltip.classList.add("hidden");

  container.querySelectorAll("[data-tip-title]").forEach((el) => {
    el.addEventListener("mouseenter", () => show(el));
    el.addEventListener("focus", () => show(el));
    el.addEventListener("mouseleave", hide);
    el.addEventListener("blur", hide);
  });
}

/**
 * Staff Portal: Demo OOD Window Trend (window size 250, 8% thesis drift threshold).
 */
export function renderDemoWindowsSvg(container, windows) {
  if (!container) return;
  if (!windows.length) {
    container.innerHTML = "";
    return;
  }

  const width = 540;
  const height = 166;
  const padL = 42;
  const padR = 20;
  const padT = 22;
  const padB = 30;
  const chartW = width - padL - padR;
  const chartH = height - padT - padB;
  const maxY = Math.max(0.28, ...windows.map((w) => Number(w.ood_rate || 0) * 1.18));

  const xAt = (idx) =>
    windows.length === 1 ? padL + chartW / 2 : padL + (idx / (windows.length - 1)) * chartW;
  const yAt = (val) => padT + chartH - (Number(val) / maxY) * chartH;

  const threshY = yAt(0.08);
  const pts = windows.map((w, i) => `${xAt(i).toFixed(1)},${yAt(w.ood_rate).toFixed(1)}`);
  const areaMarkup =
    windows.length > 1
      ? `<polygon points="${xAt(0).toFixed(1)},${padT + chartH} ${pts.join(" ")} ${xAt(windows.length - 1).toFixed(1)},${padT + chartH}" fill="url(#demoOodArea)" />
         <polyline fill="none" stroke="var(--chart-line)" stroke-width="2.5" stroke-linejoin="round" points="${pts.join(" ")}" />`
      : `<line x1="${padL}" y1="${yAt(windows[0].ood_rate).toFixed(1)}" x2="${width - padR}" y2="${yAt(windows[0].ood_rate).toFixed(1)}" stroke="var(--chart-line)" stroke-width="2" stroke-dasharray="3 4" opacity="0.5" />`;

  const dots = windows
    .map((w, i) => {
      const cx = xAt(i).toFixed(1);
      const cy = yAt(w.ood_rate).toFixed(1);
      const strokeColor = w.drift_alert ? "#dc2626" : "var(--chart-line)";
      const label = windows.length > 5 ? `W${w.window_index}` : `W${w.window_index} (${w.sample_count}/250)`;
      return `
        <g class="chart-point-hit" tabindex="0"
           data-tip-title="Cửa sổ ${escapeHtml(w.window_id)} · OOD ${formatPct(w.ood_rate)}"
           data-tip-sub="${w.ood_count} OOD / ${w.sample_count} mẫu · ${w.drift_alert ? "DRIFT_ALERT (≥ 8%)" : "Ổn định (< 8%)"}">
          <circle cx="${cx}" cy="${cy}" r="11" fill="transparent" />
          <circle cx="${cx}" cy="${cy}" r="5" fill="#fff" stroke="${strokeColor}" stroke-width="2.5" />
          <text x="${cx}" y="${(Number(cy) - 10).toFixed(1)}" text-anchor="middle" font-size="10.5" fill="${strokeColor}" font-weight="700">${formatPct(w.ood_rate)}</text>
        </g>
        <text x="${cx}" y="${height - 8}" text-anchor="middle" font-size="10.5" fill="#64748b" font-weight="600">${label}</text>`;
    })
    .join("");

  container.innerHTML = `
    <p class="chart-subtitle">Xu hướng OOD Rate theo cửa sổ 250 tương tác (ngưỡng Drift Alert Luận văn = 8%)</p>
    <div class="chart-wrap">
      <div class="chart-tooltip hidden" role="tooltip"></div>
      <svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="Biểu đồ cửa sổ drift demo">
        <defs>
          <linearGradient id="demoOodArea" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--chart-line)" stop-opacity="0.22" />
            <stop offset="100%" stop-color="var(--chart-line)" stop-opacity="0.01" />
          </linearGradient>
        </defs>
        <line x1="${padL}" y1="${(padT + chartH).toFixed(1)}" x2="${width - padR}" y2="${(padT + chartH).toFixed(1)}" stroke="#e2e8f0" stroke-width="1" />
        <line x1="${padL}" y1="${threshY.toFixed(1)}" x2="${width - padR}" y2="${threshY.toFixed(1)}" stroke="#dc2626" stroke-dasharray="5 4" stroke-width="1.35" />
        <text x="6" y="${(threshY + 4).toFixed(1)}" font-size="10.5" fill="#dc2626" font-weight="700">8%</text>
        ${areaMarkup}
        ${dots}
      </svg>
    </div>`;

  bindSvgTooltips(container);
}

/**
 * MLOps Portal: Real 6,000-request 24-window timeline with aligned X-axis (0..6000),
 * 8% trigger threshold dashed line, interactive hover tooltip, and clickable G1-G5 cycle markers.
 */
export function renderHistory6000Svg(container, windows, cycles, onSelectCycle) {
  if (!container) return;
  if (!windows.length) {
    container.innerHTML = `<p class="muted">Không có dữ liệu monitoring 6.000 request.</p>`;
    return;
  }

  const width = 760;
  const height = 284;
  const padL = 48;
  const padR = 20;
  const padT = 34;
  const padB = 46;
  const chartW = width - padL - padR;
  const chartH = height - padT - padB;
  const maxReq = 6000;
  const maxY = 0.34;

  // Unified X-coordinate mapping by cumulative request count (0..6000) so window dots and cycles align 1:1.
  const xForReq = (req) => padL + (Math.min(maxReq, Math.max(0, Number(req))) / maxReq) * chartW;
  const yAt = (val) => padT + chartH - (Math.min(maxY, Number(val)) / maxY) * chartH;

  const stageW = chartW / 3;
  const stageBands = `
    <rect x="${padL}" y="${padT}" width="${stageW.toFixed(1)}" height="${chartH}" fill="#f8fafc" />
    <rect x="${(padL + stageW).toFixed(1)}" y="${padT}" width="${stageW.toFixed(1)}" height="${chartH}" fill="#f1f5f9" opacity="0.72" />
    <rect x="${(padL + stageW * 2).toFixed(1)}" y="${padT}" width="${stageW.toFixed(1)}" height="${chartH}" fill="#f8fafc" />
    <text x="${(padL + stageW * 0.5).toFixed(1)}" y="${padT - 12}" text-anchor="middle" font-size="10.5" fill="#64748b" font-weight="700">STAGE 1 (0–2.000)</text>
    <text x="${(padL + stageW * 1.5).toFixed(1)}" y="${padT - 12}" text-anchor="middle" font-size="10.5" fill="#64748b" font-weight="700">STAGE 2 (2.000–4.000)</text>
    <text x="${(padL + stageW * 2.5).toFixed(1)}" y="${padT - 12}" text-anchor="middle" font-size="10.5" fill="#64748b" font-weight="700">STAGE 3 (4.000–6.000)</text>
  `;

  const gridLines = [0.1, 0.2, 0.3]
    .map((tick) => {
      const y = yAt(tick).toFixed(1);
      return `
        <line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="#cbd5e1" stroke-dasharray="3 4" opacity="0.7" />
        <text x="8" y="${Number(y) + 4}" font-size="10.5" fill="#64748b" font-weight="600">${Math.round(tick * 100)}%</text>`;
    })
    .join("");

  const threshY = yAt(0.08).toFixed(1);
  const thresholdLine = `
    <line x1="${padL}" y1="${threshY}" x2="${width - padR}" y2="${threshY}" stroke="#d97706" stroke-dasharray="5 4" stroke-width="1.3" opacity="0.9" />
    <text x="8" y="${Number(threshY) + 4}" font-size="10.5" fill="#b45309" font-weight="700">8%</text>
  `;

  const pts = windows.map((w) => `${xForReq(w.cumulative_requests).toFixed(1)},${yAt(w.oos_rate).toFixed(1)}`);
  const firstX = xForReq(windows[0].cumulative_requests).toFixed(1);
  const lastX = xForReq(windows[windows.length - 1].cumulative_requests).toFixed(1);
  const areaPts = `${firstX},${padT + chartH} ${pts.join(" ")} ${lastX},${padT + chartH}`;

  const dots = windows
    .map((w) => {
      const cx = xForReq(w.cumulative_requests).toFixed(1);
      const cy = yAt(w.oos_rate).toFixed(1);
      return `
        <g class="chart-point-hit" tabindex="0"
           data-tip-title="${escapeHtml(w.window_id)} · Mốc ${Number(w.cumulative_requests).toLocaleString("vi-VN")} req"
           data-tip-sub="OOS/OOD: ${formatPct(w.oos_rate)} · Known Intents: ${w.cumulative_known_intents}">
          <circle cx="${cx}" cy="${cy}" r="9" fill="transparent" />
          <circle cx="${cx}" cy="${cy}" r="3.6" fill="#fff" stroke="var(--chart-line)" stroke-width="2" />
        </g>`;
    })
    .join("");

  const markers = cycles
    .map((c) => {
      const x = xForReq(c.sequence).toFixed(1);
      const color = c.accepted ? "#059669" : "#dc2626";
      const label = c.accepted ? `PROMOTE · Mốc ${c.sequence}` : `REJECT G4 · Mốc ${c.sequence}`;
      const detail = `${c.candidate_version} (${c.old_intents}+${c.new_intents} intents) — Nhấp xem 5 cổng`;
      return `
        <g class="chart-point-hit" tabindex="0" data-chart-cycle-seq="${c.sequence}"
           data-tip-title="${escapeHtml(label)}"
           data-tip-sub="${escapeHtml(detail)}">
          <line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + chartH}" stroke="${color}" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.85" />
          <circle cx="${x}" cy="${padT + 12}" r="11" fill="transparent" />
          <circle cx="${x}" cy="${padT + 12}" r="6.2" fill="${color}" stroke="#fff" stroke-width="1.8" />
          <text x="${x}" y="${padT + chartH + 16}" text-anchor="middle" font-size="10" fill="${color}" font-weight="700">${c.sequence}</text>
        </g>`;
    })
    .join("");

  container.innerHTML = `
    <div class="chart-wrap">
      <div class="chart-tooltip hidden" role="tooltip"></div>
      <svg viewBox="0 0 ${width} ${height}" width="100%" role="img" aria-label="Biểu đồ 24 cửa sổ 6000 request">
        <defs>
          <linearGradient id="histAreaGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stop-color="var(--chart-line)" stop-opacity="0.22" />
            <stop offset="100%" stop-color="var(--chart-line)" stop-opacity="0.01" />
          </linearGradient>
        </defs>
        ${stageBands}
        ${gridLines}
        ${thresholdLine}
        <line x1="${padL}" y1="${padT + chartH}" x2="${width - padR}" y2="${padT + chartH}" stroke="#cbd5e1" stroke-width="1" />
        <polygon points="${areaPts}" fill="url(#histAreaGrad)" />
        ${markers}
        <polyline fill="none" stroke="var(--chart-line)" stroke-width="2.5" stroke-linejoin="round" points="${pts.join(" ")}" />
        ${dots}
        <text x="${padL}" y="${height - 8}" font-size="10.5" fill="#475569" font-weight="600">● Xanh lá: Promote (V5, V6)   ● Đỏ: Cổng G4 Auto-Reject   --- Cam: Ngưỡng kích hoạt 8% (nhấp chấm tròn mở G1–G5)</text>
      </svg>
    </div>`;

  bindSvgTooltips(container);

  container.querySelectorAll("[data-chart-cycle-seq]").forEach((el) => {
    const activate = () => {
      const seq = Number(el.dataset.chartCycleSeq);
      if (typeof onSelectCycle === "function") onSelectCycle(seq);
    };
    el.addEventListener("click", activate);
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        activate();
      }
    });
  });
}
