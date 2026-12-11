import { initCustomerPortal, refreshCustomerPortal } from "./js/portal-customer.js";
import { initMlopsPortal, refreshMlopsPortal } from "./js/portal-mlops.js";
import { initStaffPortal, refreshStaffPortal } from "./js/portal-staff.js";
import { ensurePortalAuth, showToast } from "./js/utils.js";

function detectPortal() {
  const path = window.location.pathname.replace(/\/+$/, "") || "/";
  if (path === "/staff") return "staff";
  if (path === "/mlops") return "mlops";
  return "customer";
}

function activatePortalShell(portal) {
  document.body.dataset.portal = portal;
  document.querySelectorAll(".portal-only").forEach((el) => {
    const show = el.classList.contains(`portal-${portal}`);
    el.classList.toggle("hidden", !show);
  });

  if (portal === "staff") {
    document.title = "Luma CSKH Omnichannel — Bàn Nhân viên CSKH";
  } else if (portal === "mlops") {
    document.title = "Luma MLOps Control Plane — Continual QLoRA & MLflow";
  } else {
    document.title = "Luma Travel & Dining — Vé máy bay, Ẩm thực & Ưu đãi Thẻ";
  }
}

document.addEventListener("DOMContentLoaded", async () => {
  const portal = detectPortal();
  activatePortalShell(portal);

  const refreshFn =
    portal === "staff"
      ? refreshStaffPortal
      : portal === "mlops"
        ? refreshMlopsPortal
        : refreshCustomerPortal;

  // Seamless cross-tab sync when switching between /, /staff, and /mlops browser tabs.
  let lastRefreshAt = Date.now();
  const syncOnReturn = () => {
    if (document.visibilityState !== "visible") return;
    if (Date.now() - lastRefreshAt < 1200) return;
    lastRefreshAt = Date.now();
    refreshFn().catch(() => {});
  };
  document.addEventListener("visibilitychange", syncOnReturn);

  try {
    if (portal === "customer") {
      await initCustomerPortal();
    } else if (portal === "staff") {
      const auth = await ensurePortalAuth(["staff", "mlops_admin"], "staff");
      await initStaffPortal(auth);
    } else {
      await ensurePortalAuth(["mlops_admin"], "mlops");
      await initMlopsPortal();
    }
  } catch (err) {
    showToast(`Lỗi tải dữ liệu khởi tạo: ${err.message}`, "error");
  }
});
