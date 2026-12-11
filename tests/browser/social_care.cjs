/* Playwright E2E test for the 3-portal Luma Social Care Demo (/, /staff, /mlops). */
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const { chromium } = require("playwright");

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const port = process.env.SOCIAL_CARE_BROWSER_PORT || "18768";
const base = `http://127.0.0.1:${port}`;

async function main() {
  const workspace = await fs.mkdtemp(path.join(os.tmpdir(), "luma-social-care-browser-"));
  const server = spawn(
    process.env.LUMA_TEST_PYTHON || ".venv/bin/python",
    ["-m", "tests.browser.social_care_server", workspace, port],
    { stdio: ["ignore", "ignore", "pipe"] }
  );
  let serverErrors = "";
  server.stderr.on("data", (chunk) => {
    serverErrors += chunk;
  });

  let browser;
  const pageErrors = [];
  try {
    let ready = false;
    for (let i = 0; i < 100; i += 1) {
      try {
        if ((await fetch(`${base}/api/health`)).ok) {
          ready = true;
          break;
        }
      } catch {}
      await delay(100);
    }
    assert.ok(ready, `social_care_server not ready: ${serverErrors}`);

    browser = await chromium.launch({
      headless: true,
      ...(process.env.LUMA_BROWSER_EXECUTABLE
        ? { executablePath: process.env.LUMA_BROWSER_EXECUTABLE }
        : {}),
    });

    // 1. Customer Portal (/): post public comment + OOD hotel comment without login
    const customerCtx = await browser.newContext();
    const customerPage = await customerCtx.newPage();
    customerPage.on("pageerror", (err) => pageErrors.push(`customer: ${err.message}`));
    await customerPage.goto(base);
    await customerPage.locator(".post-card").first().waitFor();

    await customerPage.locator("#public-text").fill("Tôi muốn đặt phòng khách sạn gần biển Đà Nẵng");
    await customerPage.locator("#btn-submit-public").click();
    await customerPage.locator(".reply-ood").first().waitFor();

    // 2. Staff Portal (/staff): RBAC modal appears -> login as staff -> reply manually + expand OOD cluster
    const staffCtx = await browser.newContext();
    const staffPage = await staffCtx.newPage();
    staffPage.on("pageerror", (err) => pageErrors.push(`staff: ${err.message}`));
    await staffPage.goto(`${base}/staff`);
    await staffPage.locator("#rbac-auth-modal:not(.hidden)").waitFor();
    await staffPage.locator('[data-quick-login="staff"]').click();
    await staffPage.locator("#staff-omnichannel-feed .comment-item").first().waitFor();

    await staffPage.locator("[data-toggle-staff-reply]").first().click();
    await staffPage.locator(".staff-reply-input").first().fill("Luma đã ghi nhận nhu cầu khách sạn của bạn!");
    await staffPage.locator("[data-send-staff-reply]").first().click();
    await staffPage.locator(".reply-staff-manual").first().waitFor();

    // Switch to expanded Data Review tab: KPIs hidden, NO bulk cluster confirm button, per-item confirm works
    await staffPage.locator('[data-staff-subview="review"]').click();
    await staffPage.locator("#staff-pane-review:not(.hidden)").waitFor();
    const hasFocusMode = await staffPage.evaluate(() => document.body.classList.contains("staff-review-focus-mode"));
    assert.equal(hasFocusMode, true, "Review tab should activate staff-review-focus-mode");
    const kpiDisplay = await staffPage.locator("#care-kpis").evaluate((el) => getComputedStyle(el).display);
    assert.equal(kpiDisplay, "none", "KPI cards must be hidden while reviewing data");
    assert.equal(await staffPage.locator("[data-confirm-cluster]").count(), 0, "Bulk cluster approve button must not exist");
    await staffPage.locator("[data-confirm-item]").first().click();
    await delay(300);
    // Verify reviewer identity & timestamp audit trail appears on confirmed item
    await staffPage.locator('[data-review-status-filter="CONFIRMED"]').click();
    await staffPage.locator('[data-reviewer-audit="1"]').first().waitFor();
    const auditText = await staffPage.locator('[data-reviewer-audit="1"]').first().textContent();
    assert.ok(auditText && auditText.includes("staff@luma.vn"), `Expected staff@luma.vn in audit trail, got: ${auditText}`);

    // 3. MLOps Portal (/mlops): RBAC modal -> login as mlops_admin -> compare V0 vs V6 + Live CT notifications + Version training data modal
    const mlopsCtx = await browser.newContext();
    const mlopsPage = await mlopsCtx.newPage();
    mlopsPage.on("pageerror", (err) => pageErrors.push(`mlops: ${err.message}`));
    await mlopsPage.goto(`${base}/mlops#live`);
    await mlopsPage.locator("#rbac-auth-modal:not(.hidden)").waitFor();
    await mlopsPage.locator('[data-quick-login="mlops_admin"]').click();
    await mlopsPage.locator("#mlops-observability-grid .obs-tile").first().waitFor();

    await mlopsPage.locator('[data-switch-runtime="local_fallback_only"]').click();
    await mlopsPage.locator("#btn-compare-v0-v6").click();
    await mlopsPage.locator("#live-feedback-box:not(.hidden)").waitFor();

    // Run G4 Reject -> verify Champion UNCHANGED banner, then Promote -> Champion CHANGED banner
    await mlopsPage.locator("#btn-ct-reject").click();
    await mlopsPage.locator("#champion-change-banner.champ-banner-unchanged").waitFor({ timeout: 15000 });
    await mlopsPage.locator("#btn-ct-promote").click();
    await mlopsPage.locator("#champion-change-banner.champ-banner-promoted").waitFor({ timeout: 15000 });

    // Open MLflow Versions & Added Training Data tab -> inspect training data modal (with reviewer audit)
    await mlopsPage.locator('[data-mlops-subview="versions"]').click();
    await mlopsPage.locator("#mlflow-versions-table-wrap [data-inspect-training-data]").first().click();
    await mlopsPage.locator("#training-data-modal:not(.hidden)").waitFor();
    await mlopsPage.locator("#training-data-modal-body table tbody tr").first().waitFor();
    await mlopsPage.locator('[data-td-reviewers-summary="1"]').waitFor();
    const tdAuditText = await mlopsPage.locator(".td-audit-cell").first().textContent();
    assert.ok(tdAuditText && tdAuditText.includes("staff@luma.vn"), `Expected staff@luma.vn in training data modal, got: ${tdAuditText}`);
    await mlopsPage.locator("#btn-close-td-modal").click();

    // Open Notifications Center modal
    await mlopsPage.locator("#btn-mlops-notifications").click();
    await mlopsPage.locator("#mlops-notifications-modal:not(.hidden)").waitFor();
    await mlopsPage.locator("#mlops-notifications-modal-body .notif-item").first().waitFor();
    await mlopsPage.locator("#btn-close-notif-modal").click();

    assert.equal(pageErrors.length, 0, `JS page errors: ${pageErrors.join("; ")}`);
    console.log(
      JSON.stringify(
        {
          status: "ok",
          portals_verified: ["/", "/staff", "/mlops"],
          rbac_verified: true,
          page_errors: pageErrors.length,
        },
        null,
        2
      )
    );
  } finally {
    if (browser) await browser.close();
    server.kill("SIGTERM");
    await fs.rm(workspace, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
