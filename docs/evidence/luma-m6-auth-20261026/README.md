# OIDC + HTTPS local evidence — 2026-10-26

- `pytest.xml`: **83 passed**, 0 failures/errors/skips, 15.486 seconds. Includes 13 OIDC tests plus assistant/support/staff and existing gateway/acceptance regressions. Run outside sandbox because the synchronous TestClient stalled inside the sandbox; the interrupted sandbox run is not counted as a pass.
- `https.json`: **9 checks passed** on the final immutable assistant image. Real Caddy TLS with explicit local CA verification, anonymous and customer staff denial, WebSocket proxy, Streamlit renders the signed-in fixture actor through the internal API, restart, CSRF/logout/copied-cookie rejection, and container cleanup.
- `manifest.json`: exact application image and source hashes; Ruff, JavaScript syntax, dependency consistency and diff whitespace checks passed.

The provider in pytest is synthetic, with RSA signatures and the real Authlib validation path. The Docker rehearsal seeds its own synthetic sessions to isolate the proxy boundary; it does not complete a real external provider login. The TLS certificate is from a local private CA, not a public CA. No trust-store installation, Modal inference call, GCP creation or public deployment occurred.

Final runtime retained at `runtime/m6-https-20261026-final` (gitignored). Its containers were removed; DB, local CA and private configuration remain local. No raw cookie, provider token, secret or private key is included here. Earlier rehearsal uncovered and fixed forwarding WebSocket upgrade headers to the HTTP auth check; only the final successful run is recorded here.

See [activation instructions and limitations](../../luma-m6-auth.md). M6 remains incomplete until real identity/hostname, GCP deployment, actual inference integration and operational acceptance are verified.
