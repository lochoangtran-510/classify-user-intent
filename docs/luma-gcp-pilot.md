# Luma GCP pilot — 2026-10-28

The web/API pilot is deployed at https://assistant-hub.duckdns.org. This is a
manual deployment of verified GitHub Actions artifacts; automatic continuous
deployment is not configured. The initial release used mock intent inference;
the [Modal cutover](luma-modal-integration.md#vm-cutover--2026-10-28) at 13:46 Vietnam
time now uses the existing 117-label Modal champion. Historical image identities
and checks below describe the initial web release unless stated otherwise.

## Resources and lifetime

- Project: `luma-512807`; VM: `assistant-hub-pilot`; zone: `us-central1-a`.
- Machine: `e2-standard-2` (2 vCPU, 8 GB), Ubuntu 24.04 image
  `ubuntu-2404-noble-amd64-v20261024` from `ubuntu-os-cloud`.
- Network: `luma-pilot`; subnet: `luma-pilot-us` (`10.80.0.0/24`).
- Public ingress: TCP 80/443 only. SSH is restricted to IAP's source range.
- No VM service account. Project-wide SSH keys are blocked.
- Current ephemeral public IPv4: `34.46.198.129` (DuckDNS updated by the owner).
  The initial session used `34.41.0.236`.
- Boot disk: 20 GB standard persistent disk. Separate 10 GB data disk:
  `luma-pilot-data`, device `luma-data`, mounted at `/srv/luma`, auto-delete off.
- Compute Engine enforces `maxRunDuration=7200s`, termination action `STOP`,
  automatic restart disabled. The current authorized session started at 12:24:58
  Vietnam time on 2026-10-28 and stops at approximately **14:24:58**. The initial
  session started at 07:09:32 and has already stopped.
- A new VM start begins another two-hour period and requires a newly authorized
  pilot session. Its ephemeral IP may change; update DuckDNS before testing.
- The project budget is 75,000 VND, with alerts at 25,000/50,000/75,000 VND,
  excluding credits. Budget alerts are not a spending cap. Retained disks
  continue to incur storage charges after the VM stops. Do not assume credits.

## Release identity

| Component | Commit | Successful CI run | CI image config SHA-256 |
| --- | --- | --- | --- |
| Web/API and staff | `e9588a39b2f9bfea6476265a3546317980ef374f` | [40480628171](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40480628171) | `c2a83c58477d773a7a147b79c4b6f4f69fd254f10b837a061bf15c95d84b6d08` |
| HTTPS proxy | `83def40c87865c8c100314ad789a0ab017514f39` | [40606100443](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40606100443) | `56e8bb3f86ca6c8dfe6bc525f591044e90f5ccaec7e6874104502e0effc08926` |

The full CPU CI for commit `83def40` also passed in
[40606100410](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40606100410).
Both deployed images passed the unchanged HIGH/CRITICAL security gate, including
unfixed vulnerabilities. Images were transferred through IAP; no rebuild occurred
on the VM.

Docker import normalizes image metadata on this host, changing config IDs. The
original archive config hashes were matched against CI and Trivy evidence before
import. Imported root filesystem layer hashes, runtime configuration,
architecture and operating system were then checked for exact equality.
The resulting VM image IDs are:

- App: `sha256:20a9d7fc0d2b8ddb5e7e7f5e5c0545401c69484752f29ea65ffbb3ad0dc88985`
- HTTPS: `sha256:23057ce27aae5209f07d5c3088d0666ac54fecd780ed7e33aa987358e76e9938`

Archive SHA-256 checksums:

- App: `3f5e4aa6cb59e6afee3a530263948b47152a5f942d105f85c026233b8ae303b0`
- HTTPS: `4c592594fd140a6c07942acef317593d9d7181f9e67c8a0f0ae6a5c5f62f58cc`

## Runtime and authentication

`/srv/luma/compose.json` runs only `assistant`, `staff`, and `https`, with immutable
local image IDs and pull disabled. Only the proxy publishes host ports. Config,
SQLite data, OAuth secret, and ACME certificate state reside on the data disk.
Container restart policy is `unless-stopped`; the Docker unit requires the data
mount. Host setup is in `deploy/gcp/startup.sh`.

Google's existing Luma web client retains its localhost callback and now accepts
`https://assistant-hub.duckdns.org/auth/callback`. Public origin and secure cookies
are configured accordingly. The existing verified customer identity is retained;
self-registration, access requests, and demo login are disabled. No staff/admin
role was granted. The cloud database was created fresh, without copying local
fixture sessions or data. OAuth credentials and identity mappings are private
runtime files and are never committed.

## Verification

- Public DNS resolvers return the VM IP. Ordinary DNS-based HTTPS requests return
  HTTP 200 with successful certificate validation; Let's Encrypt issued the cert.
- Eleven external checks passed: root, health, readiness, three protected API
  routes, blocked Airflow/dashboard, disabled demo login, Google redirect with
  correct callback/PKCE/secure cookie, and anonymous staff protection.
- The owner confirmed a successful Google login into Luma on the cloud domain.
  The VM contains one completed Google session and one user; the persisted
  session records were unchanged after restarting the API.
- The assistant and staff containers are healthy. HTTPS and API recovered after
  a controlled service restart, using the retained data and certificate mounts.
- Full multi-role testing on the cloud was not performed; only the existing
  customer account was available. Local HTTPS rehearsal separately passed nine
  checks, including staff authorization, CSRF/logout and persistence.

Sanitized release identity is also stored on the VM at
`/srv/luma/release-evidence.json`. Local raw deployment checks are in the ignored
`outputs/cloud-deploy-20261027/` directory. Do not publish private release bundles,
cloud CLI credentials, SSH keys, OAuth files, database files, or browser tokens.

## Operations

Use IAP with the authorized project account for administration. Inspect services
with `sudo docker compose -f /srv/luma/compose.json ps`. To stop charges for compute
early, stop the VM; the two-hour platform limit remains the fallback. Preserve
`luma-pilot-data` unless its deletion is explicitly requested.

Before a future start, confirm the spending window. After starting, inspect the
new IP and stop deadline, update DuckDNS if needed, then verify HTTPS, readiness,
and Google login. Do not change the security gate or rebuild an image in place
without a new passing CI result. Stopping this pilot makes the public site
unavailable until another authorized session starts.
