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


## M3/M6 cloud verification — 2026-10-30

This update supersedes earlier pending items for CI deployment, Airflow on the
VM, Cloud Storage recovery and whole-system stop/start. The three requested
cloud checks passed. Evidence is in
[`docs/evidence/luma-m3-m6-20261030`](evidence/luma-m3-m6-20261030/).

| Check | Observed result |
| --- | --- |
| CI deployment | [Deployment run 40987486612](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40987486612) passed and activated the selected CI image on the VM. |
| Cloud Storage backup and restore | Downloaded the exact uploaded object generation, verified its SHA-256, restored 36 SQLite tables and 71 Postgres tables into an isolated destination, and verified 43 files. |
| Whole VM stop/start | GCE reached `TERMINATED`, restarted with a new boot ID, and recovered all seven services in 194.759 seconds. Application table inventories, DAG runs, task state, images and frozen configuration matched before/after. |

The deployment controller was commit
`cb439379c9deb09ffcdfab3ab04a5809442ebdd1`; its
[full CI run 40987183332](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40987183332)
passed CPU tests, container smoke/security checks, secret scanning and Airflow
checks. Tests: 379 passed, 24 skipped, zero failures or errors; skips concern
optional local research artifacts absent in a clean checkout. The deployed app
artifact was selected from passing CI run `40853904937`, source commit
`8104953c894ae1839d78db2b2f63c00593b15dac`. CD uses an operator-dispatched GitHub
Actions workflow with Workload Identity Federation and an explicitly selected
passing image; it does not deploy automatically on every push.

The cloud deployment fixes cover the immutable GitHub OIDC subject, equivalent
Docker root filesystem metadata, backup access under the database owner's UID,
verified artifact-cache reuse, and private manifest verification when public
readiness deliberately omits release details. The frozen manifest SHA-256 remains
`7a979b7af412c5145d82a3605571b576a9a89554495815872da9b290bba5f775`.

Airflow is private on the VM at `/srv/luma/background`, exposed only through
loopback port 8183. Its three manual CPU/mock DAGs (`review_backlog_audit`,
`mlops_lifecycle_mock`, `backup_restore_check`) succeeded; duplicate run requests
were rejected with 409 and anonymous API access with 401. No GPU inference was
invoked by these checks. After reboot, assistant, staff, Postgres, scheduler and
Airflow web reported healthy; HTTPS and the DAG processor were running and have
no configured container health check. Three DAG runs and task fingerprints were
unchanged; the restart produced no duplicate runs.

Cloud recovery used generation `1793324777097760` in the private bucket
`luma-512807-pilot-backups`, with bundle SHA-256
`8194aea8014b7bfe466559156feeec7b68015b3bf0988b1ca0eb67df34ec28ad`.
Five intake receipts and one activity receipt were each replayed twice against
the restored database with unchanged data and without creating an inference
gateway. The complete backup/upload/download/restore/replay cycle took 82.110
seconds, including 21.101 seconds for database restore. The live source database
was not overwritten. The bucket enforces uniform access and public access
prevention. Lifecycle deletion is seven days, with another seven days of soft
delete retention. The private backup includes runtime credentials; only sanitized
reports, never the bundle or credentials, are committed.

After the owner updated DuckDNS to `34.58.229.195`, all 11 public HTTPS checks
passed using ordinary DNS and certificate validation. The owner confirmed history
still existed and clarified that this had already been checked previously; this
is recorded as repeated owner attestation, not new restore evidence.

These results establish the three requested operational checks. They do not
establish an abrupt power-loss RPO, reconstruction of all services from backup
on a new VM, rollback after new production writes, or use with the developer's
computer physically powered off. The measured controlled restart is an observed
recovery time, not an RTO guarantee. Broader milestone acceptance remains subject
to those separate requirements; M7 remains unopened.

The final VM state was `TERMINATED` at **08:54:55 Vietnam time on October 30**,
confirmed by the Compute API and saved in `final-vm-state.json`. The public site
is unavailable while stopped. Retained disks and backup storage can still incur
charges. The 30-minute platform auto-stop was configured during this drill. Budget records use
conservative reservations against the 75,000 VND limit, not provider-confirmed
post-run charges; account credit was not used to enlarge that limit.

The two Python files in this evidence directory are archival copies of the
operator collectors used for this drill. Their original execution locations
were the ignored local output directory and the VM's operation-tools directory;
they require the private runtime setup and are not standalone replay commands.


## Two-hour sessions authorized — 2026-10-30

After completing the acceptance drill, the owner authorized a two-hour automatic
stop for future VM sessions. The live VM scheduling now uses 7,200 seconds with
`STOP` and automatic restart disabled; it remains `TERMINATED`. No new session
was started to make this change. The pilot configuration, default start duration
and CI session gate use the same authorized duration.

The 75,000 VND budget ceiling, fresh gross-cost evidence requirement and total VM
hour limit remain in effect. A two-hour start reserves its full planned cost and
is refused if the budget cannot cover it. Historical evidence above retains the
30-minute duration used during the completed drill. Current scheduling is saved
in [two-hour-vm-policy.json](evidence/luma-m3-m6-20261030/two-hour-vm-policy.json).
