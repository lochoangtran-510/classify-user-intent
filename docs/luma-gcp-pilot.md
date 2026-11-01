# Luma GCP pilot — historical evidence through 2026-10-31

Current handover status: [Luma status](luma-status.md). **M3/M6 were accepted on
October 30** for the session-based pilot, including operator-selected CD, Airflow,
cloud restore and stop/start. **M7 closed as no-go on October 31** for the tested
vLLM configuration. See the final dated sections below for those conclusions.

The initial release and resource inventory below are historical records, not a
live availability or IP-address check. The pilot hostname is
`assistant-hub.duckdns.org`; the initial mock runtime was replaced by the
[117-label Modal champion](luma-modal-integration.md#vm-cutover--2026-10-28).
The November 1 handover fixes have only been tested locally, not deployed.

## Resources and lifetime

- Project: `luma-512807`; VM: `assistant-hub-pilot`; zone: `us-central1-a`.
- Machine: `e2-standard-2` (2 vCPU, 8 GB), Ubuntu 24.04 image
  `ubuntu-2404-noble-amd64-v20261024` from `ubuntu-os-cloud`.
- Network: `luma-pilot`; subnet: `luma-pilot-us` (`10.80.0.0/24`).
- Public ingress: TCP 80/443 only. SSH is restricted to IAP's source range.
- No VM service account. Project-wide SSH keys are blocked.
- Current-session ephemeral public IPv4: `136.64.129.117` (DuckDNS update confirmed
  by the owner for the 2026-10-29 08:25 session). Earlier sessions used
  `34.41.0.236`, `34.46.198.129`, `34.67.250.83` and `34.41.203.191`.
  Recheck the address before future starts.
- Boot disk: 20 GB standard persistent disk. Separate 10 GB data disk:
  `luma-pilot-data`, device `luma-data`, mounted at `/srv/luma`, auto-delete off.
- Compute Engine initially enforced `maxRunDuration=7200s`, termination action
  `STOP`, automatic restart disabled. The earlier authorized session started at 12:24:58
  Vietnam time on 2026-10-28 and stops at approximately **14:24:58**. The initial
  session started at 07:09:32 and has already stopped.
- Follow-up at 17:19 Vietnam time confirmed `TERMINATED`; Compute Engine reports
  the last stop at **14:25:39 Vietnam time on 2026-10-28**. The address above is
  historical while the VM is stopped. No new session was started by this check.
- The owner authorized a further session, started at **17:23:54 Vietnam time**.
  On resuming work at 19:52, Compute Engine confirmed it had stopped at
  **19:24:34** (`2026-10-28T12:24:34.248Z`). The limit remained 7,200 seconds,
  action `STOP`, automatic restart disabled.
- The owner then approved a **30-minute** recovery session. Before starting,
  `maxRunDuration` was reduced to **1800 seconds**, with `STOP` and automatic
  restart disabled. Start: **19:56:19 Vietnam time**; expected platform stop:
  **20:26:19**, 2026-10-28. These settings persist; do not assume future starts
  still get two hours. See the [session record](evidence/luma-cloud-recovery-20261028/session-1956.json).
- The October 28 session stopped at **20:26:59**. On October 29 the owner
  requested a new start; it began at **08:25:06 Vietnam time**, retaining the
  **1,800-second STOP** limit and disabled automatic restart. Expected stop:
  **08:55:06**, October 29. See the [session and owner confirmation](evidence/luma-modal-baseline-20261029/session-and-owner-check.json).
- A new VM start requires a newly authorized pilot session. Its ephemeral IP may
  change; update DuckDNS before testing and verify the configured duration.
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
early, stop the VM; the current two-hour platform limit remains the fallback. Preserve
`luma-pilot-data` unless its deletion is explicitly requested.

Before a future start, confirm the spending window. After starting, inspect the
new IP and stop deadline, update DuckDNS if needed, then verify HTTPS, readiness,
and Google login. Do not change the security gate or rebuild an image in place
without a new passing CI result. Stopping this pilot makes the public site
unavailable until another authorized session starts.

The ordered [Modal follow-up acceptance checklist](luma-modal-integration.md#follow-up-acceptance--2026-10-28-1719-vietnam-time)
records the historical checklist. The [latest acceptance](luma-modal-integration.md#baseline-and-restart-acceptance--2026-10-29)
now includes isolated cloud recovery of 36 tables with nonempty receipt replay,
a 72-request runtime baseline, 12 passing public checks after restart, and the
owner confirmation that the previous calculation remains in history with its
correct result. This browser step is owner attestation, not an automated test.
M6 still needs Airflow on the VM, Cloud Storage recovery and whole-system
stop/start acceptance; automatic CD remains unconfigured under M3. M7 is unopened.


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


## Completion of M3 and M6 pilot acceptance — 2026-10-30

The earlier list of outstanding checks was broader than the specification.
OPS-002 permits recovery on a new host **or new containers**; neither buying a
second VM nor abruptly cutting power to the live database is a mandatory gate.
DEL-003 explicitly allows operator-selected CD. Centralized tracing and a 24/7
SLA are not prerequisites for this session-based pilot. The tests below complete
the concrete rollback, recovery and independent-demo checks; final shutdown
state is recorded with the evidence.

| Acceptance | Result and evidence |
| --- | --- |
| M3 / AC-16, OPS-004 | Real container rollback between two distinct tested images, with a new HTTP activity committed after activation and before the injected failure. The entire database inventory survived rollback; both old and new requests/receipts replayed unchanged, and cross-user access remained denied. |
| M3 / AC-15, OPS-002/003 | Exact Cloud Storage generation restored into new containers and empty SQLite/Postgres stores. All seven services recovered in **78.385 seconds**, below the predeclared 1,800-second target, with 36 application tables, 71 Postgres tables and 43 files verified. Internal HTTPS certificate chain and hostname passed; DAG/task state did not change. |
| M3 / AC-17, DEL-001–004 | [CI 40991452848](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40991452848) passed all four applicable jobs: 384 tests passed, 24 optional research-artifact tests skipped, zero errors/failures. Earlier [selected-image CD 40987486612](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40987486612) activated the tested app image. Model identity stayed frozen. |
| M6 / AC-20 | Private GCS generation/checksum, isolated restore, retention/soft-delete controls and storage/budget bounds were verified. This completion reused the verified generation and did not upload another daily snapshot. Temporary service containers were removed after checks. |
| M6 / AC-22 | The owner confirmed phone login and a new calculation while the developer computer was fully powered off. This is explicit owner attestation; the exact shutdown interval and phone network type were not supplied. [GitHub-hosted availability check 40991452829](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40991452829) provides separate external observations. The earlier real VM stop/start preserved data and DAG state and recovered in 194.759 seconds. |

Sanitized reports are in
[evidence/luma-m3-m6-completion-20261030](evidence/luma-m3-m6-completion-20261030/).
The completion tools are committed at `f6207b31122dd2fd68ae3aa4f461c25f0085341c`.
The application image and production model were not replaced by the fault drill;
all injected failures and synthetic writes used separate containers and data.

### Closing and reopening a demo session

`luma-session-close.timer` starts checkpointing 115 minutes after boot, before
the independent GCE two-hour STOP limit. The closer stops incoming traffic,
checks that no DAG is active, takes a consistent private application/Airflow
snapshot, restores it into fresh databases to verify it, stops containers and
powers off. Failure is recorded as **unclean**, never successful; the platform
STOP limit remains the cost fallback. A successful isolated rehearsal lost zero
committed application rows. The final real-session report records the same checks
for the new activity entered during phone acceptance.

`luma-start.service` explicitly starts both Compose stacks after Docker and the
retained data disk are ready. This is needed because services gracefully stopped
at session end cannot rely on `unless-stopped` alone to resume on the next boot.
Normal starts still pass the budget guard and require an updated DNS record when
the ephemeral IP changes. No automatic VM start or unattended GPU job is enabled.

The selected daily GCS snapshot and final local checkpoint are distinct recovery
points. The new final checkpoint remains on the retained data disk; the one-cloud-
backup-per-rolling-day guard is unchanged. A clean close preserves committed data
in that final checkpoint. No blanket 24-hour RPO is claimed without a functioning
daily schedule, and the measured RTO uses cached tested images on the existing
VM. Public TLS/OAuth and real inference acceptance are supported by their separate
reports, not inferred from the isolated restore.

The gross-cost planning ledger reserves **58,416 VND**, including this entire
two-hour session, delayed-cost allowance and retained-resource allowance, against
the **75,000 VND** ceiling. This is a conservative reservation, not the final
provider bill. The account-credit screenshot is not treated as permission to
increase that ceiling. Disks and private backups remain billable while compute
is stopped. M7 remains unopened and is optional after these pilot checks.

Final status: **M3 and M6 accepted for the defined session-based demo pilot**.
The real session closed cleanly with its new application data included in a
verified checkpoint. Compute Engine confirmed `TERMINATED` at **09:43:19 Vietnam
time on October 30**. The two-hour maximum remains configured for future starts.


## M7 bounded probe — 2026-10-30

M7 has now been opened and its bounded capability probe concluded. The existing
runtime returned 48/48 locked inputs; the vLLM 0.32.0 / BitsAndBytes integration
failed while loading the hidden-state extraction helper, before any candidate
prediction. The decision is to keep the existing runtime for this tested
configuration. Numerical parity and speed improvement are not established;
no performance benchmark or runtime replacement was accepted. All experiment
apps stopped by 21:06:20 Vietnam time. Observed workspace metering increased
about $0.09 against the $1 planning ceiling; provider billing may lag.
See [the M7 report](luma-m7.md) and
[its evidence](evidence/luma-m7-20261030/conclusion.json). M3/M6 acceptance is unchanged.


## M7 repair conclusion — 2026-10-31

The targeted vLLM/BitsAndBytes extraction-loader repair worked, but the latest
probe produced 29/48 candidate responses before the owner agreed to stop. Of
those 29, 19 failed the fixed parity criteria and one near-threshold input
changed from accept to reject. Full parity was not completed; the observed
behavior change already blocks replacement. No performance benchmark was run.
Keep the existing runtime; M3/M6 acceptance remains unchanged.

The experiment app stopped at **16:16:07 Vietnam time**, and every listed Modal
app had zero tasks. Observed workspace metering increased about **$0.40045** from
the original M7 snapshot, below the total $1 planning ceiling; billing can lag.
No GCP VM was started and no production model, threshold or data changed.
See the [updated M7 report](luma-m7.md#final-repair-result-and-shutdown--october-31)
and [repair evidence](evidence/luma-m7-20261030/repair-conclusion.json).
