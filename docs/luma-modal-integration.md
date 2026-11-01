# Luma → Modal champion

Current status: [November 1 handover](luma-status.md). M3/M6 were accepted on
October 30; [M7 closed as no-go on October 31](luma-m7.md#final-repair-result-and-shutdown--october-31).
The [October 29 baseline](#baseline-and-restart-acceptance--2026-10-29) remains
historical evidence. Earlier dated sections retain the status known at that time;
“remaining” or “unopened” below is not the current milestone status.

The website uses the existing private Modal method `V0Classifier.predict` in
`intent-auto-66e5db1930067cbe`, environment `main`. Only the request text is sent;
Google identity, cookies, customer IDs and the website database stay on the VM.
It does not call the older MLOps demo's `/predict` endpoint or write its database.

The frozen contract is `configs/assistant_modal_manifest.json`, copied byte for
byte from the accepted full-stream champion manifest. Model:
`candidate-auto-807e6fe469bb45b3`; schema: `schema-auto-807e6fe469bb45b3`; 117 labels;
prototype threshold: `0.12085819244384767`. SHA-256:
`7a979b7af412c5145d82a3605571b576a9a89554495815872da9b290bba5f775`.
Do not use candidate 5 (107 labels) with the current assistant catalog.

## Runtime behavior

- Authenticated Modal SDK calls are private; no GPU endpoint or credential is
  exposed in the browser. This uses Modal's
  [deployed class lookup](https://modal.com/docs/guide/trigger-deployed-functions).
- Every response must match the frozen manifest hash, model, schema, threshold,
  known labels and live GPU source. Canonical website domains come from the
  assistant catalog; original model domains such as `discovered` remain in evidence.
- The 300-second client deadline includes queueing and cold start. Intake leases
  last 360 seconds. A timeout stops the local wait; remote pure inference may still
  finish. The application does not retry automatically or persist a late result.
- Timeouts, outages and incompatible responses produce manual intake with no
  fabricated prediction. The UI keeps the submitted request. Reusing its key
  returns the same receipt, including after restart.
- Readiness probes check local compatibility and storage; they never wake the GPU
  and do not prove remote reachability. A live check is required before cutover.
- GPU allocation remains on demand in the existing deployment. No model promotion,
  training, scheduler, prewarming or continuous deployment is enabled by this change.
- The model was evaluated on English CLINC utterances. Vietnamese interface text
  does not imply validated Vietnamese intent accuracy; the user can select a
  function manually. Business operations continue to use demo data.

## Apply to the existing VM

Keep the existing authentication settings, database mount, certificate state,
network boundaries and VM stop deadline. Use an application image from passing
CPU/Docker CI with the existing HIGH/CRITICAL scan gate. Do not rebuild on the VM.

1. Back up the current Compose/application configuration and SQLite database using
   SQLite backup (including WAL). Keep these files private on the data disk.
2. Copy `configs/assistant_modal.yaml` to `/srv/luma/config/application.yaml` and
   `configs/assistant_modal_manifest.json` to the same configuration directory.
   The database path remains `/app/runtime/deployed/app.db`.
3. Provision Modal credentials at `/srv/luma/secrets/modal-config`, mode 0600,
   owned by the assistant UID. Prefer a credential scoped to the intended Modal
   workspace/environment. Do not embed it in an image, Git, command arguments,
   Compose environment values, staff containers or shared reports.
4. For YAML deployments, append `compose.vm-modal.yaml` **after**
   `compose.vm-https.yaml`. This adds the read-only manifest mount, Modal secret,
   expected checksum and concurrency limit of one; it preserves the OIDC secret.
   For this pilot's rendered `/srv/luma/compose.json`, apply the equivalent additions
   only to `assistant`, preserving existing services and authenticated settings.
5. Validate Compose and recreate the assistant from the verified image. Check both
   storage readiness and inference readiness, authentication, and a live request.
   A generic HTTP 200 from `/ready` also permits manual-only operation, so inspect
   its `inference.status` field.

Rollback restores the prior configuration and image, then recreates the service.
Do not restore an old database over newly accepted requests. Keep Google sessions
and the data disk intact. Never enable public demo login as a rollback.

## Verification

Offline regression checks cover routing, the exact manifest/catalog contract,
timeouts, remote failures, wrong checksums, no fake predictions, and receipt replay
after restart:

```bash
.venv/bin/pytest -q tests/test_assistant_modal.py tests/test_modal_inference.py tests/test_luma_acceptance.py
```

An explicit live check makes three synthetic GPU requests through the real Luma
HTTP handlers in an isolated temporary database; it never seeds the cloud database:

```bash
.venv/bin/python -m pipelines.check_assistant_modal --live \
  --output outputs/modal-integration-20261028/live-smoke.json
```

The 2026-10-28 check passed: balance → `balance`, lost card → `lost_card`, quantum
entanglement → rejected/manual. Exactly three predictions persisted despite
immediate retries and restart. Round-trip times were 38.98 s (cold), 1.38 s and
1.08 s (warm). This is an integration smoke test, not a quality or load benchmark.

## VM cutover — 2026-10-28

Completed at 13:46 Vietnam time on `assistant-hub-pilot`, using commit
`6e9ae1ddfa94cb4abceba700c6f54f5552640e61` from passing
[CI run 40637173920](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40637173920).
The deployed image passed the unchanged HIGH/CRITICAL gate with zero findings.
No image was rebuilt on the VM.

- CI image config: `sha256:863dcbc601477c3d48dcd036f10861eede4d5187e5deecd6d0a7ee0d315d2aec`.
- Archive checksum: `49253c0b2551c75657a06e6017f97daea71fcbc94012d5a878d4a368c49b7682`.
- Imported VM image: `sha256:713285e765f82f516d853ded131e613d137bf1164fe71b073d51ff0ae283d485`.

Docker normalized metadata during import; root filesystem layers, runtime config,
architecture and OS were verified against the CI artifact before use. The HTTPS
proxy image, Google authentication, database mount and VM stop policy were retained.
The rollback backup is `/srv/luma/backups/modal-cutover-20261028T064529Z`.

The live smoke ran inside the deployed image with its mounted Modal credentials,
through Luma HTTP handlers and a temporary isolated database. Balance and lost-card
requests routed correctly; an unrelated question was rejected to manual intake.
Exactly three predictions persisted despite receipt retries and application restart.
Latency was 28.74 s cold, then 0.85 s and 0.70 s warm. These synthetic checks did not
create customer requests in the production database.

Twelve external checks passed using normal DNS and verified TLS, including
`/ready` with `inference.status=ready`, metadata reporting `real`/`oidc`, protected
customer/staff routes, blocked demo login and Google callback/PKCE/secure cookies.
A separate restart of the actual assistant container retained the existing Google
session and user records, and all three containers became healthy. A new complete
Google browser login and production customer intake were not repeated during this
cutover; record persistence does not establish that an old session is unexpired.

The first cutover attempt safely rolled back after the isolated smoke inherited
production authentication at module import. The smoke runner was corrected to
bootstrap a temporary test configuration before importing the application, then
the same verified image was deployed successfully. Production authentication was
never disabled. When running this smoke inside a production container, isolate
the child process configuration before import; do not change the service environment.

Sanitized deployment evidence is stored at `/srv/luma/modal-release-evidence.json`;
local checks are under the ignored `outputs/modal-integration-20261028/` directory.
The current VM IP is `34.46.198.129`; DuckDNS was updated by the owner. This session
automatically stops at approximately **14:24:58 Vietnam time on 2026-10-28**.
The retained disks remain billable after shutdown. CD remains unconfigured.

## Follow-up acceptance — 2026-10-28, 17:19 Vietnam time

The Modal integration does **not** complete M7. Per the
[roadmap](../spec/06-acceptance-roadmap.md#2-thứ-tự-thực-hiện), M7 is an optional
vLLM parity and performance experiment that depends on M3. The execution order is
current-release acceptance → isolated recovery → current-runtime baseline → M7
preflight. Keep the current champion throughout these steps.

### Verified status

- [PR #2](https://github.com/lochoangtran-510/classify-user-intent/pull/2) remains
  open at `181a4045a9cf7d5d6ff9c4f93ec76ea2b6acf4cb`. CPU tests, secret scan and
  Docker smoke all succeeded, including the latest
  [CI run 40670346450](https://github.com/lochoangtran-510/classify-user-intent/actions/runs/40670346450),
  completed at 17:17:33 Vietnam time. This is CI evidence; it does not establish
  a new deployment or browser acceptance. The deployed application commit is
  still the separately recorded `6e9ae1d` above.
- A fresh Compute Engine read returned `TERMINATED`, with last stop at
  **14:25:39 Vietnam time** (`2026-10-28T07:25:39.674Z`). The 7,200-second stop
  limit and disabled automatic restart remain configured. The IP above is the
  last observed address, not a current reachable endpoint.
- The complete cloud browser journey, fresh cloud backup/restore and expanded
  inference baseline are **pending**. This follow-up did not start the VM or
  invoke the GPU. A new paid session needs its spending window confirmed under
  the [pilot procedure](luma-gcp-pilot.md#resources-and-lifetime).
- M3 is not fully accepted: automatic CD remains **unconfigured**, and the cloud
  restore evidence and current-runtime baseline are outstanding.
- M6 remains incomplete: Airflow on the VM, Cloud Storage backup/restore, and
  whole-system stop/start acceptance remain outstanding. These are M6 handoff
  requirements; they are not all direct dependencies of M7.

### Next-session checks, in order

1. Confirm current GCP spending/credit and the permitted session limit before
   starting the existing VM. Check the new IP, DNS, TLS and stop deadline. Do not
   infer a new session authorization from the old two-hour window.
2. Complete a fresh Google browser login on the production website, submit a
   synthetic English request, observe the result, then reload and find it in
   history. Record release/model identity and redacted evidence. If the request
   only creates an intake record, also complete one harmless demo activity so
   that the recovery check has a nonempty activity receipt to verify.
3. Take a fresh SQLite backup of `/srv/luma/app/app.db` through the existing
   `pipelines.luma_ops backup` command using SQLite's backup API, including WAL.
   Use a new private directory on the data disk and the actual release metadata.
   Run `pipelines.luma_ops restore` into a **different, nonexistent database** in
   an isolated recovery directory. Keep the source mount read-only in the recovery
   process; do not attach the restored database to the public services.
4. Verify backup checksum, integrity, foreign keys and all table content/counts
   against the backup manifest. Explicitly include users, `support_requests`,
   `luma_oidc_sessions`, `assistant_activities`, `assistant_activity_receipts`,
   `support_ticket_receipts` and `assistant_operation_receipts`. Report empty
   tables as unexercised rather than a successful receipt replay. Check expiry
   semantics separately: preserved session rows do not prove a session is still
   valid. Replay the saved request/activity on the isolated copy with inference
   disabled, checking stable receipts and no duplicate side effect.
5. Record backup start/end, recovery duration, snapshot age and the latest
   included committed activity. Snapshot age alone is not a measured RPO; a
   database-copy duration alone is not full service RTO. Keep private databases,
   cookie material and raw rows out of committed evidence. Source traffic may
   legitimately change source counts after backup, so compare the restored copy
   to the captured snapshot rather than treating every later write as corruption.
6. After recovery passes, run the bounded baseline in a disposable database with
   a frozen synthetic workload. Do not load-test the production database.

### Baseline and M7 preflight gates

Before any paid measurement, record the actual remaining Modal credit, billing
period, workspace-wide usage, reserve, numeric spend ceiling, total duration,
request limit and stop policy. These values are not yet verified; the nominal
30-credit monthly allowance is not evidence of available credit.

Freeze sample IDs/text/checksum and execution order before collecting results.
Include known intents, OOD and previously observed near-threshold samples; mark
this as system parity data, not an independent quality evaluation. Retain raw
runtime outputs, model/adapter/tokenizer/prototype hashes, dtype/quantization,
prompt/decoding settings and the frozen threshold. Record the final sample count
and repetitions before dispatch; three smoke requests are insufficient for p95.

The current runtime already returns `model_load_ms`, `server_latency_ms` and
`cold_start`, but the website gateway discards `model_load_ms`. Collect the raw
response as well as client round-trip time. `model_load_ms` covers runtime
initialization, not all platform startup. `cold_start` marks the first request
on that runtime, not an independently measured queue delay. Queue time must come
from attributable platform timing or explicit instrumentation. Until available,
report it as **unmeasured**; round-trip minus server time includes transport,
lookup, startup and other overhead and must not be labelled pure queue time.
Keep cold and warm samples separate, state the quantile method/sample counts,
and retain failures/timeouts rather than dropping them from the report.

Before vLLM, lock the numeric score tolerance (the specification proposes
absolute `1e-4`; it is not yet an executed acceptance gate). Require unchanged
raw label, reject decision and final handler, and compare both explicit `oos`
probability and prototype cosine distance. Benchmark speed only after parity;
run baseline/candidate sequentially on one T4 and keep the existing champion.
Missing detector outputs or a failed parity gate ends the trial without changing
the threshold. Airflow/Cloud Storage work remains tracked under M6 separately.

## Authorized recovery session — 2026-10-28, 17:23–19:24 Vietnam time

The owner authorized another session of at most two hours within the existing
pilot budget. The existing VM started at `2026-10-28T10:23:54.475Z`, retained the
7,200-second platform stop limit, and received IP `34.67.250.83`. The owner
confirmed updating DuckDNS and signing into the website. Assistant and staff
reported healthy; HTTPS was running with the retained certificate. The assistant
still used image `sha256:713285e765f82f516d853ded131e613d137bf1164fe71b073d51ff0ae283d485`
and release `6e9ae1d`.

All [12 public HTTPS/authentication checks](evidence/luma-cloud-recovery-20261028/public-checks.json)
passed after the DNS change. They cover readiness with real inference configured,
protected APIs/staff, blocked demo login, and Google redirect/PKCE/cookie flags.
They do not exercise GPU inference or prove the complete customer browser journey.
The automated browser reached the Google account chooser but did not finish its
callback. Owner-confirmed login is recorded separately; request/result/history
acceptance remains pending until observed or explicitly confirmed.

The new [recovery collector](../pipelines/luma_restore_evidence.py) creates a fresh
SQLite backup and restores to a new private directory, verifies all table content
and relationships, counts active/expired session rows, and replays existing intake
and reconstructable activity receipts twice through application stores. It never
creates an inference gateway. The VM runner uses the deployed image with no
network, no credential mounts, a read-only source mount, and a separate writable
recovery directory. Local fixture verification passed
[2 tests](evidence/luma-cloud-recovery-20261028/collector-tests.xml), including
source preservation, receipt replay, private output permissions and overwrite
refusal; Ruff and diff whitespace checks also passed.

The collector and runner were transferred to the VM and execution was requested.
**No cloud recovery success is claimed:** the execution result was not collected
before the chat resumed after the VM shutdown, and the process handle was no
longer available. Compute Engine then confirmed `TERMINATED` with last stop at
`2026-10-28T12:24:34.248Z` (**19:24:34 Vietnam time**); IAP could no longer connect.
On the next authorized session, inspect `/srv/luma/recovery-evidence/` for an
existing report before deciding whether another run is needed. Retrieve only the
sanitized report; keep databases and session material private on the data disk.

The baseline and Modal credit verification remain pending. No new GPU benchmark,
vLLM trial, runtime promotion, automatic CD or M6 completion occurred in this
session. A successful VM restart with these three services does not establish
whole-system recovery with Airflow and Cloud Storage.

## Recovery report retrieved — 2026-10-28, 19:59 Vietnam time

The owner authorized reopening for at most 30 minutes. The VM limit was reduced
to 1,800 seconds before start; start was 19:56:19 and the expected stop is
20:26:19 Vietnam time. The owner confirmed DNS now points to `34.41.203.191`.
All [12 external checks passed again](evidence/luma-cloud-recovery-20261028/public-checks-1956.json).

The [cloud recovery report](evidence/luma-cloud-recovery-20261028/cloud-restore-report.json)
from 17:32:32 was successfully retrieved from the persistent data disk. The
collector checksum matches the local tested source. The isolated recovery used
the deployed application image, a read-only source mount, no network or credential
mounts, and a separate directory under `/srv/luma/recovery-evidence/`.

- All **36 tables** matched the captured backup inventory, including content
  hashes, integrity and foreign-key checks. Source content stayed unchanged
  during this check.
- **Two saved intake requests** replayed twice through the application store with
  identical results and no data changes or inference gateway.
- One Google session row was preserved, but it was already expired at check time;
  this does not establish valid authenticated access after recovery.
- There were **zero activity, ticket or operation receipts** in this snapshot.
  Their empty tables matched, but activity receipt replay remains **unexercised**.
- Backup/check phase: 0.101 seconds; database restore: 0.016 seconds. These tiny
  database measurements are neither a production baseline nor full-service RTO;
  the 0.024-second snapshot age is not measured RPO.

This closes the missing evidence of an actual isolated cloud database restore
for the captured data, but not the complete M3 recovery acceptance. A completed
website activity and its receipt still need to be included in a new backup and
replayed after recovery. The browser request/result/history journey, live-session
semantics, current-runtime baseline and automatic CD remain outstanding. No M7
trial is opened by this result.

## Activity receipt recovery verified — 2026-10-28, 20:04 Vietnam time

After the owner confirmed performing a calculator operation on the website, a
fresh backup and isolated restore completed at `2026-10-28T13:04:43.689524Z`.
The [new cloud report](evidence/luma-cloud-recovery-20261028/cloud-restore-with-activity.json)
supersedes the earlier empty-activity coverage limitation:

- All **36 tables** matched the snapshot; integrity and relationships passed.
- **Five intake requests and one activity receipt** replayed twice through the
  application stores with identical results. There were no unreconstructable
  activity payloads, new activities, changed data or inference calls.
- One Google session row was preserved and was **unexpired at the time of this
  check**. This is expiry/content verification, not a replay of browser credentials.
- The production source content remained unchanged during the recovery check.
- Backup/check phase took 0.029 seconds and database restore 0.017 seconds. These
  timings describe this small snapshot only; full-service RTO/RPO remain unmeasured.

Private backups and restored databases remain on the VM at
`/srv/luma/recovery-evidence/run-20261028T130442Z/`. Only sanitized reports were
retrieved. The deployed application, authentication configuration and champion
were unchanged. The owner confirmed the calculator execution; a complete automated
Google login/result/history browser test was not obtained because the embedded
browser stalled at the Google account chooser. Do not represent store-level
receipt replay as that browser test.

M3 now has real cloud evidence for database/session preservation and a nonempty
activity receipt replay. M3 as a whole remains incomplete: automatic CD is not
configured, the expanded model baseline is pending, and full service recovery
objectives have not been measured. M6 still lacks Airflow on the VM, Cloud Storage
backup recovery and whole-system stop/start acceptance. M7 remains unopened.

## Baseline and restart acceptance — 2026-10-29

The owner requested another VM start. The existing 1,800-second STOP limit and
disabled automatic restart were retained. Start: **08:25:06 Vietnam time**;
expected stop: **08:55:06**, 2026-10-29. Current-session IP: `136.64.129.117`;
the owner confirmed DuckDNS was updated. Assistant/staff were healthy, HTTPS
was running, and all [12 public checks](evidence/luma-modal-baseline-20261029/public-checks.json)
passed. No application or model deployment was changed.

The owner also explicitly confirmed that, after signing in and opening history,
last night's calculation was still present with the correct result. This closes
the requested **owner-verified calculator/history persistence check** across VM
stop/start. The [attestation and session record](evidence/luma-modal-baseline-20261029/session-and-owner-check.json)
is separate from automated checks. It does not establish an automated Google
browser journey, access to the isolated restored database, or full M6 recovery.
Together with the 20:04 cloud restore above, evidence now covers preserved data,
a session unexpired at restore-check time, and replay of a nonempty activity receipt.

### Current-runtime measurement

The baseline completed on the previous session at **20:19:32 Vietnam time on
2026-10-28**, and was retrieved from the persistent disk this morning. It was not
rerun. The [locked workload](evidence/luma-modal-baseline-20261029/workload.json)
contains 24 synthetic English sentences, repeated three times sequentially:
**72/72 requests succeeded**, in 109.05 seconds, on the existing T4 champion.
The client ran inside the pinned deployed application image with no production
DB mount. The [full sanitized report](evidence/luma-modal-baseline-20261029/runtime-baseline.json)
retains raw model outputs, timings, errors, contract identities and source hashes.
The [independent validation](evidence/luma-modal-baseline-20261029/validation.json)
checks hashes, exact request order, threshold decisions and every reported quantile.

| Measurement | Cold: one observation | Warm: 71 observations |
| --- | ---: | ---: |
| Client round trip | 55.576 s | p50 0.666 s / p95 1.078 s |
| Server inference | 0.860 s | p50 0.619 s / p95 1.035 s |
| Model initialization | 41.164 s | No per-request reload |
| Round trip minus server inference | 54.716 s | p50 0.044 s / p95 0.049 s |

Quantiles use nearest rank. A single cold observation cannot establish a cold
latency distribution. The cold residual **includes model initialization**; do
not add these two rows together. Queue time is **unmeasured**, and the residual
also includes transport and platform overhead. This client measurement excludes
the browser and website request-handling path. The [November 1 local browser
check](luma-status.md) adds four simultaneous user sessions with a synthetic
queue; it does not measure the real Modal queue or establish cloud capacity. Latency varies from earlier smoke
checks; neither 30 seconds nor 55.576 seconds is a guaranteed future cold start.
All 24 samples retained identical labels, detector scores, reject decisions and
routing across repetitions. This is repeat stability, not correctness evaluation
or vLLM parity. The workload still needs near-threshold coverage before M7.

The owner-provided billing screenshot for October 2026 displayed $29.78 remaining
of $30 and $0.22 credit used; a separate usage view displayed $0.25. These are
recorded as separate readings, not reconciled into an exact live balance. This
run's plan reserved $10, limited requests to 72 and total time to 600 seconds,
with a planned $0.25 ceiling and conservative pre-run estimate of $0.18. Client
limits and estimates are **not a provider billing cap**. Actual post-run billing
has not been verified; do not present $0.18 as the charge. At **08:36:23 Vietnam
time on October 29**, a [read-only Modal status check](evidence/luma-modal-baseline-20261029/idle-stats.json)
reported zero runners, active inputs and backlog. No inference was invoked by
that check. This confirms zero runners then, not the exact scale-down time after
last night's run.

### Remaining acceptance at October 29 (superseded by October 30–31 conclusions)

- M3 has actual isolated cloud restore, receipt replay, owner-confirmed website
  activity/history persistence and the expanded baseline. Automatic CD remains
  **unconfigured**; full-service recovery RTO/RPO remain unmeasured. Do not mark
  all of M3 accepted.
- M6 still needs Airflow on the VM, Cloud Storage backup/restore and a complete
  system stop/start drill. Recovery of assistant/staff/HTTPS covers only those
  three deployed services.
- M7 remains **unopened**. Before a paid vLLM trial, resolve the M3 dependency,
  refresh credit evidence, lock near-threshold parity samples and the detector
  tolerance, and preserve labels, both detector scores, reject decisions and
  routing before comparing performance. The proposed absolute tolerance is
  `1e-4`, not an already executed vLLM acceptance result.

vLLM dependencies should be installed while building the reusable Modal image;
weights should use persistent model storage. Dependency installation need not run
on each inference. A fresh container still initializes the engine and loads the
model, while warm requests reuse it. See Modal's official
[image guide](https://modal.com/docs/guide/images),
[model weights guide](https://modal.com/docs/guide/model-weights), and
[cold-start guide](https://modal.com/docs/guide/cold-start).


## M3/M6 cloud verification update — 2026-10-30

The earlier remaining-acceptance list is superseded for the three requested
cloud checks: CI deployment, Cloud Storage backup/restore and whole-system VM
stop/start all passed. See the
[cloud verification report](luma-gcp-pilot.md#m3m6-cloud-verification--2026-10-30)
and [sanitized evidence](evidence/luma-m3-m6-20261030/).

- GitHub Actions deployed a selected passing CI artifact to the real VM.
  Deployment is operator-dispatched; automatic deployment on every push is not
  configured. Final controller CI passed 379 tests with 24 documented skips.
- Private Airflow ran all three manual CPU/mock DAGs successfully. Cloud Storage
  recovery verified 36 application tables, 71 Postgres tables, 43 files and
  idempotent receipt replay against an isolated restored database.
- A full GCE stop/start recovered all seven services in 194.759 seconds with
  unchanged application data, DAG/task state, images and frozen configuration.
  Eleven public HTTPS checks passed after the DNS update. The owner's history
  confirmation repeats prior evidence and is not counted as a new restore test.
- The VM was stopped at 08:54:55 Vietnam time on October 30 to end compute usage;
  retained disks and private backups remain. No GPU trial was started.

This closes the three requested operational gaps, not every broader acceptance
criterion: abrupt power-loss RPO, complete reconstruction from backup on a new VM,
rollback after new production writes and physically powering off the developer's
computer were not demonstrated. M7 remains unopened.


## M3/M6 completion evidence — 2026-10-30

The [completion report](luma-gcp-pilot.md#completion-of-m3-and-m6-pilot-acceptance--2026-10-30)
now records the missing real two-image rollback with new writes preserved,
full seven-service recovery into empty databases in 78.385 seconds, explicit
owner confirmation of phone use while the developer computer was off, and
verified end-of-session checkpointing. New-container recovery satisfies OPS-002;
a second VM and abrupt power loss on the live database are not additional
mandatory gates. Operator-selected deployment satisfies DEL-003.

Final acceptance and shutdown state are stored in
[evidence/luma-m3-m6-completion-20261030](evidence/luma-m3-m6-completion-20261030/).
The latest full CI passed 384 tests with 24 documented optional-artifact skips.
The two-hour VM limit and existing 75,000 VND budget guard remain; session closure
starts a verified checkpoint five minutes before the platform limit. This work
has not started M7, changed the champion or run a vLLM benchmark.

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
