# Luma → Modal champion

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
