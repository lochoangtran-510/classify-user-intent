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
