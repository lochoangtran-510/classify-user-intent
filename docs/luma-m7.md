# M7 — vLLM parity experiment, October 30–31, 2026

Status: **vLLM work stopped by owner agreement — keep the current runtime**.
The targeted loading repair worked, but the latest candidate produced 29/48
responses before shutdown, with 19 observed parity failures and one changed
reject/routing decision. Full parity was not completed; the partial evidence
already blocks replacement. No performance benchmark or successful AC-21
acceptance is claimed. M3/M6 pilot acceptance remains unchanged.

## Scope and existing evidence

M7 asks whether a vLLM runtime can preserve the frozen champion's complete
detector contract, then improve serving performance on one Modal T4. A technical
no-go is an allowed outcome under PERF-002/003. A failed environment setup or a
missing output is not evidence of numerical parity failure.

The previous baseline remains valid: **72 successful requests = 24 synthetic
English sentences repeated three times**, with one cold observation and 71 warm
observations. Warm client p50/p95 were 665.585/1,077.754 ms; the single cold request
took 55,576.387 ms. Those observations measured the existing Transformers/PEFT
runtime. They did not compare vLLM or cover previously observed near-threshold
samples. Queue time was unmeasured. See
[the original baseline](luma-modal-integration.md#current-runtime-measurement).

## Locked comparison

The [plan](evidence/luma-m7-20261030/plan.json) fixes 48 inputs before any candidate
output: the 24 original sentences plus 12 cached champion samples below and 12
above the frozen threshold. The closest cached distances are approximately
`-0.00007939` and `+0.00008035` from the threshold. Selection uses the **champion**
score from the final paired development cache, joined by sample ID to the
versioned public CLINC test corpus. It does not use a candidate's score to choose
samples. Cache and corpus hashes are retained. This is system parity data,
not an independent model-quality evaluation; cached scores are selection evidence,
not substitutes for fresh runtime outputs.

- Champion: `candidate-auto-807e6fe469bb45b3`, 117 labels.
- Frozen manifest SHA-256:
  `7a979b7af412c5145d82a3605571b576a9a89554495815872da9b290bba5f775`.
- Threshold: `0.12085819244384767`, unchanged.
- Candidate: vLLM `0.32.0`, BitsAndBytes plugin `0.0.3`, BitsAndBytes `0.48.2`,
  PyTorch `2.13.0`, Transformers `5.19.0` (observed and then pinned).
- NF4, double quantization, float16, frozen base revision, adapter, tokenizer,
  prototype, prompt and token limits. The manifest pins all model bundle hashes.
- Absolute tolerance: `1e-4` independently for explicit `oos` probability and
  prototype cosine distance. Every raw label, reject decision and final routing
  must be identical, even when a decision flips within the numeric tolerance.
- Missing, failed, reordered, or partial samples cannot pass.

vLLM's standard label output is insufficient for this detector. The experimental
adapter uses a token trie for constrained greedy decoding and renormalizes raw
log-probabilities over the exact `oos` branches. Its hidden-state extraction
connector supplies prompt states before the final normalization; the probe
applies the frozen model's final RMSNorm and then the existing L2/cosine detector.
This implementation must itself be validated by the live parity test.

The review used pinned [vLLM source](https://github.com/vllm-project/vllm/tree/5df63a7203cdb9328d824a27b682e77c7b9928be),
including [hidden-state extraction](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/docs/features/speculative_decoding/extract_hidden_states.md),
and the [BitsAndBytes plugin](https://github.com/vllm-project/vllm-bnb-plugin/tree/d4914a9e3c5927b33b7ef941385a4fda2187e2b9).
Hashes and exact source URLs are in
[source-review.json](evidence/luma-m7-20261030/source-review.json).

## Resources and budget

The owner supplied a current October billing image showing **$29.69 remaining**,
**$0.31 used** for the workspace and **$0 payable after credits**. The separately
read API showed $0.76009244 metered, including $0.45008730 of storage offset by a
free-storage adjustment; these are distinct provider readings, not contradictory
charges. [Credit evidence](evidence/luma-m7-20261030/credit-evidence.json) records
the image checksum and the separate API amounts.

The run has a **$1 planning ceiling**, a **$10 minimum credit reserve**, and a
workspace stop threshold of $20. A conservative $0.0004/second allocation over
1,800 seconds plus $0.20 miscellaneous reserve totals **$0.92**. This is a planning
reservation, not a provider-enforced billing cap or an actual charge.

The client wall deadline is 1,080 seconds, including image construction. Another
720 seconds is reserved for a candidate call after client loss: startup is limited
to 120 seconds and the entire function, including model loading, to 600 seconds.
The candidate uses one T4, at most 2 CPU cores and 8 GiB RAM, zero warm/buffer
containers, one maximum container, no input retries, single-use containers and
a two-second scale-down window. One sample is limited to 32 internal token passes.
There are at most 96 logical predictions across both runtimes.

The controller checks other deployed apps are idle, runs the existing baseline,
waits for its runner/input/backlog counts to reach zero, checks apps again, then
dispatches the candidate. Model and cache volumes are mounted read-only. It does
not create a deployment, promote a model, start GCP, or access the website database.
The existing project does not have a cross-application distributed dispatch lock;
the experiment therefore requires an exclusive operator window, with app checks
as observations rather than a guarantee against another operator starting work.

If parity passes, a separately recorded performance phase must compare cold/warm
latency, throughput, VRAM, OOM/errors and concurrency 1/2/4. The predeclared target
is at least 20% lower warm p95, with at most 10% cold-start regression. No
performance benchmark is authorized by a partial parity result.

## Reproduction and validation

The operator must refresh stale credit evidence, review the current workspace
usage and idle state, and keep the same locked inputs/tolerance. Execute the
experiment from the repository root:

```bash
timeout --signal=TERM --kill-after=30 1080 .venv/bin/modal run \
  deploy/modal_m7.py \
  --plan docs/evidence/luma-m7-20261030/plan.json \
  --output outputs/m7-20261030/live-1
```

This is an archival reproduction command, not a recommendation to repeat the
unchanged failing configuration. A later probe needs an explicit candidate fix
and a fresh bounded plan. Output directories must be new; do not overwrite a previous attempt. Retain any
failure and account for its cost before considering another attempt. The
application is ephemeral; do not use `modal deploy` for this probe.

Offline validation: **35 tests passed** (12 M7 gates and 23 existing gateway/
assistant tests). The M7 gates exercise stale/insufficient credit, remote-tail
reservation, missing/reordered output, score/identity/label drift, and a reject
flip inside numeric tolerance. The integration tests initially stalled under
the filesystem/network sandbox; the same mock tests passed outside that sandbox
in 1.39 seconds without GPU calls. New files pass Ruff. Evidence:
[M7 tests](evidence/luma-m7-20261030/m7-offline-tests.xml),
[integration tests](evidence/luma-m7-20261030/regression-tests.xml).

Local tests are not a GitHub CI result. The following live evidence determines
the bounded experiment's conclusion.

## Initial observed result and decision — October 30

The baseline returned **48/48 valid responses**. All 24 near-threshold inputs
still split 12 accepted / 12 rejected; the closest fresh margin was
`0.0000681877`. The previous 72-request baseline remains valid and was not
replaced by this different workload.

| Observation | Result |
| --- | --- |
| Baseline single cold client call | 41,925.419 ms; model load 19,195.426 ms |
| Baseline 47 warm client calls, p50 / p95 | 1,421.085 / 1,775.946 ms |
| Baseline warm model execution, p50 / p95 | 771.474 / 1,241.011 ms |
| Candidate outputs | 0; engine initialization failed after target weight loading |
| Numerical parity | Not evaluated; a missing-output gate prevents replacement |
| Performance comparison | Not run; concurrency 1/2/4, throughput and queue comparison unavailable |
| Final resources | All experiment apps stopped, every listed app had zero tasks at the final check |

Percentiles use linear interpolation. This run used `spawn/get`; the old 72 calls
used a different client path, so their round-trip numbers are not a controlled
performance comparison. Queue/network, database, locking and checkpoint time
were not individually measured. No end-to-end application bottleneck claim is
made. The old candidate report's `peak_allocated_vram_bytes: 0` measures the parent
process only; GPU worker memory was **not measured**, not zero. The final source
renames that field to make its scope explicit.

Three sequential attempts are retained:

1. [Attempt 1](evidence/luma-m7-20261030/live-1-report.json) collected all baseline
   rows, then failed on a local-only catalog import in the remote container.
   The operator stopped that app and moved those imports into the local entrypoint.
   Modal retried startup despite `retries=0`; this setting disables input retries,
   not all platform startup attempts. This was a probe packaging error.
2. [Attempt 2](evidence/luma-m7-20261030/live-2-report.json) reused those same
   baseline outputs and reached a T4. Transformers 5.19 defaults chat-template
   output to a dictionary; the probe expected token lists. Explicit
   `return_dict=False` fixed that API mismatch. This also was a probe error,
   not proof of model incompatibility. See the
   [Transformers implementation](https://github.com/huggingface/transformers/blob/v5.19.0/src/transformers/tokenization_utils_base.py).
3. [Attempt 3](evidence/luma-m7-20261030/live-3-report.json) reused the baseline,
   loaded all three Qwen checkpoint shards, then failed while loading the
   hidden-state extraction helper. The root error was:
   `Model ExtractHiddenStatesModel does not support BitsAndBytes quantization yet.`
   The loader reported missing `packed_modules_mapping`. The
   [startup log](evidence/luma-m7-20261030/candidate-startup.log) preserves the
   worker error; the returned report contains the parent engine-startup error.

Source inspection explains this specific failure: the
[extraction helper](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/spec_decode/extract_hidden_states.py)
loads its helper model through `get_model` without a separate load configuration;
[that function](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/model_executor/model_loader/__init__.py)
falls back to the target's BitsAndBytes loader. The helper has no weights to
quantize and lacks the mapping expected by the plugin. This is evidence against
**this tested integration**, not all Qwen/vLLM combinations. At the end of this
initial October 30 probe, LoRA prediction, hidden-state correctness, numeric
parity and relative speed remained untested.
Trying a custom loader or an upstream fix would be a separate candidate requiring
another bounded capability/parity run; that initial experiment did not patch
third-party internals or relax detector requirements.

The capability stop follows PERF-002 step 1 and PERF-003: retain the proven
Transformers/PEFT runtime. The raw reports' historical `no_go_keep_current_runtime`
status also appears on attempt 2; it means replacement was blocked, not that the
API mismatch established a vLLM defect. Final controller code distinguishes an
incomplete candidate from a numerical parity failure. Post-run changes also pin
the observed dependencies, exclude only the current app ID from the idle check,
and clarify parent-process VRAM. Those edits passed offline checks but were not
followed by another GPU run.

The owner subsequently requested the repair recorded below; the later GPU
evidence supersedes this initial capability-only conclusion.

## Initial session close and cost — October 30

The first client log was created at **20:48:59 Vietnam time**. The final experiment
app stopped at **21:06:20**, a total span of **1,040.9 seconds**, inside the original
1,080-second client allowance. Later external limits were reduced to 270 and 160
seconds; neither restarted the session budget. The 48 baseline predictions were
executed only once. No candidate prediction completed. At most one GPU pool was
observed at a time; the existing production apps were idle between attempts.

The final [app inventory](evidence/luma-m7-20261030/apps-final.json) confirms all
three experiment apps stopped and all seven listed apps at zero tasks.
[Billing](evidence/luma-m7-20261030/billing-final.json) showed workspace gross
metering increase from `$0.76009244` to `$0.85040378`, about **$0.09031**, including
image building and other metered workspace components. Total October credit
adjustment was `$0.40`; payable after credits remained `$0`. This snapshot may
lag and is not a finalized per-experiment invoice. It is well below the $1
reservation; the snapshot implies about $29.60 of the nominal $30 grant remains.
No GCP VM was started, deployment changed, model promoted, threshold altered,
or production data written by this experiment.

The machine-readable [conclusion](evidence/luma-m7-20261030/conclusion.json)
records scope, limits, exact source hashes, measurements and remaining unknowns.

## Requested compatibility repair — October 30–31

The owner requested a targeted repair and authorized another bounded probe when
all other Modal tasks reached zero. The original capability failure is repairable:
the extraction helper has no parameters, but inherited the target model's BNB
weight loader. The experiment now gives only that verified helper a weightless
loader, retaining upstream initialization, buffers, device/dtype and post-load
processing. The actual Qwen model still uses BitsAndBytes and the frozen adapter.
The patch checks vLLM version 0.32.0 and hashes of the reviewed helper/loader AST;
it refuses an unreviewed version or a helper with any parameters. It is installed
only in the disposable experiment image.

This does not establish that all QLoRA models are incompatible with vLLM. QLoRA
training produces a LoRA adapter over a quantized base; this failure involved the
additional hidden-state helper needed by this detector. The successful engine
initialization in repair attempt 3 verifies the targeted loading repair.

Subsequent probe integration fixes use a named worker RPC to read the frozen
final RMSNorm, without enabling insecure callable serialization. vLLM's selected-
token logprob path then failed in its speculative rejection sampler: a vector of
91 selected logits was assigned to a full-vocabulary row of 151,936 elements.
The latest probe requests full raw logprobs only for score calculations, then
retains the exact trie branches locally. It preserves the probability formula;
the additional transport overhead is not a performance optimization. See the
[pinned rejection sampler](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/sample/rejection_sampler.py).

| Repair attempt | Observation |
| --- | --- |
| 1 | Baseline 48/48; stopped before candidate with `RuntimeError`. The report did not retain a message, so its exact cause is not established. |
| 2 | Fresh baseline 48/48; stopped because another Modal app had active tasks. The owner subsequently authorized waiting for zero tasks. |
| 3 | Extraction loader repair passed on T4; failed when a callable RPC was refused by the serialization policy. |
| 4 | Engine and named RPC passed; failed because the requested token logprobs were absent. |
| 5 | Selected-token logprobs exposed the rejection-sampler shape mismatch; no complete candidate prediction. |

Reports `fix-live-1-report.json` through `fix-live-5-report.json` and logs for
attempts 3–5 are retained in [the evidence directory](evidence/luma-m7-20261030/).
These are setup/capability failures, not numerical parity results. The controller
now waits for the baseline application's warm containers to disappear from the
app inventory, rather than relying only on zero active requests. It never stops
another application's tasks.

Offline regression validation after these repairs: **47 passed** (15 M7 gate
cases, 9 compatibility/transport cases and 23 existing gateway/assistant cases),
recorded in [fix-regression-tests.xml](evidence/luma-m7-20261030/fix-regression-tests.xml).
The gate cases include cumulative spending and invalid prior-spend evidence.
These are local tests, not a new GitHub CI run.

Repair attempt 6 uses a [fresh plan](evidence/luma-m7-20261030/fix-full-logprobs-plan.json)
and fresh 48-response baseline because the morning baseline expired. The 48 input
texts, identity, threshold and `1e-4` tolerance remain unchanged. Before dispatch,
workspace metering was `$1.02054104`, or `$0.26044860` above the original M7
snapshot. The remaining run reserves `$0.65`: 1,500 seconds at a conservative
`$0.0003/second`, plus `$0.20` miscellaneous allowance. The 1,500 seconds include
the 780-second client limit and 720-second remote tail. Prior observed spending
plus this reservation is `$0.91044860`, below the original **total $1 ceiling**;
each retry does not get a new $1 allowance. Billing can lag, so this is a bounded
planning calculation, not a provider-enforced cap.

The rate basis recorded in that plan is T4 `$0.59/hour`, two CPU cores at
`$0.0473/core-hour`, and 8 GiB at `$0.008/GiB-hour`, totaling `$0.7486/hour`.
The source hashes in the run report identify the executed implementation.
The cumulative-budget guard in `pipelines/luma_m7.py` was also added to reusable
plan validation after attempt 6 started; the equivalent cumulative calculation
had already been checked before dispatch. That subsequent guard change was
tested locally and does not change inference or the comparison results.

## Final repair result and shutdown — October 31

The owner said to stop vLLM if it was not satisfactory after numeric differences
were observed. The operator stopped only the experiment app, without another
retry or a performance phase. Modal confirmed it **stopped at 16:16:07 Vietnam
time** with **zero tasks**; all five listed apps had zero tasks.

The fresh baseline completed 48/48 responses. The candidate completed **29/48**
before termination: the original 24 sentences and the first five near-threshold
samples. These 29 responses were flushed as `M7_ROW` log records. The interrupted
controller report has `status: stopped`, `error_type: RemoteError`, and no returned
candidate report; this is the operator shutdown, not a newly diagnosed runtime
crash. The original report is preserved. Recovered rows and per-row diagnostics
are separately recorded in [fix-live-6-partial.json](evidence/luma-m7-20261030/fix-live-6-partial.json).
The full locked gate fails as `incomplete_or_reordered_samples`; diagnostics on
the observed prefix do not replace the 48-sample acceptance gate.

| Observed prefix diagnostic | Result |
| --- | --- |
| Complete candidate responses | 29 of 48 locked inputs |
| Known-label changes | 0 of 29 |
| Samples failing the locked score/decision criteria | 19 of 29 |
| Explicit `oos` score differences above `1e-4` | 8 of 29; maximum absolute difference 0.02864827945 |
| Prototype distance differences above `1e-4` | 18 of 29; maximum absolute difference 0.00107955933 |
| Reject and routing changes | 1 of 29, `clinc_test_02365` |

For `clinc_test_02365`, the baseline distance was `0.12078267335891724` and the
candidate distance was `0.12152671813964844`. Against the unchanged threshold
`0.12085819244384767`, the baseline accepts and the candidate rejects. This
concrete behavior change is sufficient to reject replacement, even without the
remaining 19 inputs. No tolerance or threshold was relaxed. The numerical
differences are observations; this run does not isolate their cause among
quantization, kernels and the experimental extraction implementation, nor prove
that every possible vLLM configuration would fail.

The final [billing snapshot](evidence/luma-m7-20261030/repair-billing-final.json)
shows `$1.16054117` gross workspace metering, an increase of **$0.40044873** from
the original M7 snapshot, below the total $1 planning ceiling. October credits
used are `$0.71`, with `$0` payable after adjustments; approximately `$29.29` of
the nominal grant remains. These workspace readings can lag and include other
workspace components; they are not a finalized per-experiment invoice.

The [final inventory](evidence/luma-m7-20261030/repair-apps-final.json) and
[repair conclusion](evidence/luma-m7-20261030/repair-conclusion.json) preserve the
shutdown, partial-result scope, budget and source hashes. Runtime, model,
threshold and production data remain unchanged. GCP was not started. M7 closes
as a **no-go for this tested vLLM configuration**, with no further vLLM work
scheduled and no successful performance acceptance claimed.
