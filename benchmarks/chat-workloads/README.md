# Varied chat workload comparison

This follows [rowwise CPU projection tuning](../rowwise-decode/README.md), which
was measured mainly with counting requests. This study tests eight distinct chat
inputs in four paired workload types. It changes measurement tooling and
documentation, not inference or defaults.

## Protocol and scope

The [protocol guide](../../CHAT_WORKLOADS.md) describes the exact method. The
[raw manifest](raw/manifest.json) contains the full messages, settings, source
hashes, versions, timestamps, and aggregated results. Each model reference file
contains token IDs, text, usage, and all checkpoint-file hashes.

- Apple M3, 16 GB RAM; CPU float32, two Torch threads, SDPA fixed for all modes.
- Existing HuggingFaceTB/SmolLM2-135M-Instruct, revision
  `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- Existing Qwen/Qwen2.5-0.5B-Instruct, revision
  `7ae557604adf67be50417f59c2c2f167def9a775`.
- Three variants: unbatched (`single`), ordinary tensor batching (`batch`), and
  tensor batching with rowwise projections (`rowwise`). This is not a comparison
  with the eager default or an external inference engine.
- Three repetitions, rotated mode positions, alternating workload order; fresh
  process per model/repetition/mode, **18 temporary servers**.
- Four timed pairs per server: brief factual/arithmetic, mixed coding/explanation,
  two longer scripted histories, and an observed content-gated late arrival.
  **72 timed pairs and 144 measured HTTP completions**.
- Two excluded single-request preflight/warmup completions per server. Direct
  reference generation, loading, cleanup, and RSS reads are outside pair timing.
  The separate real SmolLM2 smoke run is not included in the primary matrix.

Pair throughput uses **actual completed output tokens / pair elapsed seconds**.
Models can finish at EOS before the requested cap. Tokenization and generated
lengths differ between models, so cross-model throughput is not a quality ranking.
Comparisons within a model/workload use identical requests and caps. Outputs are
compared with a direct-model reference, and non-equivalent groups would be flagged,
not dropped. This small fixture set and three repetitions do not provide confidence
intervals, a production traffic distribution, or robust tail-latency estimates.
Host load and thermals are uncontrolled; load averages are recorded per run.

The 100ms health observer and SSE relay/parsing are included in timing and can
perturb small differences. Client first-content times start at each request's own
submission. The staggered pair includes the first-content gate and health roundtrip;
it is a consistent arrival policy, not an identical millisecond arrival offset
across variants. The late request must be submitted while the first is active.

## Throughput and elapsed time

Median output tokens/second over three repetitions (higher is better):

| Model | Workload | Unbatched | Ordinary batch | Rowwise batch | Rowwise vs unbatched |
| --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | brief | 51.77 | 46.58 | 68.24 | +31.8% |
| SmolLM2-135M | mixed | 73.05 | 36.23 | 72.95 | -0.1% |
| SmolLM2-135M | history | 24.46 | 14.33 | 17.22 | -29.6% |
| SmolLM2-135M | staggered | 71.01 | 52.42 | 68.89 | -3.0% |
| Qwen2.5-0.5B | brief | 10.40 | 11.56 | 13.52 | +30.0% |
| Qwen2.5-0.5B | mixed | 26.34 | 20.91 | 27.42 | +4.1% |
| Qwen2.5-0.5B | history | 6.49 | 5.77 | 6.09 | -6.3% |
| Qwen2.5-0.5B | staggered | 26.90 | 22.61 | 27.42 | +1.9% |

The mixed workload is approximately tied for SmolLM2 (-0.1% rowwise vs
unbatched) and modestly faster for Qwen (+4.1%). Staggered throughput differs
by -3.0% and +1.9% respectively. History-heavy pairs favor unbatched execution:
rowwise loses 29.6% for SmolLM2 and 6.3% for Qwen. Rowwise medians exceed ordinary
batching in all eight model/workload groups, but do not consistently beat unbatched.

Brief-pair medians show about 30–32% gains for the rowwise configuration over
unbatched; these short runs are particularly variable. One Qwen rowwise brief
repetition has **zero specialized Linear calls**, despite real batched forwards.
Very short answers can finish before both rows need a shared decode projection.
These gains cannot all be attributed to rowwise projection math. Real rowwise
calls occurred in 23/24 rowwise pairs; all 24 ordinary-batch and 24 rowwise pairs
used shared model forwards. Unbatched pairs used none.

Actual output tokens per pair are constant across modes/repetitions within each
model/workload, because every response matches its reference:

| Model | Brief | Mixed | History | Staggered |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 18 | 128 | 62 | 121 |
| Qwen2.5-0.5B | 5 | 128 | 34 | 128 |

The full matrix generated **5,616 output tokens**. Throughput includes
prefill and the arrival policy, not just steady decode. Pair elapsed times and
individual run ranges are retained in the raw summary/runs.

## Responsiveness and longer histories

The two history requests have **674/690 prompt tokens for SmolLM2** and
**665/665 for Qwen**, versus 40–57 for most short cases (exact per-case values
are in the reference files). Each history has 18 messages including system and
final-user messages.

Selected per-case client latency medians, milliseconds (lower is better):

| Model | Request / metric | Unbatched | Ordinary batch | Rowwise batch |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-135M | History A: first content | 1661 | 2059 | 1834 |
| SmolLM2-135M | History A: completion | 2532 | 4325 | 3600 |
| SmolLM2-135M | Late question: first content | 151 | 202 | 187 |
| SmolLM2-135M | Late question: completion | 758 | 1328 | 751 |
| Qwen2.5-0.5B | History A: first content | 4062 | 4132 | 4139 |
| Qwen2.5-0.5B | History A: completion | 5200 | 5853 | 5549 |
| Qwen2.5-0.5B | Late question: first content | 359 | 423 | 358 |
| Qwen2.5-0.5B | Late question: completion | 2464 | 3449 | 2398 |

All **18 staggered pairs** observed first content and exactly one active request
before the late submission, then sampled two active requests. Late-question
latencies are measured from that question’s own submission, not from the start
of the first question. This checks interleaving rather than a fixed arrival delay.

Long histories cost more before first content and continue to cost time after
it. For SmolLM2 History A, unbatched first content/completion is about 1.66/2.53 s,
versus 1.83/3.60 s rowwise. The regression is **not established to be only prefill**.
Cache packing/splitting, batched attention with growing contexts, prefill math,
and other execution overhead remain candidates requiring separate measurements.

## Sampled memory and cleanup

Median of each pair’s maximum **observed owned KV bytes**, MiB (not a physical peak):

| Model | Workload | Unbatched | Ordinary batch | Rowwise batch |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-135M | brief | 4.48 | 4.39 | 4.44 |
| SmolLM2-135M | mixed | 9.58 | 9.67 | 9.49 |
| SmolLM2-135M | history | 62.45 | 62.45 | 62.45 |
| SmolLM2-135M | staggered | 6.42 | 6.50 | 6.59 |
| Qwen2.5-0.5B | brief | 2.04 | 2.02 | 2.02 |
| Qwen2.5-0.5B | mixed | 5.13 | 5.11 | 5.11 |
| Qwen2.5-0.5B | history | 31.85 | 31.83 | 31.88 |
| Qwen2.5-0.5B | staggered | 3.77 | 3.77 | 3.77 |

Longer histories increase active KV storage, with similar owned sizes across
modes for the same model/workload. All 72 pairs end with zero active/queued
requests, logical reserved/used tokens, and owned KV bytes. Post-run process RSS
samples range **0.64–1.30 GiB** for SmolLM2 and **2.01–2.53 GiB** for Qwen.
Zero request-owned KV bytes does not require process RSS to return to its initial
value; this study does not diagnose allocator retention or process-memory leaks.

Owned KV bytes and logical token counts are observed health counters, not total
RAM or temporary-allocation peaks. The observer may miss short-lived maxima,
particularly for brief requests. Post-run/readiness RSS samples are neither peaks
nor physical capacity guarantees. The serialized history is re-prefilled for every
request; this runtime does not retain conversation KV tensors between HTTP calls.

## Reference agreement and limits

All **144 measured HTTP replies** match independent direct SDPA Transformers
generation in **text, all usage counts, and finish reason**, across all 72 pairs.
The 36 excluded preflight/warmup replies also match their reference. There are
**zero recorded reference mismatches**; no disagreeing runs were discarded.

The final regression suite passed **582 Python tests**, including 12 new harness
cases for valid scripted histories, full message payloads, fragmented Unicode
SSE, missing usage/terminal failures, empty role-only content, observed staggered
arrival, early-end rejection, cancelled-pair task cleanup, reference disagreement
fields, and summary fidelity. Runtime/model source files are unchanged from merged
main. Source fingerprints match the measured files, all 10/11 checkpoint-file
hashes match the previous phase, and all 18 primary server logs end in graceful
shutdown. The separate smoke check also stopped its three owned servers.

HTTP chat streams expose text and usage, not token IDs. Direct generation records
IDs; HTTP matches verify text, token usage, and finish reason, not token-ID equality
through the chat API. Reference agreement does not establish factual correctness,
reasoning ability, or code validity. The code replies were not executed. Scripted
histories are synthetic input conversations, not model-generated dialogue. The
experiment does not test many-client overload, very long contexts, persistent
prefix caching, GPUs/MPS, quantization, other checkpoints, or a new llama.cpp ranking.

The full Python regression suite includes the unchanged engine's ownership and
cancellation tests. The new real-model study measures normally completed chats
and final cleanup; it does not add a new real active-cancellation matrix.

## Interpretation and next step

**Keep the existing defaults.** Rowwise is useful as an opt-in CPU option for
some two-request workloads, particularly Qwen’s mixed generation, and substantially
reduces ordinary-batching costs. It is not a consistent win over unbatched
execution, especially with longer supplied histories. No single global mode is
shown to be best for all tested situations.

The next focused experiment should separate **prefill**, **growing-context decode**,
and **cache pack/split** time on the history workload. That evidence can motivate
a small cache-layout improvement or a phase-dependent batching policy (for example,
individual prefill plus shared decode), but neither policy is implemented or
established as faster here. This is more targeted than promoting a default from
the earlier counting-only result.

For reproducible commands, see [CHAT_WORKLOADS.md](../../CHAT_WORKLOADS.md). Raw
per-request outputs/latencies, observed arrival proofs and memory traces, source/
model hashes, and server logs are retained under [raw](raw/manifest.json).
[Final verification](verification.json) records the completed matrix and checks.
Earlier benchmark datasets and models are preserved. No test model server is left
running, and no dependency or model was downloaded in this phase.
