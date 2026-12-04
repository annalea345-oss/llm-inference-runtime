# Progress

## 2026-10-15 — Milestone 1: FCFS baseline

Started from an empty repository and created a runnable Python package.

### Increment 1: Architecture and package setup

- Selected Python 3.10+, FastAPI, asyncio, and Uvicorn.
- Added `pyproject.toml`, development dependencies, `src` layout, and ignore rules.
- Defined module boundaries and an incremental roadmap in README.md.
- Kept execution independent of HTTP through a small executor protocol.

### Increment 2: Runtime and HTTP path

- Added a bounded FIFO waiting queue and one run-to-completion FCFS worker.
- Added deterministic prompt-word cycling with simulated prefill and decode delays.
- Added POST `/generate` with SSE token and terminal events, and GET `/health`.
- Added request validation, overload rejection, request IDs, executor error
  isolation, lifespan startup/shutdown, and cooperative disconnected-stream cleanup.
- Used per-request output queues so slow readers do not block the scheduler.
  Their per-request output is limited by `max_tokens`; total retained stream
  memory is not globally bounded.

### Increment 3: Validation and documentation

- Added tests for generation, ordering, overload, shutdown, abandonment, executor
  failure recovery, HTTP validation, health, SSE format, and actual incremental
  ASGI body delivery before generation completes.
- Documented setup, API behavior, concurrency, head-of-line blocking, architectural
  decisions, limitations, and future milestones.
- Validation: `.venv/bin/python -m pytest -q` — **15 passed in 0.33s**
  on Python 3.12. Dependency installation completed in the local `.venv`.
  The direct ASGI streaming test verifies incremental delivery; no live network
  performance benchmark was run.

### Decisions and limits

The scheduling unit is an entire request. Async HTTP handling keeps the server
responsive, but inference is serialized. There is no continuous batching,
independent prefill/decode scheduling, KV cache, explicit cancellation API,
benchmark harness, or real model in this milestone. The current disconnect flag
is minimal lifecycle cleanup, not the planned cancellation subsystem.

Next: add measurements and a repeatable benchmark before changing scheduling, so
later work can demonstrate its effect against a recorded FCFS baseline.

## 2026-10-15 — Continuous batching milestone

Implemented continuous batching at user request, ahead of the measurement
milestone. This includes the necessary step-based execution and an initial
shared token-budget policy; the benchmark milestone remains outstanding.

### Architecture and behavior

- Added `ContinuousBatchScheduler` in `batching.py` and made it the API default.
  Retained the original FCFS scheduler and its tests as a baseline.
- Added explicit waiting, prefill, decode, finished, cancelled, and failed states,
  with scheduler-owned prompt progress and output indices.
- Defined `ExecutionStep` and an asynchronous step executor interface. The
  simulated executor performs chunked prefill separately from single-token
  decode, without HTTP dependencies or retained model state.
- Bounded active requests separately from the waiting queue. Defaults are eight
  active requests, 64 waiting requests, and 32 token units per iteration.
- Shared the budget between prompt word pieces and generated pieces. Chunking
  allows prompts larger than the budget to progress. Round-robin selection
  persists across iterations; each resident request gets at most one step per
  iteration, so a small budget does not starve later active requests.
- Execute selected simulated steps concurrently with an iteration barrier.
  Admission occurs at boundaries, allowing short requests to finish while long
  requests continue. No GPU batching or throughput improvement is claimed.
- Preserved SSE framing, per-request indices, overload responses, isolated
  executor errors, and cooperative disconnect cancellation. Disconnected
  requests discard in-flight results and release capacity at the boundary.
- Shutdown cancels in-flight steps and sends one terminal error to remaining
  connected requests, including requests queued before the worker's first turn.
  Queue accounting remains balanced and scheduler restart is supported.
- Expanded health output with active count and all active request IDs; retained
  the legacy single-ID field as a representative ID.

### Validation and review

- Full suite: `.venv/bin/python -m pytest -q` — **39 passed in 0.51s**.
- Tests cover budgets of 1/2/5/32, long-prompt chunking, round-robin selection,
  concurrent in-flight steps, late admission, short-before-long completion,
  bounded admission, prefill/decode failures and cancellation, queue accounting,
  shutdown in both phases, immediate shutdown, restart, and invalid settings.
- Retained HTTP validation, overload, SSE payload, direct ASGI incremental
  delivery, and FCFS baseline tests. Added an actual ASGI disconnect test that
  checks no additional token is emitted and the active slot is released.
- Live single-worker Uvicorn checks confirmed a two-token request completed
  while a 100-token request remained active, correct SSE/health responses, and
  active-slot cleanup after closing the long stream.
- `git diff --check` passed. README documents configuration, executor contracts,
  fair scheduling, cancellation behavior, and the iteration barrier.
- Changes remain uncommitted for review; no merge or push was performed.

### Remaining limitations

Cancellation is cooperative stream-disconnect cleanup, without a cancellation
endpoint. Slow steps hold up the current iteration. The shared fair policy has
no decode priority or latency guarantee. The executor remains a deterministic
word-piece simulation; KV cache, real model integration, measurements, and
production backpressure remain future work.

## 2026-10-19 — Simulated KV-cache milestone

### Architecture and behavior

- Added scheduler-owned `SimulatedKVCache` accounting with immutable per-request
  allocation records and detached snapshots. It models token slots, not tensors
  or physical memory; the default capacity is 8192 slots.
- Reserve each admitted request's prompt count plus `max_tokens`. Track actual
  usage after successful prefill chunks and decode outputs, including the final
  output before release. Whitespace-only prompts consume one prompt slot.
- Enforce `used <= reserved <= capacity`. Reservations guarantee space for future
  growth, avoiding memory deadlock among active requests without preemption.
- Preserve FIFO admission under memory pressure. A pending queue head retains its
  waiting slot and unfinished-task ownership, remains visible in health, and
  prevents smaller requests from bypassing it. Active round-robin planning and
  token budgets are unchanged.
- Reject impossible footprints with HTTP 422 before queue insertion. Temporary
  pressure delays admission; waiting overload still returns HTTP 503.
- Release usage and reservations on completion, cooperative disconnect, execution
  failure, invalid decode output, and shutdown. In-flight reservations remain
  owned until steps settle. Finalization is idempotent, and restart begins empty.
- Expose capacity, reserved, used, and available-to-reserve token counters through
  `/health`. Keep the executor interface and retained FCFS baseline unchanged.

### Validation

- `.venv/bin/python -m pytest -q` — **64 passed in 0.24s**.
- Added atomic accounting and invalid-capacity tests; exact-fit whitespace and
  oversized HTTP requests; chunked usage and slow-reader release; FIFO pressure,
  pending-head queue limits and health; abandonment of a blocked head; failure,
  cancellation, and shutdown at partial prefill and decode; restart and invalid
  decode cleanup. Existing multi-request budget/fairness tests assert per-request
  and global memory invariants at every planning boundary.
- Extended actual ASGI disconnect and overlapping lifecycle tests to check cache
  release and ownership during delayed executor cancellation.
- `git diff --check` passed. No live network performance benchmark was run.

### Limits and next work

Reservations are conservative and strict FIFO admission can block smaller work.
The bound excludes Python objects, prompt strings, and buffered output events.
There is no paging, eviction, prefix sharing, real cache allocation, or explicit
cancellation endpoint. The recommended next milestone is request timing and a
repeatable benchmark before further scheduling changes.

## 2026-10-20 — Measurement and benchmark milestone

### Architecture and behavior

- Added request-owned monotonic submission, admission, token-emission, and terminal
  timestamps to both continuous batching and the FCFS baseline. No global request
  history or extra runtime dependency is introduced.
- Derive queue wait, time to first token, inter-token gaps, and end-to-end duration
  in milliseconds. Missing lifecycle boundaries remain null, and terminal timing
  is idempotent. Successful SSE done payloads include additive timing data.
- Added `python -m llm_runtime.benchmark`: fixed-concurrency closed-loop clients,
  deterministic prompt/output lengths, warmup exclusion, per-request deadlines,
  raw samples, nearest-rank percentiles, and completed request/token throughput.
- Reports include runtime configuration and Python/platform metadata; failures are
  counted separately and excluded from successful latency distributions. CLI
  failures return nonzero. Shutdown cleans up timed-out work cooperatively.
- Kept the scope explicit: benchmark clients submit directly to schedulers and
  consume internal events; HTTP delivery and real model performance are excluded.

### Validation and recorded experiment

- `.venv/bin/python -m pytest -q` — **79 passed in 0.37s**.
- Clock-controlled tests verify exact durations in both schedulers; failure,
  waiting cancellation, immediate/active shutdown, SSE serialization, percentile
  calculations, warmup exclusion, rejection accounting, timeout cleanup, and CLI
  failure exit codes.
- Recorded identical FCFS/continuous workloads at client concurrency 1 and 4 in
  `benchmarks/simulated-c1.json` and `benchmarks/simulated-c4.json`; reproduction
  commands and interpretation are in `benchmarks/README.md`.
- Twelve measured requests per run, eight prompt pieces, alternating 2/16 output
  pieces, 10ms prefill and 5ms decode delays: all runs completed successfully.
  Concurrency 1: 144.15 FCFS vs 140.24 continuous simulated tokens/s. Concurrency 4:
  144.39 vs 427.77. These are single-run simulator observations, not GPU claims.

### Limits and next work

Scheduler timestamps measure event emission after barriers, not HTTP client
receipt. The workload is closed loop rather than an arrival-rate load test; long
outputs contribute more samples to pooled inter-token statistics. No confidence
intervals or production latency claims are made. Next: use the recorded benchmark
when evaluating prefill/decode policy changes, or implement explicit cancellation
with request lookup and KV cleanup. External HTTP benchmarking remains future work.

## 2026-10-22 — Prefill/decode scheduling milestone

### Architecture and behavior

- Retained `round_robin` as the default; added optional `decode_first` scheduling
  with `prefill_token_budget=8`. The cap is validated as a positive integer and
  affects only the new policy; values above the shared budget are clamped.
- Decode-first schedules decodes before prefills, protects one prefill token in
  mixed batches with budget >= 2, and alternates phases when the budget is one.
  Selected requests rotate within their phase, preserving resident progress under
  newly arriving work. Each request gets at most one step per iteration.
- Cap total prefill work even in prefill-only batches, intentionally allowing
  unused shared budget. Keep iteration barriers, FIFO memory admission, execution
  interfaces, output content, and KV ownership unchanged.
- Extended the benchmark with repeating prompt-length patterns and a `policies`
  mode that compares both continuous-batching policies. JSON schema 2 includes
  per-run configurations and prompt counts for every request sample.

### Validation and experiments

- `.venv/bin/python -m pytest -q` — **113 passed in 0.55s**.
- Tests verify priorities, total/prefill budgets, default preservation, phase
  fairness under arrivals, one-token alternation across phase disappearance,
  exact output and memory invariants, cancellation/failure/shutdown/restart, mixed
  benchmark workloads, invalid configuration, and comparison CLI metadata.
- Independent read-only review found no blocking issues; an additional ad hoc
  check covered 4,410 planner phase/budget/cap combinations.
- Three repeated mixed-workload comparisons are recorded in
  `benchmarks/policies-mixed-{1,2,3}.json`; reproduction and interpretation are in
  `benchmarks/scheduling-policy.md`. All 16 requests completed for both policies
  in every comparison, without rejection, timeout, or failure.
- On this workload, output-gap p95 changed from 8.48–8.86ms round-robin to
  2.51–2.74ms decode-first; throughput fell from 187.06–189.19 to 166.82–171.82
  simulated tokens/s, and first-token p95 rose from 288.17–290.60ms to
  388.76–393.29ms. This tradeoff supports keeping the new policy optional.
- `git diff --check` passed.

### Limits and next work

Progress is guaranteed in scheduling turns for resident work, assuming executor
steps return; there is no wall-clock latency guarantee. Capped prefill can leave
budget unused. The simulator has fixed total prefill sleep per prompt and an
iteration barrier; these observations do not predict GPU behavior. The closed-loop
benchmark preserves workload content/order, not identical arrival times.

Next: explicit request cancellation with request lookup, API lifecycle handling,
and existing KV cleanup, followed by real-model integration when the simulated
runtime behavior is stable. External HTTP benchmarking remains future work.

## 2026-10-22 — Explicit request cancellation milestone

### Architecture and behavior

- Added a scheduler-owned live request registry populated only after successful
  queue insertion and evicted at finalization. Its size is bounded by waiting
  plus active capacity; completed streams do not retain registry entries.
- Added synchronous `cancel(request_id)` on the owning event loop and
  `POST /requests/{request_id}/cancel`. Accepted live requests return HTTP 202;
  unknown or finalized IDs return 404; stopped/stopping runtimes return 503.
- Separate explicit `cancel_requested` intent from disconnected `abandoned`
  streams. Connected cancelled requests receive exactly one done event with
  `finish_reason="cancelled"`, generated count, and timing data. Disconnected
  streams remain silent.
- Remove queued requests and pending FIFO heads immediately, restoring waiting
  capacity and preserving survivor order. Use only public asyncio queue operations;
  reinsert retained work before balancing task bookkeeping so join never observes
  a false zero. Waiting cancellation costs O(waiting capacity).
- Active cancellation remains cooperative at iteration boundaries: preserve KV
  reservations until in-flight work settles, then discard its result and finalize.
  Requests not selected in the current iteration also clean up at the boundary.
- Accepted cancellation wins over final decode, execution failure, or subsequent
  shutdown; an already finalized request is absent and returns 404. Repeated
  active cancellation returns 202 until finalization. Waiting cancellation
  finalizes immediately, so repeating it returns 404.
- Keep both scheduling policies, executor interfaces, and the FCFS baseline
  unchanged. Earlier buffered token events can still be delivered after the
  cancellation response; execution is not interrupted per request.

### Validation

- `.venv/bin/python -m pytest -q` — **133 passed in 0.51s**.
- Added 20 deterministic gated tests for both policies and prefill/decode phases,
  final-decode and error races, unselected active cancellation, retained KV until
  the barrier, immediate waiting/pending slot recovery, survivor FIFO order,
  balanced queue accounting, live lookup cleanup, repeated cancellation,
  shutdown/disconnect precedence, restart, and actual ASGI streaming cancellation
  using X-Request-ID. HTTP tests cover 202, 404, and 503 behavior.
- Independent read-only review found no blocking issues in queue rotation,
  lifecycle precedence, registry cleanup, or memory ownership.
- `git diff --check` passed. README includes endpoint semantics and a manual curl
  example; no new live network performance experiment was needed.

### Limits and next work

Active cleanup still waits for the iteration barrier; a stuck executor delays
cancellation. Terminal IDs and durable cancellation history are not retained.
Cancellation is event-loop-local and the API still requires one runtime process.

The next milestone is optional real-model execution: first select a small model
and supported hardware/backend, then evolve the executor boundary and verify
blocking-work isolation, output correctness, and actual memory behavior. Real KV
tensors and tokenizer integration will need explicit design; current memory and
performance measurements remain simulations. External HTTP benchmarking is also
still available as a separate follow-up.

## 2026-10-22 — Optional real-model CPU milestone

### Architecture and behavior

- Added optional PyTorch/Transformers dependencies and a pinned download helper
  for HuggingFaceTB/SmolLM2-135M-Instruct. Download only tokenizer/configuration and
  safetensors weights into ignored `.models/`. The default server remains the
  lightweight simulator; real startup uses a separate explicit factory and local
  files only, without remote model code or automatic downloads.
- Added a dedicated serialized worker thread for loading and model forwards.
  Repeated asyncio cancellation waits for queued/running work to settle before
  returning, preserving cache ownership. Worker shutdown rejects new submissions,
  joins off-loop, and is idempotent.
- Tokenize single-turn instructions with the model chat template; scheduler
  prefill budgets, context validation, and logical cache reservations now use
  model token IDs when supplied. Context/capacity rejection remains HTTP 422.
- Run actual chunked prefill and greedy decode with independent cached KV tensors
  per request. Added DecodeResult token IDs and EOS handling without changing
  existing string-returning simulator executors. Empty text pieces support EOS
  and buffered incomplete UTF-8 suffixes.
- Add optional request cleanup/lifespan hooks. Completion, EOS, cancellation,
  executor errors, and shutdown drop model state after work settles. Lifespan
  cleanup also covers scheduler startup failures. Health separates backend,
  context, parameter bytes, and KV tensor snapshots from logical token accounting.
- Keep scheduling continuous but model calls serialized, not fused tensor batches.
  CPU float32 and two PyTorch intra-op threads are the initial supported setup.

### Validation and recorded real execution

- Full suite at this increment: `.venv/bin/python -m pytest -q` — **160 passed**.
- Optional offline model tests use a tiny randomly initialized Llama and compare
  chunk sizes 1/2/32 against reference greedy generation; verify EOS, Unicode
  buffering, independent caches, real tensor bytes, and release. These tests skip
  if model dependencies are absent; normal simulator/protocol tests stay offline.
- Worker/protocol tests verify optional dependency isolation, model token counts,
  EOS streaming, capacity/context limits, release after terminal paths, cleanup
  failure isolation, asynchronous loader lifecycle, and startup failure cleanup.
  An integrated blocked-thread shutdown test confirms reservations remain owned
  until work settles, even after repeated cancellation.
- Downloaded the pinned real checkpoint and ran the reproducible
  `scripts/verify_local_model.py`: two concurrent ASGI requests matched reference
  token IDs and decoded text, with EOS/length handling, cancellation, and zero
  remaining per-request KV state. The France prompt generated
  "The capital of France is Paris.".
- Recorded `benchmarks/local-model-smoke.json`; environment and interpretation in
  `benchmarks/local-model.md`. On this Apple M3/16 GB machine the local model loaded
  in 2.20s; parameter tensors used ~513 MiB, observed KV snapshots peaked at
  ~4.18 MiB, and whole-check process RSS peaked at ~1.04 GiB. These are single-run
  observations including reference generation, not production benchmarks.
- Live single-worker Uvicorn/curl verification confirmed local factory startup,
  health metadata, real SSE token/text output, EOS terminal event, and clean
  shutdown. Test server stopped afterward. `git diff --check` passed.

### Limits and next work

Logical token capacity is not a physical RAM bound. The native allocator can keep
freed memory, and a stuck forward can delay shutdown. The local backend is tested
with SmolLM2 only; it does not implement CUDA/MPS, quantization, tensor batching,
paged KV tensors, sampling, multi-turn chat history, or a chat-compatible API.
Model quality is not established by the smoke check.

Next: add a minimal chat-compatible adapter and external HTTP streaming benchmark
before choosing a chat interface, or profile/extend the model-step interface for
true batching. Keep physical memory and real performance measurements separate
from simulated scheduling results.

## 2026-10-23 — Text-only chat-compatible API milestone

### Architecture and behavior

- Added `/v1/models`, model lookup, and `/v1/chat/completions` with a deliberately
  defined text-only Chat Completions subset. Model aliases identify the selected
  backend: simulated, local-model, or runtime/custom alias. No hosted API call,
  new model download, or OpenAI account is required.
- Accept bounded system/user/assistant histories, with an optional initial system
  message and alternating turns ending in user. Validate before admission: at
  most 64 messages and 8192 combined content characters, one output choice, and
  either max_tokens or max_completion_tokens in 1–512 (default 16).
- Preserve greedy semantics: temperature omitted/null/zero only. Reject unsupported
  fields, tools, multimodal content, sampling, and unsupported roles explicitly.
  Use HTTP 400 error envelopes for chat validation while retaining /generate's
  existing HTTP 422 format. Unsupported aliases return 404.
- Pass the full history once to the real tokenizer's chat template through
  submit_chat/tokenize_messages, avoiding single-user double wrapping. Simulator
  fallback uses readable role-labelled text. Context and logical memory limits
  still apply to the resulting tokens before queue insertion.
- Return complete assistant messages with prompt/completion/total token usage, or
  data-only SSE deltas with stable completion IDs, model, timestamp, final stop or
  length reason, optional final usage chunk, and [DONE]. EOS maps to stop.
- Share existing scheduler ownership, capacities, lookup, and cancellation. Keep
  raw runtime IDs in X-Request-ID; chatcmpl-prefixed completion IDs are transport
  identifiers. Cancellation yields a compatible error rather than a fabricated
  success finish reason: JSON409 or streamed error+[DONE] after HTTP200.
- Watch nonstream disconnects while collecting output; reuse streaming cleanup for
  disconnects and header-send failure. No conversation history database is added.

### Validation and real-model evidence

- Tests at completion: `.venv/bin/python -m pytest -q` — **221 passed**.
- Added chat validation/discovery/format/usage tests, error and capacity mappings,
  shared cancellation and shutdown, full-history fake tokenization, direct-ASGI
  incremental content/disconnect/header failure, and nonstream task cleanup.
  Added an offline local tokenizer test proving full-history single templating.
- Independent read-only review found no blocking issues; its transport and local
  tokenizer coverage suggestions were added.
- Ran `scripts/verify_chat_api.py` with the pinned real checkpoint. Nonstream and
  streamed multi-turn results matched independent reference greedy generation,
  with 48 prompt tokens, six completion tokens (including EOS), and zero remaining
  per-request caches. Recorded benchmarks/chat-api-smoke.json and interpretation
  in benchmarks/chat-api.md.
- Live Uvicorn/curl check verified discovery plus real chat deltas, stop finish,
  final usage, and [DONE]. Test server stopped after verification.
- `git diff --check` passed. CHAT_API.md describes exact options, error semantics,
  client setup, ownership, and compatibility limits. README and LOCAL_MODEL updated.

### Limits and next work

This is a text-only compatibility subset, not a complete OpenAI API. Sampling,
tools, images/audio, persistent conversations, arbitrary message ordering, CORS
for arbitrary browser origins, and a packaged chat interface remain outside this
milestone. Some clients need configuration changes to avoid unsupported fields.

Next: external HTTP streaming measurement and a concrete chat-client integration
configured for this supported subset, using local-model rather than hosted model
names. Continue measuring real-model/network performance separately from the
in-process simulator benchmarks.

## 2026-11-08 — Browser client and external HTTP measurement milestone

### Architecture and behavior

- Added a built-in same-origin browser client at `/`, packaged with the Python
  wheel. Plain HTML/CSS/ES modules use the existing text-only chat API; no frontend
  build, npm dependencies, separate host, public deployment, or model download.
- Added streamed conversations, optional instructions, output limit, Stop, New
  chat, model discovery, backend identification, and an explicit second-client
  link. Each tab keeps independent in-memory history. Failed/cancelled/empty
  replies remain visible but do not enter future conversation context.
- Handle partial UTF-8 and SSE boundaries, stable response identity, final usage,
  errors, and missing completion markers. Render all user/model text literally.
  Stop calls request cancellation when the raw ID is available and falls back
  to closing the stream; model cleanup remains cooperative at execution boundaries.
- Added detached request progress snapshots and runtime configuration to health.
  Show all clients' waiting/active states, prompt/output progress, logical slots,
  actual KV tensor snapshots, and this tab's observed response times. Telemetry
  excludes prompt text and token IDs; offline snapshots are marked stale.
- Added a separate loopback HTTP benchmark with bounded closed-loop clients,
  shared connection pool, warmup exclusion, request deadlines, validated SSE
  identity/finish/usage/[DONE], raw samples, error counts, and latency distributions.
  Measure headers, first nonempty content, completion, and received content gaps;
  do not label network deltas as model tokens. Throughput uses successful usage.

### Validation and recorded evidence

- `.venv/bin/python -m pytest -q` — **301 passed** at completion. This includes
  server asset/telemetry tests, 74 HTTP benchmark cases, and a wrapper running the
  optional Node parser suite when Node 20+ is available.
- `node --test tests/browser_stream.test.mjs` — **18 passed**, covering fragmented
  UTF-8/CRLF/multiline SSE, identity/usage errors, truncation, abort, and literal text.
- Built a wheel from an isolated temporary source copy and confirmed all four
  browser assets are included; no build output was left in the repository.
- Real Chrome/Playwright check against the local CPU model verified actual
  answers, conversation replay, two overlapping clients, Stop and cancelled-context
  exclusion, New chat, and zero remaining reservations/KV. Browser fixtures
  separately verified literal HTML rendering, truncated-response errors, failed
  history exclusion, offline health/recovery, and 390/320px layout. No page errors.
- Recorded benchmarks/browser-client-smoke.json and a representative desktop
  screenshot. Optional browser QA uses the already installed Chrome; Playwright
  is a separate optional extra. No browser binary was downloaded.
- Recorded external HTTP runs at client concurrency 1 and 2, eight measured
  requests plus two excluded warmups each. All completed successfully. Mean first
  content was 68.31ms and 133.73ms; throughput was 53.94 and 54.55 output tokens/s.
  These results are consistent with serialized CPU forwards, not a batching speedup.
  Full samples/methodology are in benchmarks/http-local-c1.json, http-local-c2.json,
  and http-local.md. Browser clients were closed during measurement.
- Independent review found a benchmark identity-validation gap; corrected it and
  added malformed/mixed identity cases before recording measurements. Stale health
  labeling was also improved. Final transport review found that stopping at [DONE]
  prevented HTTP connection reuse; fixed by recording that timestamp then draining
  to HTTP EOF. Added drain/deadline/trailing-data tests, verified one/two reused
  connections in server logs, and rerecorded results without concurrent QA work.
  `git diff --check` passed.
- Browser and HTTP test server stopped after verification. BROWSER_CLIENT.md,
  README, CHAT_API, and LOCAL_MODEL document setup, behavior, and limits.

### Limits and next work

This remains a local educational client: no authentication, durable chat storage,
Markdown rendering, tools, file uploads, GPU backend, or fused model batching.
Health polling can miss brief phases/peaks, logical slots are not a RAM bound,
and the tiny single-workload HTTP samples are not production capacity evidence.
Browser QA covers installed Chrome, not every browser or an accessibility audit.

Next: choose a measured backend improvement such as real tensor batching or
hardware acceleration, or strengthen deployment/observability if sharing the
service becomes the goal. Compare equivalent real workloads and preserve the
simulator as a deterministic regression baseline.

## 2026-11-09 — Engine comparison research milestone

- Reviewed primary sources for vLLM, SGLang, llama.cpp, and MLX LM. Recorded
  four exact upstream commits and SHA-256 hashes of five reviewed source files in
  research/engine-comparison/sources.json. Moving documentation pages are labeled
  separately rather than attributed to those commits.
- Documented the current serial CPU executor, per-request KV ownership, logical
  reservation limits, and existing small HTTP baseline alongside the comparison.
  Established engines already offer batching, cache reuse, and observability;
  no novel feature gap, upstream bug, or performance winner is claimed.
- Identified benchmark portability work: explicit model selection, configurable
  readiness/metadata, and preflight for streamed usage/terminal semantics. The
  current runtime-specific benchmark is not assumed to work unchanged elsewhere.
- Proposed llama.cpp as a conditional first CPU control, verifying checkpoint
  conversion, tokenizer/template, float32 weights/KV, and thread/backend settings.
  MLX acceleration would be a separately labeled deployment profile. Neither
  engine has been installed, converted, launched, or measured in this milestone.
- Added an experiment plan covering mixed workloads, closed-loop versus fixed
  arrivals, cold/warm prefixes, cancellation, bounded memory pressure, repetitions,
  raw run manifests, and evidence gates before selecting the runtime improvement.
- Validation: parsed the source manifest, checked commit/hash formats and pinned
  URLs, verified all five hashes against the pinned upstream files, resolved
  18 local Markdown links across the README and research documents,
  and ran `git diff --check`. Runtime code/dependencies were unchanged; the
  previously recorded 301 Python / 18 JavaScript test results were not rerun.

Next: implement the portable benchmark preflight/adapter and verify the first
external engine's compatibility before recording comparative measurements. Use
those results to choose real tensor batching, prefix reuse, or decision traces
with workload replay. Findings and detailed protocol are linked from README.

## 2026-11-09 — Portable HTTP benchmark preflight

### Implemented behavior

- Added `runtime` and `portable` measurement profiles. Runtime defaults preserve
  health metadata/discovery; explicit model selection handles multiple advertised
  models. Portable mode can use an explicit model without any discovery or health
  dependency. A configurable local readiness path accepts JSON or text bodies;
  HTTP success is recorded separately from the generation check, not as liveness.
- Added one excluded streaming preflight before warmup/measurement, plus
  `--preflight-only`. Structured failure reports identify readiness, model
  selection, or stream failure and prevent measured work. No automatic fallback
  or application retry. Metadata calls and streams have bounded deadlines;
  redirects are disabled even for an injected client configured to follow them.
- Added explicit required/optional/disabled usage policies. Optional mode requests
  usage but permits its absence; disabled mode omits the stream option. Any
  supplied usage is still validated. Accept usage on a finish chunk or in its
  own final chunk; reject duplicates and nonterminal usage.
- Report schema version 2 includes preflight details, usage availability counts,
  and closed-loop arrival labeling. Token throughput is null if any completed
  measured stream lacks verified usage or nothing completes; latency remains
  available. No token estimates from network chunks or partial usage subsets.
- Preserved strict identity/terminal/error/deadline validation and response
  draining for connection reuse. Also reject incomplete trailing SSE data after
  the terminal marker. The preflight uses the workload prompt and may warm a
  server prefix cache; it is not evidence of a cold-cache workload.

### Verification and limits

- `.venv/bin/python -m pytest -q` — **354 passed**, including **127 HTTP benchmark
  cases** (53 added). No scheduler, model executor, or browser behavior changed.
- Real loopback HTTP with the existing pinned SmolLM2 CPU checkpoint verified
  runtime preflight, portable usage-required concurrency 2, portable usage-disabled
  latency measurement, and an unknown model rejected with HTTP 404 before any
  measured workload. Four measured smoke requests completed. Recorded raw samples,
  command/options, tested module hash, and final health in
  benchmarks/http-preflight-smoke.json. Server logs showed reused connections
  across discovery/preflight and across warmup/measurement.
- Final health had zero queued/active requests and zero logical reserved/used KV
  slots. The temporary local server was stopped after verification. No engine,
  dependency, or checkpoint was downloaded.
- `git diff --check` passed; smoke JSON/module hash validated and 27 local
  documentation links resolved. Added benchmarks/http-compatibility.md and updated
  the README, browser measurement guide, benchmark index, and research plan status.

This verifies the portable protocol against this runtime and deterministic alternate
transport fixtures, not an actual external engine. No cross-engine speed or feature
gap is claimed. Full comparison manifests/workloads, fixed-arrival replay, and
external cancellation/memory experiments remain pending.

Next: check/build the pinned llama.cpp revision and convert the existing checkpoint
faithfully; verify tokenizer/template and CPU/weight/KV precision, then exercise
the preflight against that server before recording comparative measurements.

## 2026-11-09 — Pinned llama.cpp CPU compatibility verification

- Downloaded the previously reviewed llama.cpp commit
  `a4d4f2fd4ec85ec6a0a9ece4870416c1b6cc24f5` as an archive into ignored
  `.experiments/`. Reviewed its MIT license/build/conversion requirements first.
  Installed CMake 4.1.3 and SentencePiece 0.2.1 in a separate experiment tools
  environment; project dependencies and the existing checkpoint were unchanged.
- Built the CPU server with Metal, Accelerate, BLAS, OpenMP, UI/assets, and HTTPS
  support disabled. No upstream patch was required. Set a Git discovery ceiling
  so the archive build reports unknown provenance instead of inheriting the
  parent runtime repository's commit; captured archive/executable/library hashes.
- Converted existing checkpoint weights to a roughly 538 MB float32 GGUF using
  the existing PyTorch/Transformers/NumPy plus upstream source-tree GGUF tooling.
  Did not install upstream's different pinned conversion requirements wholesale.
- Added scripts/verify_llama_cpp.py for existing artifacts and a running external
  server. Verified all **272 tensors** exactly against source values widened to
  float32, including the HF-to-GGML Q/K RoPE layout permutation; verified the
  embedded template and BOS/EOS/padding IDs.
- Four single/system/multi-turn/Unicode fixtures matched both rendered templates
  and prompt IDs between Transformers and llama.cpp. Required-usage portable
  preflight and eight measured HTTP smoke requests completed at concurrency 1/2,
  with two excluded warmups per setting. Each measured request reported 40 prompt
  tokens and 8 output tokens with EOS finish. A separate JSON completion answered
  the France question with `The capital of France is Paris.`
- Captured launch/configuration/build details in benchmarks/llama-cpp-build.json;
  raw fixtures, usage/timing samples, server properties, final slots/metrics,
  checkpoint hashes, and verifier hash in benchmarks/llama-cpp-smoke.json.
  Documented setup, downloads, commands, limits, and follow-up in
  benchmarks/llama-cpp.md and linked the updated research/roadmap.
- Both slots were idle; final metrics reported zero processing/deferred requests
  and zero cached-prefix tokens. Stopped the temporary server. Physical memory
  release, cancellation, overload recovery, long contexts, and fairness have not
  been established by this smoke check. CPU kernels/libraries and scheduling
  still differ, even with matched precision and model-thread settings.
- `.venv/bin/python -m pytest -q` — **354 passed**. The added verifier was exercised
  against actual converted tensors and a live external server. Documentation
  links, recorded hashes, JSON, and `git diff --check` were also validated.

This completes external compatibility for the recorded configuration, not a
performance comparison or a new runtime backend. Large sources/builds/weights
remain ignored locally. Next: versioned short/long/mixed workloads, repeated
alternating-engine CPU runs, bounded cancellation/recovery and memory observations,
then choose one runtime improvement from the evidence.

## 2026-11-09 — Repeated CPU comparison and lifecycle findings

### Measurement implementation

- Added versioned exact short/longer-prompt/larger-output cases and a mixed
  pattern in benchmarks/cpu-workloads-v1.json. Shared comparison client records
  request class and submission offsets, preserves strict SSE validation, and
  checks server prompt usage against verified tokenizer counts.
- Added scripts/compare_engines.py: five repetitions, concurrency 1/2, alternating
  engine/workload/concurrency order, one restarted loopback server at a time,
  excluded startup/preflight/warmup, checkpointed raw reports, and guaranteed
  child-process cleanup. Timing intervals have no concurrent health/RSS polling.
- The bounded pilot discovered changing `created` timestamps in longer llama.cpp
  streams. Pinned server-task.cpp computes time at chunk serialization. Added an
  explicit `--created-policy per_chunk`; default remains stable. Both policies
  validate integer timestamps and stable ID/model, finish reason, usage, terminal
  marker, deadlines, and HTTP drain. Raw samples record timestamp changes.
- Separate lifecycle sessions probe active/queued disconnect, follow-up recovery,
  our explicit cancel endpoint with its connection kept open, and five bounded
  mixed memory waves. Native admission probe separately tests logical reservation
  pressure. Sources/builds/model artifacts remain unchanged and no dependencies
  or weights were downloaded.

### Recorded results and interpretation

- All **80 timing runs / 640 measured requests completed**, with no measured
  rejection/error/timeout. Prompt counts were 40/562/56 and outputs 8/24/96 for
  short/longer-prompt/larger-output cases across both engines. Homogeneous warmup
  covers live concurrency (1/2); mixed warmup covers all four pattern entries.
- Our runtime had lower median per-run mean first-content latency in each tested
  profile. llama.cpp's larger-output median throughput rose from 65.88 tokens/s
  at concurrency 1 to 109.03 at 2; our serial executor rose from 63.20 to 65.13.
  These are whole-engine results for the pinned native CPU build with
  BLAS/Accelerate/Metal disabled, not a general engine ranking or proof of a
  scheduler-only cause. Full tables and per-run variation are in the report.
- Active disconnect reached observed idle in about 23 ms in one probe per engine.
  llama.cpp removed its queued task after about 926 ms while both blockers were
  still active. Our queued disconnected request remained counted during the
  two-second window, reproducing the pilot finding. Both engines reached idle
  after all streams closed and successfully served follow-ups. Explicit native
  cancellation delivered request_cancelled/[DONE] while its stream stayed open.
- The native token-pressure probe submitted two individually valid requests,
  each reserving 4,242 slots against an 8,192 cap. It observed one active/one
  waiting despite a free active slot. Explicit waiting/active cancellation
  released all tracked KV and follow-up succeeded. Reservations precede actual
  usage; this does not enforce or test host-RAM exhaustion.
- Final runtime state had zero queued/active requests, reserved/used slots, and
  tracked KV bytes. RSS rose across the five observation waves (about 857–873 MiB
  after waves for our runtime; 913–914 MiB for llama.cpp). This establishes neither
  a leak nor a stable plateau. Retained process memory needs separate profiling.
- Recorded 281 timestamp transitions in llama.cpp's measured samples. The prior
  short compatibility smoke therefore did not establish longer-stream coverage.

### Verification and next milestone

- `.venv/bin/python -m pytest -q` — **383 passed**. Tests cover mixed workers,
  workload validation, excluded phases, usage mismatches, explicit timestamp
  policy, process cleanup on error/stall, and invalid/incomplete report rejection.
  A test fixture initially patched sockets through async teardown; scoped that
  patch correctly and reran successfully. The native probe was also rerun after
  adding source-hash/command provenance.
- Added scripts/summarize_engine_comparison.py, which refuses incomplete matrices
  and summarizes distributions across per-run statistics. Saved exact raw JSON,
  manifest, lifecycle/admission records, and summary in benchmarks/cpu-comparison-v1.
  The report and artifact index explain settings, actual work, sample sizes,
  limitations, RSS interpretation, reproduction, and future work. Temporary
  servers were stopped; logs stay in ignored .experiments/.
- Validated all 95 dataset JSON records, the complete 80-run matrix, 640 measured
  completions and 170 excluded warmups, source/workload/probe hashes, exact summary
  reproduction from copied data, 56 local documentation links, and `git diff --check`.
- Recommended next: promptly reclaim disconnected waiting requests when active
  capacity is full, preserving FIFO/task accounting and step-boundary release.
  Add deterministic saturation/disconnect tests and repeat the real queued probe.
  Then test real tensor batching against the larger-output profile, preserving
  mixed-request latency checks, and investigate retained RSS. Fixed-arrival
  fairness replay, cache reuse, acceleration, and production-capacity stress are
  not established by this experiment. No scheduler/executor code changed here.

## 2026-11-10 — Immediate queued-disconnect cleanup

- Reproduced the comparison finding deterministically: with two model steps
  blocked and a full waiting queue, disconnecting the middle waiter left its slot
  occupied. The test failed before implementation without releasing either step.
- Added scheduler `abandon(id)`, which marks transport abandonment and reuses
  explicit cancellation. Waiting requests, including a memory-blocked pending
  head, are removed immediately. Active resources remain protected until their
  selected execution barrier settles. Late terminal/shutdown notifications are
  safe and no event is delivered to an abandoned transport.
- Wired native/chat streaming cleanup and non-streaming chat collection to their
  owning scheduler. Response callbacks bind that owner at construction rather
  than looking up a potentially restarted app state on closure.
- Found a further ASGI 2.4 case: installed Starlette relies on send errors, so a
  waiting stream with no new output did not observe the disconnect. A new test
  timed out before the listener change. Added a concurrent disconnect listener
  for modern transports; keep the existing listener for older transports and
  reap stream/listener tasks on completion, error, or external cancellation.
- `.venv/bin/python -m pytest -q` — **411 passed**, including **28 new cases**.
  New tests cover both policies, full-active/full-waiting saturation, FIFO,
  immediate replacement admission, no abandoned execution, single release,
  balanced join, native/chat/nonstream closures, handler cancellation, header
  failures, modern ASGI paths, pending memory admission, shutdown settlement,
  restart/late notifications, and successful response listener cleanup.
- Added a targeted reusable real-model verifier. Three queued-disconnect probes
  reclaimed the waiter with both blockers still active, observed at 1.19/1.28/
  1.24 ms including client/polling overhead. Three active-disconnect probes reached
  observed idle in about 23 ms. Explicit cancellation still emitted its terminal
  error/[DONE], all seven follow-ups completed, and final request/KV counters were
  zero. The temporary model server was stopped; no dependencies/models downloaded.
- Recorded commands, source/checkpoint hashes, versions, trial states, and final
  cleanup in benchmarks/disconnect-cleanup.json. Added a report and updated
  README, chat API, browser, model setup, benchmark index, and comparison follow-up.
  Previous comparison data is unchanged; no new throughput/RSS claim is made.
- Verified the live record's source hashes, all seven successful follow-ups,
  final zero counters/stopped server, 47 local documentation links, and
  `git diff --check` before committing.

Next: investigate retained RSS separately, then test real tensor batching against
the larger-output workload while preserving mixed-client responsiveness checks.

## 2026-11-10 — Retained CPU memory investigation

- Added isolated profiling tools without changing normal scheduler/executor/API
  code. Two normal real-HTTP sessions and a separate private diagnostic factory
  each ran 30 four-request mixed waves at concurrency 2. All **364 requests**
  completed, including the diagnostic post-intervention recovery wave. Sampled
  idle request/registry/reservation/KV counters were zero throughout.
- Normal sessions used no tracing, weak observers, forced GC, or allocator
  interventions. Idle RSS rose during warmup, then ended below wave 1: roughly
  849→719 MiB and 860→693 MiB. This extends the earlier five-wave observation but
  does not prove a permanent plateau or reconstruct its cancellation/polling and
  host conditions. Last-window fluctuations and exact raw observations are kept.
- Diagnostic-only instance hooks used compacted weak references. Across the
  120-request workload, all 120 released sequence objects and 7,200 released K/V
  Tensor wrappers were dead at idle. One completed request stayed alive at idle
  across every wave, consistent with last-iteration scheduler locals, and reached
  zero after shutdown. This is a bounded observed tail, not cumulative retention.
- All 272 model parameter objects stayed alive while loaded; model/parameter
  references were dead after cleanup. After recovery, 124 sequences / 7,440 K/V
  wrappers had been observed and were dead at shutdown. Wrapper lifetimes do not
  account for every native allocation or prove that all pages returned to the OS.
- Traced allocations made after model load rose about 1.05→1.56 MiB. A one-off
  idle GC collected 502 objects and reduced traced bytes about 1.53→0.97 MiB, but
  the corresponding RSS snapshot was higher. A best-effort macOS allocator relief
  probe reported zero released bytes. Neither probe establishes a useful normal
  request-time cleanup policy. No forced GC/trim was added to production.
- Checked Apple's primary malloc API documentation and installed SDK declarations;
  recorded header hash/API semantics and hardware. Native in-use counters, RSS,
  and post-load Python tracing are reported separately rather than added or
  treated as equivalent. The private controls require idle scheduler state and
  are absent from normal factories. Temporary child servers all stopped.
- Recorded completed manifests, raw normal/diagnostic waves, interventions,
  shutdown lifetimes, native API provenance, and reproducible summary in
  benchmarks/retained-memory-v1. Added an optional standard matplotlib chart,
  visually inspected it, and documented methods, observer effects, limitations,
  decisions, and reproduction in benchmarks/retained-memory.md. Matplotlib was
  already available in the base interpreter; no dependency/model was installed.
- `.venv/bin/python -m pytest -q` — **433 passed**, including weak non-retention,
  observer compaction, busy-state intervention refusal, normal-route isolation,
  archived result reproduction, and malformed/incomplete profile rejection.
- Validated all eight result/provenance JSON files, 90 zero-ownership idle waves,
  364 completions, source/workload/render hashes, exact summary reproduction,
  49 local documentation links, and `git diff --check`. Confirmed normal runtime
  source was unchanged; all three experiment child servers stopped.

Decision: no accumulating released KV objects were observed in this bounded test,
and RSS fell after warmup in both normal runs. This is not a general
leak-free guarantee or a unique explanation for every retained byte. Keep normal
memory cleanup unchanged. Next: prototype real tensor batching and compare
larger-output throughput, mixed-request latency, cancellation, and memory against
these baselines; treat earlier release of idle-loop request locals separately.

## 2026-11-16 — Larger-model compatibility before tensor batching

- Selected Qwen/Qwen2.5-0.5B-Instruct at pinned revision
  `7ae557604adf67be50417f59c2c2f167def9a775` after reviewing its model card,
  license, configuration, generation defaults, size, and installed Transformers
  support. Downloaded approximately 1 GB into ignored .models/qwen2.5-0.5b;
  preserved the original SmolLM2 checkpoint and installed no dependency.
- Added explicit pinned model selection to the download helper, preserving the
  original default. Separate model directories and identity/resume checks prevent
  accidental replacement of another selected model/revision or unknown contents.
- Existing float32 CPU executor worked with Qwen2 architecture without a new
  execution algorithm. Parameter count is 494,032,768, about 3.7 times SmolLM2;
  float32 parameter storage is 1,976,131,072 bytes. Model context is 32,768, while
  default logical KV capacity remains 8,192. No quantization/GPU/tensor batching.
- Neutralized reference-only repetition penalties explicitly: Qwen's generation
  defaults include sampling and repetition_penalty=1.1, while our executor is
  plain greedy argmax. Direct .generate references use do_sample=False and
  repetition_penalty=1.0 to match intended runtime behavior.
- Native output token IDs matched direct Transformers for both prompt cases;
  EOS/output-cap termination and in-flight cancellation passed. Multi-turn
  JSON/streamed chat matched direct reference and remembered Ada. Reran the
  original SmolLM2 native/reference smoke successfully after reference changes.
- Eight measured real-HTTP smoke requests completed at concurrency 1/2. Verified
  Unicode transport, one-token cap, oversized-token KV rejection, queued removal
  with two active blockers, active disconnect, explicit cancel, follow-ups, and
  zero final request/KV state. Temporary HTTP server stopped.
- Qwen correctly answered the France example, but called blåbær a blue whale.
  Added the exact Unicode reference fixture: direct Transformers, JSON, and SSE
  all produced the same incorrect answer. This is a reproduced model-quality
  limitation, not a passing factual test or evidence of a serving corruption.
- Native/reference smoke peak RSS was about 2.12 GiB. Final HTTP readiness/after-
  checks RSS samples were about 0.91/2.01 GiB. These are separate scopes, not a
  physical-memory cap or arbitrary-workload capacity. Four-request per-setting
  timing samples are recorded but not treated as a speed/scaling comparison.
- `.venv/bin/python -m pytest -q` — **444 passed**, including seven model-download
  selection/default/identity/resume cases and four additional tiny Qwen2 greedy
  reference/multi-EOS cases. Real verification uses the downloaded checkpoint;
  routine optional model tests remain offline and use tiny random weights.
- Added reusable HTTP verifier and recorded native, history, Unicode reference,
  HTTP, and original-model recheck JSON under benchmarks/qwen-0.5b. Documented
  exact model/decoding settings, hashes, versions, memory observations, quality
  limits, downloads, and browser switching commands. Model weights stay local.
- Validated the pinned model/source hashes, all original SmolLM2 file hashes,
  eight live HTTP completions, direct/native/chat/Unicode reference agreement,
  zero final KV state, server shutdown, 39 local documentation links, and
  `git diff --check` before committing.

The new branch preserves the completed profiling commit, which was not yet on
origin/main when this phase began. Next: implement optional real tensor batching
and evaluate each model against its own unbatched baseline, retaining memory and
cancellation correctness. Broader factual-quality tests and long-context/larger-
model sustained-memory tests remain separate future work.

## 2026-11-24 — Native Android chat client

- Started from merged `origin/main` (`997fc5d`). Added a standalone native Kotlin
  app under `android/`; the existing Python scheduler, executor, API endpoints,
  browser client, and model weights are unchanged. Android is another client;
  the Mac still owns model execution and KV state.
- Added configurable server address, model discovery, streamed text, multi-turn
  history, output limits, New chat, Stop, offline errors, and reconnect. Network
  operations run off the main thread. A ViewModel retains the transcript and
  active operation across Activity recreation; chat is not persisted to disk.
- Stop sends the raw request ID to the existing cancellation endpoint and closes
  the stream as fallback. Failed/stopped turns remain visible but are excluded
  from later history. Stream completion requires stable identity, valid finish
  and usage events, and `[DONE]`; premature EOF cannot become a successful turn.
- Added bounded SSE/discovery/error parsing, strict UTF-8 decoding, Unicode-aware
  history limits, and no automatic generation retries. Debug alone permits HTTP
  for local development; merged release manifest has cleartext disabled. The
  only app permission is Internet; no credentials or model files are packaged.
- Used the existing Android SDK 35, Build Tools 35.0.0, JBR 21, and cached
  AGP 8.8.0/Kotlin 2.0.0 toolchain. Committed the Gradle 8.10.2 wrapper with its
  official distribution checksum. First sync may download Gradle/library
  dependencies; no new language model was downloaded. MockWebServer/OkHttp and
  the JVM JSON implementation are test dependencies, not Android app dependencies.
- **26 Android JVM tests passed**: 20 protocol/history/input cases and six real
  HTTP cases, including one-byte chunks, Unicode, truncation, server rejection,
  raw-ID cancellation, Stop before start, and Stop before response headers.
- Debug APK and unsigned release APK built successfully. Android debug lint and
  release vital lint passed with no errors; debug lint retains seven warnings
  for newer dependency versions, backup configuration guidance, and English
  strings. This is an English development client, not a published/localized app.
- The existing Python suite remains **444 passed**. No Python runtime changes
  or new model downloads were needed for Android.
- Ran an Android 15/API 35 ARM64 emulator against the existing pinned
  Qwen2.5-0.5B-Instruct CPU/float32 checkpoint. Verified discovery, streamed
  answers, follow-up agreement with a direct JSON API request using exactly the
  same history, portrait/landscape controls and retained history, two admitted
  clients, explicit cancellation, successful peer completion, zero final active/
  queued requests and zero reserved/used KV slots, New chat, offline error, and
  reconnect. Inspected portrait and landscape screenshots. Recorded fixture
  evidence in `android/verification/qwen-api35.json`; screenshots/build outputs
  remain ignored under `.experiments/` and `android/app/build/`.
- The prompt `My name is Ada. Reply with my name.` elicited `My name is Qwen.`,
  and the follow-up `What is my name?` elicited `Your name is Qwen.`. The follow-up
  matched a separate direct API request with the same history. This establishes
  client agreement; it does not establish factual correctness or independently
  compare this case with direct Transformers. Model quality remains a separate
  concern, as documented in the previous Qwen milestone.
- Added [ANDROID_CLIENT.md](ANDROID_CLIENT.md), linked from README, with Android
  Studio/build steps, emulator networking, USB reverse and trusted-Wi-Fi phone
  instructions, privacy/state behavior, tests, and limits. Added the opt-in
  `scripts/verify_android_client.py` smoke for a dedicated idle server/emulator.
- Stopped the temporary loopback Qwen server, no-save emulator, and Gradle daemon
  after verification. Preserved the existing untracked `error.log`; model weights,
  local SDK/Gradle caches, APKs, and experiment screenshots are not committed.

Physical phones, Android versions other than API 35, process-death/background
durability, release signing, HTTPS hosting/authentication, app-store distribution,
and on-device inference were not verified or implemented. The next engine
performance milestone remains optional real tensor batching, compared against
each model's unbatched baseline while preserving cancellation and memory safety.

## 2026-11-24 — Friendlier Android chat interface

- Started from merged Android-client main (`bfc1d4b`). Replaced the technical
  form with labelled message bubbles, a bottom message bar, a single Send/Stop
  control, a welcome screen, and example prompts that fill the draft without
  submitting it. Added rounded controls, consistent colors/spacing, and system
  light/dark resources. User messages and replies have separate, selectable
  views rather than being parsed out of a combined transcript.
- Moved the server address and reply-length controls into Settings. Short=64
  tokens preserves the previous default, Medium=192, and Long=512; Advanced
  retains exact 1–512 limits. Save validates inputs; Cancel discards edits.
  Connection status uses simple wording, with raw server/model/error details
  available on tap. Limit, failed, and stopped replies have plain-language notes.
- Added display-only `ChatTurn` state; accepted conversation history still uses
  the same `Conversation` logic. Rotation/theme changes retain turns, drafts,
  saved settings, and reading position. A reader already at the bottom follows
  new text; scrolling back does not force a jump on each token. Settings/detail
  dialogs are dismissed on Activity destruction. Settings and New chat remain
  disabled during generation; Stop retains existing cancellation semantics.
- No changes to Python runtime/inference, model files, generation settings,
  scheduler, KV ownership, endpoints, `RuntimeClient.kt`, `ChatProtocol.kt`, or
  dependency versions. No downloads or new permissions were added. Ignored the
  user's local Android Studio `.idea/` directory without deleting it.
- Android debug and unsigned release builds passed. All **26 Android JVM tests**
  and **444 Python tests** passed. Android debug lint has **zero errors and three
  warnings** (two newer dependency versions and backup-rule guidance); release
  vital lint passed. Navigation-bar theme flags are qualified for API 27+ while
  retaining API 26 support in the manifest; only API 35 was exercised on a device.
- Extended the opt-in emulator smoke for the new controls. The API 35/Qwen run
  checked hidden technical fields on the welcome screen, model discovery,
  streamed history agreement with a direct JSON request, noncollapsed bubble
  widths, portrait/landscape retained history, dark mode, font scale 1.3, Long
  reply selection, two simultaneous clients, Stop, zero final request/KV state,
  New chat, offline errors, and reconnect. Visually inspected light/dark,
  landscape, larger-text, and Settings screenshots. The smoke restores previous
  rotation, theme, and font-scale settings.
- Final-APK Settings checks confirmed zero is rejected, correcting it to 192
  saves and selects Medium, Cancel discards an unsaved Long choice, and Short
  can be restored. Validation errors clear while editing. The full UI smoke
  preceded that final error-feedback adjustment; targeted Settings checks and
  the Android build/test/lint checks passed afterward. Recorded both scopes.
- Recorded the UI run separately in `android/verification/polish-api35.json` and
  a welcome-screen preview in `android/verification/polish-welcome.png`. Original
  Android verification and engine benchmark records remain unchanged. Updated
  README and [ANDROID_CLIENT.md](ANDROID_CLIENT.md) for the new flow.
- Stopped the temporary Qwen server, no-save emulator, and task Gradle daemon
  after verification. Preserved the user's local IDE files, models, and
  untracked `error.log`.

This phase improves presentation and usability, not model intelligence or
inference performance. Physical phones, other Android releases, very large font
scales, localization, and persistent conversation storage remain outside the
verified scope. Optional tensor batching remains the next engine milestone.

## 2026-11-25 — Optional real CPU tensor batching

- Started from merged Android-polish main (`2195e63`). Added an optional ordered
  `execute_batch()` executor capability. The continuous scheduler retains its
  existing planner, admission, token budgets, fairness, result handling, and
  release barrier. Executors without the hook continue to use individual calls.
- Added `LLM_TENSOR_BATCHING=1` to the local factory; omitted/`0` keeps the
  original path. Invalid flag values fail startup. Direct Python loaders accept
  `tensor_batching=True`. Supported targets are full-attention Llama/Qwen2;
  incompatible architectures and sliding-attention configurations fail explicitly.
  Maximum active requests stays two in the local factory.
- Compatible prefill and decode rows now use real multi-row PyTorch forwards on
  the existing serial model worker. Different cache/input lengths use temporary
  padding, combined attention masks, and logical position IDs. Split caches remove
  padding and own independent storage; no peer's storage survives through a row
  view. Singletons use the original forward. EOS/output-cap rows need no extra
  forward, and newly admitted rows can join partly cached work.
- Worker ownership lasts until the entire operation settles, including repeated
  shutdown cancellation. Waiting work can still be cancelled immediately. Invalid
  rows are isolated; a failed shared forward fails its participating phase group
  and leaves cleanup/recovery available. Returned exception frames are detached
  so failed batches cannot retain tensors through their traceback/log records.
- Added aggregate attempted-forward counters to executor health, including
  multi-row call count and maximum observed batch size. Logical token capacity
  and owned-cache bytes remain separate from temporary padding/copy memory and
  process RSS. API routes, chat payloads, model aliases, clients, model weights,
  greedy decoding, two Torch threads, CPU float32/eager attention, and dependency
  versions are unchanged. No download or installation was needed.
- **485 Python tests passed**, including 41 new parameterized cases. Tests cover
  both model architectures, ragged prefill/decode and independent references,
  genuine multi-row decode, both policies and budgets including one, late/new
  rows, EOS/caps, independent dense storage, weak-reference collection after
  failure, recovery, active/waiting cancellation, repeated shutdown while a
  shared forward is gated, malformed hook results, and strict opt-in configuration.
- Added a reusable real-model verifier and separate decode diagnostic. The final
  primary run used the existing pinned SmolLM2-135M and Qwen2.5-0.5B checkpoints;
  10/11 previously recorded model-file hashes respectively matched unchanged.
  Twenty native HTTP responses matched independent Transformers token IDs/text,
  and four multi-turn JSON responses matched reference text and usage.
- Recorded **96 measured completions in 24 runs**, all with verified 96-token
  outputs (9,216 measured output tokens): two models × off/on × concurrency 1/2
  × three repetitions × four requests. Fresh loopback servers, alternating mode
  order, excluded preflight/warmup/correctness/lifecycle work, and no concurrent
  project tests/profiling in the published run. Source hashes identify the tested
  working tree; earlier exploratory trials remain ignored and are not primary data.
- Two-client median throughput was **68.99→45.83 tokens/s for SmolLM2 (-33.6%)**
  and **26.34→20.58 for Qwen (-21.9%)**. Single-client throughput was roughly
  unchanged. Qwen's first-content p50 improved from about 416 to 378 ms while
  total throughput fell; SmolLM2's increased from about 125 to 146 ms. This is
  a CPU tradeoff in this implementation/workload, not a general batching/GPU or
  external-engine ranking. The new path remains experimental and off by default.
- A separate 24-round fixed-pair diagnostic, after four warmup rounds, found
  increased time inside the batched `model.forward` as the larger contributor,
  with additional surrounding executor overhead. SmolLM2 total pair time was
  29.47→48.89 ms (model calls 28.91→45.55); Qwen was 72.71→87.21 ms (model calls
  72.06→85.04). This does not identify a specific operator/backend cause. The
  timing wrapper is removed before model unload to avoid a closure reference cycle.
- Eight real HTTP paired active-cancel/disconnect scenarios left the peer
  completing successfully. Four queued disconnect checks removed the waiter
  while both active slots remained occupied. All correctness/timing/lifecycle
  cases settled to zero active/queued requests, reserved/used logical tokens,
  and owned KV bytes. Post-run RSS samples were 0.86–1.05 GiB (SmolLM2) and
  1.98–2.28 GiB (Qwen); these are neither peaks nor physical memory guarantees.
- Added [TENSOR_BATCHING.md](TENSOR_BATCHING.md), updated README/local-model
  instructions, and recorded primary data, source/model hashes, profile samples,
  and interpretation in [benchmarks/tensor-batching](benchmarks/tensor-batching/README.md).
  Verified all 12 published server logs end in graceful shutdown. Preserved the
  user's existing untracked `error.log` and all earlier benchmark datasets.

Real tensor batching is now available as a correct experimental path for the
tested cases. Current CPU evidence favors the unbatched default. Next useful
engine work is measured cache-layout/CPU-backend optimization; many-client,
long-context, GPU/MPS, and repetition/answer-quality work remain separate phases.

## 2026-11-26 — CPU operator profiles and optional SDPA attention

- Started from merged tensor-batching main (`1aa0482`). Profiled real CPU operators
  inside the serial model worker, recording shapes for four decode rounds after
  four warmup rounds. Instrumented profiles are kept separate from timing data.
  The largest operators were `aten::mm` and, for Qwen, `aten::addmm`, with shapes
  corresponding to MLP projections and the vocabulary output head.
- Batched matrix entries had higher cumulative self CPU times despite fewer
  calls. For the gate/up projection entry, SmolLM2 was 27.21→38.91 ms and Qwen
  102.23→133.96 ms across the profiled pair rounds. These locate an operator
  family, not a proven BLAS/backend cause or an end-user latency measurement.
  Shape-based module attribution is inferred from model dimensions; no operator
  call stacks or hardware-fault diagnosis was collected.
- Ran 72 unprofiled setting/repetition samples: eager/SDPA × one/two/four Torch
  threads × batching off/on × three repetitions × two existing models. Each
  fixed-pair sample measured 16 decode rounds after four warmup rounds; setting
  order reversed between repetitions. All generated-token fingerprints matched
  baseline. Thread-only effects were mixed; no thread-count option/default change
  was added. The small screen favored a standard SDPA experiment.
- Added `LLM_ATTENTION_IMPLEMENTATION=eager|sdpa` and the corresponding loader
  keyword. Default remains eager; tensor batching remains off, independent of
  attention choice. Invalid options fail before model loading. Unexpected
  Transformers-level fallback fails startup and closes the worker. Health reports
  the actual loaded attention implementation. PyTorch still selects an available
  SDPA kernel for the input/device; the flag does not force a GPU/Flash backend.
- Production changes are confined to loader/configuration/health. Greedy token
  selection, weights, CPU float32, two Torch threads, cache packing/splitting,
  scheduling, worker barriers, API payloads/model aliases, browser, and Android
  are unchanged. The existing tensor-batching verifier now explicitly pins eager
  attention so exported user flags cannot change its original comparison policy.
- **510 Python tests passed**, including 25 additional cases. Coverage includes
  valid/invalid/default attention settings, fallback failure/worker cleanup,
  SDPA cached/ragged generation against independent eager references for both
  architectures, both policies and batching modes, and gated cancellation/
  repeated shutdown under eager and SDPA. No dependency installation or model
  download occurred; all 10/11 SmolLM2/Qwen file hashes match the previous phase.
- Recorded **144 measured completions across 36 HTTP runs**, all with verified
  96-token outputs (13,824 measured tokens). Both models and both attention
  implementations use unbatched concurrency 1/2 and batched concurrency 2,
  three repetitions, four requests per run, fresh processes, and reversed setting
  order between repetitions. Loading, references, correctness/lifecycle checks,
  one preflight and one warmup per case are excluded. No concurrent project
  profiling/tests ran during HTTP measurements; host load/thermals remain uncontrolled.
- Unbatched medians improved with SDPA: SmolLM2 **68.75→77.26 tokens/s at c1
  (+12.4%)** and **68.66→77.77 at c2 (+13.3%)**; Qwen **26.41→27.88 at c1
  (+5.5%)** and **26.22→28.01 at c2 (+6.8%)**. These are one checked counting
  workload's results, not general hardware/model rankings or answer-quality gains.
- Batched HTTP results did not reproduce the small probe's gain: SmolLM2
  **45.70→42.60 tokens/s (-6.8%)** and Qwen **21.19→21.06 (-0.6%)**. The
  difference between a fixed short pair and longer real arrivals/growing caches
  is documented; its precise contribution was not isolated. SDPA is retained as
  an explicit useful unbatched option, not presented as fixing the batching
  regression. The unmodified eager/unbatched path remains the normal default.
- Forty native HTTP responses matched direct eager Transformers token IDs/text;
  eight multi-turn JSON responses matched reference text/usage. SDPA additionally
  passed eight paired active cancel/disconnect scenarios with surviving peers,
  and four queued disconnect checks while both active slots stayed occupied.
  All settled checks ended with zero active/queued requests, reserved/used logical
  tokens, and owned KV bytes. Post-run RSS samples ranged 0.78–0.98 GiB for
  SmolLM2 and 2.00–2.36 GiB for Qwen; these are not peaks or physical memory caps.
- Added [CPU_TUNING.md](CPU_TUNING.md), updated README/local-model/tensor-batching
  guides, and kept the operator screen, primary HTTP data, source/model hashes,
  and interpretation in [benchmarks/cpu-attention](benchmarks/cpu-attention/README.md).
  Verified all 24 primary server logs end in graceful shutdown. Existing benchmark
  data, model files, local IDE settings, and the user's untracked `error.log` are
  preserved. No test server is left running.

The phase identifies concrete matrix-operator costs and provides an optional
measured unbatched improvement. The main CPU batching slowdown remains open;
matrix/projection-kernel and cache-layout investigation is still future work.
Broader prompt/latency/memory testing is required before changing defaults.

## 2026-11-27 — Experimental rowwise CPU projections

- Started from merged CPU-tuning main (`f120a26`). Investigated whether the
  expensive two-row projection shapes can be calculated more efficiently as
  two single-row Linear calls while retaining shared attention/KV/model forwards.
  An initial short local probe favored this approach for both existing models;
  the separate HTTP matrix below is the evidence for user-visible throughput.
- Added opt-in `LLM_ROWWISE_DECODE=1`, requiring `LLM_TENSOR_BATCHING=1`, and the
  corresponding `rowwise_decode=True` loader keyword. Normal defaults stay eager,
  unbatched, rowwise disabled, CPU float32, and two Torch threads. Invalid settings
  fail before loading. The ordinary verifier explicitly pins the new flag off
  unless requested so an exported environment flag cannot contaminate baselines.
- A local Linear subclass shares the exact existing Parameter objects/names and
  uses meta initialization to avoid duplicate weight allocation. It specializes
  only evaluation/autograd-disabled CPU float32 inputs of shape `[2,1,hidden]`.
  Single-client, larger-batch, multi-token, other dtype/device, and training/grad
  inputs use ordinary calculations. One-token prefill pairs can also match;
  the option is shape-based rather than a distinct scheduler phase. No global
  Torch monkeypatch or bound-model closure is installed.
- Attention, RoPE positions/masks, cache pack/split, compact per-request tensor
  ownership, scheduler/admission logic, worker cancellation barriers, and API/
  browser/Android behavior are unchanged. Health reports the chosen option and
  cumulative specialized Linear calls, separately from genuine batched forwards.
  Shutdown clears the model and projection references, preserving numeric counts.
- Added independent eager-reference agreement for both architectures/attention
  implementations and parameter/storage/name/fallback/unload tests. Existing
  batching tests now also run with rowwise enabled: both policies and multiple
  budgets, ragged/newly joining/finished rows, independent cache storage, error
  cleanup/recovery, and cancellation/repeated shutdown. The rowwise cancellation
  variant gates a shared single-token decode specifically.
- Added `scripts/verify_rowwise_decode.py` for fresh-process HTTP comparisons and
  `scripts/profile_rowwise_decode.py` for a separate fixed-pair timing/operator
  diagnostic. The HTTP matrix covers both models and attention choices, unbatched
  and rowwise concurrency 1/2, and ordinary tensor batching concurrency 2, with
  reversed setting order across three repetitions. Loading, correctness/lifecycle,
  one preflight and one warmup per timing case are excluded. Profiling/tests are
  kept separate from HTTP timing; host load/thermals remain uncontrolled.

- Final regression suite: **570 Python tests passed**, 60 additional cases. Native
  syntax checks and staged whitespace checks passed. All runtime/verifier source
  fingerprints match the measured code. No model or dependency download occurred;
  all 10/11 SmolLM2/Qwen model-file hashes match the preceding phase.
- Completed **240 measured requests across 60 HTTP runs**, generating 23,040
  output tokens. At concurrency two, eager unbatched/ordinary-batch/rowwise medians
  were **69.16/46.45/68.30 tokens/s** for SmolLM2 and **27.03/21.71/29.22** for
  Qwen. SDPA medians were **70.88/45.23/72.15** and **28.42/20.79/29.50**.
  Rowwise improves on ordinary batching by 35–60%, but compared with unbatched
  execution SmolLM2 is approximately tied (-1.2% eager, +1.8% SDPA), and Qwen
  gains 8.1% eager / 3.8% SDPA. Defaults stay unchanged; these bounded CPU results
  are not a general many-client, long-context, or model-quality claim.
- Single-client medians were also checked: SmolLM2 eager 66.40→64.31 and SDPA
  72.53→73.96; Qwen eager 26.81→26.46 and SDPA 28.43→28.37 tokens/s. No rowwise
  projection calls occur at concurrency one. Wrapper fallback overhead and
  uncontrolled host variation remain part of that comparison.
- Separate diagnostics recorded **36 unprofiled fixed-pair samples and 12
  four-round operator profiles**. All corresponding generated-token fingerprints
  match across settings. Eager model-call wall time falls 35.38→19.69 ms for
  SmolLM2 and 83.78→61.19 ms for Qwen (ordinary batch→rowwise). Surrounding work
  remains roughly 2.6–2.7 ms and 1.7–1.8 ms respectively; it includes packing,
  splitting, token decoding and assembly, so it does not isolate cache copies.
  Gate/up `aten::mm` self CPU sums change 41.19→16.65 ms (SmolLM2) and
  129.66→86.84 ms (Qwen), with one-row instead of two-row inputs. This establishes
  a useful call-shape change, not the identity/cause of an internal BLAS kernel.
  Short-pair gains do not fully transfer to HTTP; separate context/arrival effects
  were not isolated. No cache-layout change is made.
- All 12 model/attention/variant configurations passed reference checks: **60
  native exact token-ID/text matches and 12 multi-turn JSON text/usage matches**.
  The rowwise candidate passed eight paired explicit-cancel/disconnect scenarios
  with a surviving peer, and four queued disconnects with both active slots busy.
  All settled correctness/timing/lifecycle states end with zero active/queued
  requests, reserved/used logical tokens, and owned KV bytes. Post-run RSS samples
  were 0.64–1.01 GiB for SmolLM2 and 1.96–2.30 GiB for Qwen, not peak bounds.
- Added [ROWWISE_DECODE.md](ROWWISE_DECODE.md), updated local-model/attention/
  batching guides and roadmap, and recorded source/model hashes, raw HTTP runs,
  references/lifecycle checks, operator profiles, interpretation, and final
  verification in [benchmarks/rowwise-decode](benchmarks/rowwise-decode/README.md).
  All 36 temporary HTTP servers shut down gracefully; no test server remains.
  Earlier benchmark data, models, client/IDE files, and the user's untracked
  `error.log` are preserved.

This phase substantially reduces the ordinary two-client batching penalty and
provides a modest Qwen gain over the original unbatched executor. The next useful
performance work is broader prompt/context/arrival testing and isolated cache-copy
measurement before cache-layout changes or any default promotion. GPU/MPS and
quantization would be separate backend milestones, with their own references and
memory/cancellation verification.

## 2026-12-03 — Varied chat workload comparison

- Started from merged rowwise-projection main (`abfc8c3`). Added a reproducible
  measurement harness for varied chat without changing inference, admission,
  scheduling, API payloads, clients, model weights, or defaults.
- Compared unbatched, ordinary-batched, and rowwise-batched modes while holding
  SDPA attention, CPU float32 and two Torch threads constant. Eager remains the
  normal startup default and is not part of this new comparison. Both existing
  pinned SmolLM2-135M-Instruct and Qwen2.5-0.5B-Instruct checkpoints are reused.
- Eight inputs form four two-request workloads: brief factual/arithmetic,
  coding/explanation, longer scripted project histories, and a longer explanation
  with a shorter question submitted after streaming begins. The longer histories
  have eight scripted user/assistant pairs plus a final question; they are supplied
  message histories, not generated conversations or persistent cross-turn KV reuse.
- Staggered runs require nonempty first content and a health check proving the
  first request is still active before the second submission. They record the
  event-based offset and observed runtime counters, instead of assuming that a
  fixed sleep produced overlap. HTTP clients, gate/observer/request tasks, and
  owned server processes are closed on errors/cancellation.
- Reused the strict HTTP benchmark parser through a small complete-SSE-frame relay
  that supplies full messages, captures text, and observes first content. Measures
  actual completion tokens, pair elapsed time/throughput, per-case first-content
  and completion latency, 100ms sampled logical/owned-KV counters, and RSS outside
  timing. Polling/relay overhead is included uniformly; sampled memory is not a
  physical peak. Direct `.generate()` references use the same SDPA checkpoint,
  template, greedy settings and caps; text/usage/finish mismatches are retained
  and flag affected groups rather than being silently excluded.
- Three repetitions rotate mode order; workload order reverses on alternate
  repetitions. Fresh server per model/repetition/mode. Reference generation,
  loading, one single-request preflight and one warmup per server, final cleanup,
  and RSS reads are excluded from timed pairs. No model tests or profiler runs
  overlap timing. Host load/thermals remain uncontrolled, and small short-request
  differences are not statistical guarantees.

- Completed **72 timed pairs / 144 measured HTTP completions**, generating
  **5,616 output tokens**, across 18 fresh primary servers. All 144 replies match
  direct SDPA reference text, usage and finish reason; all 36 excluded preflight/
  warmup replies also match. The chat API does not expose token IDs, so this is
  not claimed as an HTTP token-ID comparison. All 18 staggered pairs observed two
  active requests after proving the first was streaming/active before late submit.
- Rowwise versus unbatched median throughput varies by workload. For SmolLM2,
  brief/mixed/history/staggered changes are **+31.8% / -0.1% / -29.6% / -3.0%**.
  For Qwen they are **+30.0% / +4.1% / -6.3% / +1.9%**. Rowwise beats ordinary
  batching in all eight model/workload medians, but is not consistently faster
  than unbatched. Short-pair variation is substantial, and one Qwen rowwise brief
  repetition never uses a specialized projection. All 24 batch and 24 rowwise
  pairs use real shared forwards, but only 23/24 rowwise pairs use specialized
  Linear calls. Brief gains cannot all be attributed to rowwise projection math.
- Histories have 674/690 prompt tokens for SmolLM2 and 665/665 for Qwen. Larger
  histories cost time both before and after visible content. SmolLM2 History A
  first-content/completion medians are 1.66/2.53 s unbatched versus 1.83/3.60 s
  rowwise. The regression is not established to be only prefill: growing-context
  attention, cache pack/split, prefill math, and other overhead need separation.
  Qwen mixed throughput improves 26.34→27.42 tokens/s; its staggered gain is
  smaller, 26.90→27.42. These fixtures do not establish a global best mode.
- Median pair-maximum observed KV bytes rise from roughly 4.5 MiB on brief input
  to 62.5 MiB with histories for SmolLM2, and 2.0→31.9 MiB for Qwen. Modes have
  similar owned storage for equal inputs/outputs. All 72 pairs settle to zero
  active/queued requests, logical reserved/used tokens, and owned KV bytes.
  Post-run RSS samples are 0.64–1.30 GiB and 2.01–2.53 GiB respectively, not peaks
  or physical memory caps. Zero owned KV does not imply RSS returns to startup.
- **582 Python tests passed**, including 12 new harness cases: valid history
  inputs, full message forwarding, fragmented Unicode SSE, strict parser failures,
  empty-role gating, observed/failed staggered arrivals, cancelled-pair cleanup,
  reference mismatch fields, and per-case summary fidelity. Syntax/whitespace
  checks passed. All measured source hashes match; runtime source files remain
  unchanged from merged main. All 10/11 checkpoint-file hashes match the prior
  milestone. No model/dependency download or Android build was needed.
- Added [CHAT_WORKLOADS.md](CHAT_WORKLOADS.md), the runner and harness tests,
  updated README/rowwise guidance, and recorded raw outputs/latencies, arrival
  proofs, memory observations, hashes, manifests, server logs and verification in
  [benchmarks/chat-workloads](benchmarks/chat-workloads/README.md). All 18 primary
  servers and the separate smoke check's three servers shut down gracefully.
  Earlier benchmark data, models, client/IDE files, and untracked `error.log`
  are preserved. No temporary server is left running.

Keep the existing defaults. The next focused investigation should separately
measure history prefill, growing-context decode and cache pack/split before
choosing a cache-layout change or phase-dependent batching policy. Individual
prefill plus shared decode is a candidate, not an implemented or proven faster
policy. This study tests integration/performance on small scripted fixtures;
factual accuracy, generated-code quality, many-client traffic and other backends
remain separate questions.

## 2026-12-04 — History processing and cache-copy diagnostics

- Started from merged varied-chat main (`0ef58a4`). Added offline diagnostics,
  controls, storage checks and documentation without changing inference source,
  scheduler behavior, models, API/clients, or eager/unbatched startup defaults.
- Uses the previous coding/explanation and scripted-history inputs with equal
  16-token output caps, real round-robin budget-32 planning, SDPA, CPU float32,
  two Torch threads, and both existing checkpoints. Two requests are available
  together in one worker; this is not HTTP timing or async-dispatch/admission work.
- Completed **36 instrumented pairs plus 36 uninstrumented controls** across
  three modes, two contexts, two models and three repetitions. Modes rotate;
  context/control order alternates. Each loaded mode gets an excluded short-pair
  warmup. All **144 sequence executions / 2,304 emitted tokens** match independent
  direct greedy token IDs. All measured pairs finish with zero active sequences
  and owned KV bytes. The direct loop makes no logical admission reservations.
- Temporarily wraps actual model/batch-forward boundaries to attribute model,
  pre-model pack, post-model unpack and remaining executor time by actual request
  phase. Captures outer Python pad/cat calls, including cache conversion outside
  the model. Operation times are subsets of pack/unpack; model-internal KV updates
  remain in model time. Hooks collect only on the owning worker and restore
  originals/preexisting overrides in `finally`, including injected failures.
- Instrumented and control medians differ: probe/control ratios across groups
  range 0.929–1.133, with broader individual paired variation. These diagnostics
  expose costs, not a serving-speed improvement or a fixed overhead correction.
  Host load/thermals are uncontrolled. Separately aggregated medians need not sum.
- History prefill already has only **one shared call** out of 43 SmolLM2 or 42
  Qwen instrumented batch/rowwise prefill calls. Most chunks consume the budget
  individually. A blanket individual-prefill policy is not established as the
  main remedy for this fixture.
- Rowwise outer decode pack+unpack grows **41→287 ms** for short→history SmolLM2
  and **30→166 ms** for Qwen. Captured history decode pad/cat times are roughly
  237 ms and 132 ms respectively. Model decode remains another contributor:
  rowwise versus unbatched history totals are 471 vs 410 ms (SmolLM2) and
  1,106 vs 1,065 ms (Qwen). The probe does not isolate attention from projections.
- Summed outer decode tensor-result sizes grow **0.348→4.469 GiB** for SmolLM2
  and **0.192→2.156 GiB** for Qwen. These sum repeated/intermediate outputs over
  many calls, not simultaneously resident memory, allocator peaks or measured
  hardware traffic. Inputs are 51/47 vs 674/690 tokens for SmolLM2 and 49/47 vs
  665/665 for Qwen; all measured outputs hit the same 16-token cap.
- Inspected the installed Transformers 4.57.6 cache implementation and recorded
  a separate tiny storage check on Torch 2.14.1. Zero-width padding returns distinct
  storage with equal values. Legacy cache import also returns separate key/value
  storage, making two cats with input sizes `[0,16]` in the one-layer check.
  Our cache imports therefore add materialization after assembly/splitting; this
  finding is specific to the installed code, not a general library diagnosis.
- **591 Python tests passed**, including nine new probe cases: both architectures
  and all modes, independent IDs, span/operation consistency, exact restoration
  of preexisting overrides on failure, cross-thread/model-internal exclusions,
  and equal output-cap inputs. Syntax/whitespace/source checks passed. Runtime
  source is unchanged from merged main; all 10/11 checkpoint hashes match the
  prior study. No model/dependency download, Android build or HTTP server launch.
- Added [HISTORY_COSTS.md](HISTORY_COSTS.md), profiling/storage-check scripts and
  probe tests; updated the roadmap/chat-workload guide; recorded full inputs,
  controls, operation counts/bytes/times, phase summaries, direct references,
  allocation observations, hashes and verification in
  [benchmarks/history-costs](benchmarks/history-costs/README.md). Earlier datasets,
  models, client/IDE files and untracked `error.log` are preserved.

The next measured implementation target is copy-aware cache construction: skip
zero-width padding copies and avoid re-import materialization when tensors are
already owned. Keep compact independent per-request storage and the shared-forward
cancellation barrier; do not retain views into another row's batched allocation.
That change still needs reference/storage/lifecycle tests and a repeated HTTP chat
comparison before any speed claim or default promotion. No such optimization is
implemented in this diagnostic phase.
