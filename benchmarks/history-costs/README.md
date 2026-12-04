# History processing and cache-copy investigation

The [previous HTTP study](../chat-workloads/README.md) found that rowwise batching
still lost to unbatched execution with longer supplied histories. This phase
separates executor costs and verifies a cache-conversion allocation detail. It
changes diagnostics/documentation only; no production inference code or defaults.

## Scope and method

See [HISTORY_COSTS.md](../../HISTORY_COSTS.md) for commands and precise span
boundaries. [Raw data](raw/manifest.json) records all inputs, versions, hashes,
per-step timings, operation counts, token IDs, and phase summaries.

Both existing checkpoints run on the same Apple M3 / 16 GB Mac with CPU float32,
two Torch threads, SDPA, and the real round-robin budget-32 planner. Coding and
explanation prompts are the short context; scripted history prompts are the longer
context. Both use 16 output tokens per request. The actual inputs are inherited
from the preceding study; this is a bounded diagnostic, not a new traffic sample.

Three repetitions rotate unbatched/ordinary-batched/rowwise modes and alternate
context/control order. Each loaded mode gets an excluded short-pair warmup.
There are **36 instrumented pairs and 36 uninstrumented controls**, with two
requests per pair. These are not HTTP completions or throughput measurements.
Model loading, direct reference generation, and warmup are excluded.

The probe temporarily wraps executor/model boundaries and Python cat/pad calls
in one offline worker, restoring originals in `finally`. Collection is restricted
to the worker thread outside the model call. Model-internal attention, KV growth,
and copies remain inside model time. Outer-operation times include descendants
such as cache import and are subsets of pack/unpack wall spans. Sum tensor-output
bytes count repeated/intermediate output sizes, not live RAM or hardware traffic.

## Uninstrumented controls and overhead

Median summed executor wall time per pair, milliseconds. The ratio is the
ratio of medians, not a pure overhead estimate. Individual paired ratios also
reflect host/run-order variation.

| Model | Context | Mode | Control ms | Probe ms | Probe/control | Paired ratio range |
| --- | --- | --- | ---: | ---: | ---: | --- |
| SmolLM2 | short | single | 562 | 565 | 1.005 | 1.002–1.107 |
| SmolLM2 | history | single | 2530 | 2350 | 0.929 | 0.866–0.992 |
| SmolLM2 | short | batch | 773 | 764 | 0.988 | 0.951–1.097 |
| SmolLM2 | history | batch | 2723 | 2939 | 1.079 | 0.783–1.246 |
| SmolLM2 | short | rowwise | 507 | 523 | 1.032 | 0.990–1.032 |
| SmolLM2 | history | rowwise | 2707 | 3067 | 1.133 | 0.778–1.184 |
| Qwen | short | single | 1391 | 1383 | 0.994 | 0.901–1.001 |
| Qwen | history | single | 5388 | 5649 | 1.048 | 0.995–1.048 |
| Qwen | short | batch | 1679 | 1674 | 0.997 | 0.997–1.019 |
| Qwen | history | batch | 6334 | 6775 | 1.070 | 1.012–1.185 |
| Qwen | short | rowwise | 1296 | 1289 | 0.995 | 0.995–1.019 |
| Qwen | history | rowwise | 5742 | 5779 | 1.006 | 0.896–1.104 |

Instrumentation is not negligible in every group. The median ratio reaches
1.133 for SmolLM2 rowwise/history; one group’s probe median is below its control
median. The paired ranges show substantial variation, so do not equate every
difference with hook overhead or subtract a fixed correction.

Hooks and metadata can perturb timings, and host load/thermals are uncontrolled.
Do not treat absolute instrumented spans as serving latency or apply a measured
percentage directly to the previous HTTP results. Per-column medians are separately
aggregated and need not sum exactly. The direct worker loop excludes HTTP,
async-worker dispatch and admission; both requests are available at the outset.

## Phase breakdown

Instrumented phase totals, median milliseconds per two-request pair:

| Model | Context | Mode | Prefill model | Prefill pack+unpack | Decode model | Decode pack+unpack |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| SmolLM2 | short | single | 203.9 | 0.0 | 358.3 | 0.0 |
| SmolLM2 | history | single | 1931.0 | 0.0 | 410.3 | 0.0 |
| SmolLM2 | short | batch | 140.0 | 2.6 | 584.1 | 38.6 |
| SmolLM2 | history | batch | 2005.2 | 23.1 | 681.0 | 281.2 |
| SmolLM2 | short | rowwise | 177.9 | 2.6 | 301.4 | 40.7 |
| SmolLM2 | history | rowwise | 2153.1 | 25.7 | 471.0 | 287.5 |
| Qwen | short | single | 380.5 | 0.0 | 996.3 | 0.0 |
| Qwen | history | single | 4596.2 | 0.0 | 1064.9 | 0.0 |
| Qwen | short | batch | 313.9 | 2.5 | 1348.9 | 27.3 |
| Qwen | history | batch | 5017.5 | 26.0 | 1557.4 | 171.1 |
| Qwen | short | rowwise | 307.4 | 2.4 | 947.9 | 30.0 |
| Qwen | history | rowwise | 4471.5 | 22.5 | 1105.9 | 165.8 |

Most history prefill model calls are **already individual**: the instrumented
batch/rowwise history runs have only **one shared prefill call** out of 43
SmolLM2 calls or 42 Qwen calls. Most prefill chunks consume the budget alone.
A blanket “make prefill individual” policy would therefore change relatively few
calls in this fixture; it is not demonstrated as the main next improvement.

With rowwise enabled, outer decode pack+unpack grows from roughly **41→287 ms**
for SmolLM2 short→history and **30→166 ms** for Qwen. Long-context rowwise model
decode itself is also slower than the corresponding unbatched model total
(471 vs 410 ms SmolLM2, 1,106 vs 1,065 ms Qwen). Copying is a concrete cost,
not a complete explanation of model/attention behavior or the earlier HTTP loss.

Unbatched pack/unpack columns are zero because that path has no outer batched
regions. Its input assembly, argmax/text/cache measurement work is in the remaining
execute time; its model-internal cache updates are inside model time. This is not
a claim that unbatched execution performs no memory allocations or copying.

## Explicit tensor operations and copied result sizes

Instrumented decode-only operation totals (medians across three runs). The
operation time below is **inside** pack+unpack, not additional to it.

| Model | Context | Mode | Outer pad/cat ms | Sum result sizes GiB | Zero-width pad calls |
| --- | --- | --- | ---: | ---: | ---: |
| SmolLM2 | short | batch | 22.9 | 0.348 | 840 |
| SmolLM2 | history | batch | 232.3 | 4.469 | 900 |
| SmolLM2 | short | rowwise | 23.3 | 0.348 | 840 |
| SmolLM2 | history | rowwise | 236.6 | 4.469 | 900 |
| Qwen | short | batch | 13.5 | 0.192 | 720 |
| Qwen | history | batch | 134.1 | 2.156 | 672 |
| Qwen | short | rowwise | 13.4 | 0.192 | 720 |
| Qwen | history | rowwise | 131.5 | 2.156 | 672 |

The same-sized output sequences cause much larger repeated cache results with
longer histories: about **0.348→4.469 GiB** for SmolLM2 and **0.192→2.156 GiB**
for Qwen. These are sums over many calls, including repeats, **not gigabytes
resident at once**. Histories have 674/690 input tokens for SmolLM2 and 665/665
for Qwen. Short cases have 51/47 and 49/47 respectively.

Padding contributes some of this work even when its width is zero. Concatenation
also occurs when importing assembled/split tensors into DynamicCache, beyond
the explicit concatenations visible in our executor. Counts and sizes are
deterministic for this fixed planner/input/cap; absolute operation timings vary.

## Library allocation observation

The [separate tiny storage check](copy-semantics.json) loads no model and measures
no performance. On the installed libraries it checks zero-width padding and
one-layer legacy-cache conversion, including equality, storage identities and
concatenation input sizes. It records installed function-source hashes.

On installed **Torch 2.14.1 / Transformers 4.57.6**, the tiny check confirms:

- Zero-width padding preserves values but returns different storage.
- Importing one existing key/value layer through `from_legacy_cache()` preserves
  values but allocates new key and value storage.
- That import makes two concatenations, each with input sizes `[0,16]`, producing
  a new 16-element tensor with no storage shared with the nonempty input.

In the installed implementation, legacy import calls each DynamicLayer’s update
method, which initializes empty tensors and concatenates in the supplied data.
Our repeated imports therefore add copies to already assembled/split cache data.
This is a specific avoidable-construction candidate, not a measured optimized
alternative or a guarantee about every future library version.

The relevant primary implementation is
[Transformers 4.57.6 cache utilities](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py#L98-L125)
and [its legacy-import method](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py#L1016-L1033).
This finding concerns the combination of our repeated cache conversion and the
installed library implementation, not a claim that the library is generally slow
or incorrect. Avoid assuming another release has identical allocation behavior.

## Verification and next step

All **72 diagnostic pairs / 144 sequence executions** match independent direct
SDPA greedy **token IDs**, with exactly 16 output tokens each (2,304 tokens across
the measured pairs). All contexts/modes/control passes have zero final active
sequences and owned KV bytes. This direct executor loop does not reserve logical
scheduler capacity and does not test HTTP cancellation/admission/queue cleanup.

The full regression suite passed **591 Python tests**, including nine new probe
cases spanning both architectures/all modes, independent-token agreement, timing
span/operation consistency, restored preexisting overrides on injected failure,
cross-thread/model-internal collection exclusion, and bounded inherited prompts.
All runtime source files remain unchanged from merged main; measured source hashes
match. All 10/11 model-file hashes match the prior phase.

**Prioritize copy-aware cache construction next.** Avoid copying unchanged rows
for zero-width padding and avoid re-import copies when the tensors are already
owned and correctly shaped. Preserve independent compact request storage, masks,
positions, and the shared-forward cancellation barrier. Do not replace split
copies with views that retain another request’s batched storage.

The next implementation must first pass ragged/late/finished-row, token agreement,
storage-identity, error, cancellation and shutdown checks, then repeat the realistic
HTTP matrix. Only that can establish a user-visible gain. No cache-layout
optimization or new batching policy has been implemented here.

No HTTP servers are started in this phase. There is no model/dependency download,
Android build, GPU/MPS experiment, answer-quality improvement, new capacity limit,
or changed serving default. Existing benchmarks/models and untracked `error.log`
are preserved. [Final checks](verification.json) record the completed matrix,
source/model identities, token agreement and cleanup evidence.
