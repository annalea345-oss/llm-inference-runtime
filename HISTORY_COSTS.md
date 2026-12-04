# History processing and KV copy diagnostics

The [varied-chat comparison](CHAT_WORKLOADS.md) found that longer supplied histories
still favored unbatched execution. This phase separates costs in the existing CPU
executor. It adds diagnostics and evidence, not an inference optimization or a
changed default.

## What is measured

Both existing checkpoints use SDPA attention, float32 CPU, two Torch threads, and
the real round-robin planner with a 32-token budget. Two requests arrive together
inside one worker. The inputs are the preceding study's coding/explanation pair
(`short`) and scripted history pair (`history`). Both now have **16-token output
caps** so different answer lengths do not obscure the comparison. Independent
direct Transformers references use the same caps and template.

Three modes are compared: unbatched, ordinary tensor batching, and rowwise tensor
batching. Each model/repetition/mode gets a fresh executor, an excluded short-pair
warmup, then both contexts with a timed uninstrumented control and an instrumented
pass. Three repetitions rotate mode positions and alternate context/pass order.
This yields 36 instrumented pairs and 36 uninstrumented controls. These are worker
experiments, not HTTP throughput, user latency, or asynchronous dispatch timings.
No model profiling/tests run concurrently with the experiment.

The planner can mix prefill and decode in a tick. Model calls are attributed to
the actual request phase, not inferred from input shape. The probe records:

- **Model time:** the full model call, including attention and its internal KV
  updates. This does not isolate attention from matrix projections.
- **Pack wall time:** entry to a batch-forward group until the model call. This
  includes input/mask/position assembly, cache padding, concatenation and imports.
- **Unpack wall time:** model return to the end of that group, including argmax,
  cache splitting/imports and committing request state.
- **Outer tensor operations:** timed Python `pad`/`cat` calls in pack/unpack,
  including calls made by cache conversion outside the model. These times are
  subsets of pack/unpack, not extra categories to add to them.
- **Remaining execute time:** validation, result/text work, cache measurement and
  execution outside those spans. Unbatched input assembly/postprocessing lies
  here, since it has no batched pack/unpack region. Zeros in those unbatched
  columns do not mean the model has no KV allocation or copying internally.

The probe wraps the model and executor methods temporarily, and patches Python
Torch cat/pad only during the offline worker call. Collection is restricted to
that worker thread and excludes calls inside model.forward from the outer-operation
counts. All functions/overrides are restored in `finally`, including failures.
Never install these process-wide diagnostic hooks in a serving process.

## Interpretation boundaries

Uninstrumented controls show end-to-end executor time without the timing hooks.
Probe/control ratios and run variation must accompany the breakdown: hooks and
metadata bookkeeping add work, and host load/thermals are uncontrolled. Absolute
instrumented times are not production latency, and medians of separately
aggregated columns need not sum exactly.

Summed tensor-output bytes count the result sizes of the captured operations,
including intermediate/conversion copies. They are not unique live bytes, RAM
peaks, measured hardware traffic, or allocator retention. Request cleanup still
requires zero active sequences and owned KV bytes after each pair. No token
admission, storage ownership, cancellation barrier, client, or API behavior changes.

See [recorded findings and next optimization target](benchmarks/history-costs/README.md).

## Reproduce

```bash
# Existing checkpoints only; no server or downloads; output directory must be new.
.venv/bin/python -m scripts.profile_history_costs \
  --output .experiments/new-history-costs --repetitions 3

# Separate tiny allocation/storage check, not a timing benchmark.
.venv/bin/python -m scripts.check_cache_copy_semantics \
  --output .experiments/new-cache-copy-semantics.json

# Regression tests after measurements.
.venv/bin/python -m pytest -q
```

The tiny check observes zero-width padding and one-layer legacy cache conversion
in the installed libraries. It reports whether values remain equal and storage is
distinct, plus the conversion's concatenation calls. It does not require future
library versions to preserve today's allocation behavior. The relevant primary
implementation is [Transformers 4.57.6 cache utilities](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/cache_utils.py).

Eager/unbatched startup remains the default. SDPA and rowwise flags remain explicit
options with their existing limits. This phase makes no new serving-speed claim.
