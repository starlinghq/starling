# Soak tool

The soak checks load/unload, concurrent requests, cancellation and repeated outputs, with memory sampling. Run a CUDA build with `--cuda`; provide the locked model assets and native libraries described in `tools/cuda-qualification-local.sh`. Short runs screen for failures; the qualification protocol requires a full hour.

`--seed` determines cancellation delays by cycle and request index, before workers start. Reports record the schedule version (`seed-cycle-v1`), seed, runtime and the first 512 deadline requests with their delay and outcome. Worker assignment cannot change those delays. Thread scheduling and the exact instant of cancellation remain nondeterministic. Earlier reports used process-random `HashCode.Combine` and worker-dependent random sequences, so their seed cannot reconstruct their delays.

Wrong-output decisions and the existing `1e-4` repeatability bound are unchanged. The raw JSON now also retains `wrong_output_details`: up to ten copies of actual/reference outputs, each capped at 4,096 float values and 4,096 text characters. Original lengths and value truncation are recorded. The largest differing value and its index are retained even beyond that prefix. Nonfinite values are strings (`NaN`, `Infinity`, `-Infinity`) so a numerical failure cannot prevent the JSON report from being written. Green runs retain no output vectors.

Checkpoints and `reanalyze` preserve these details. Capture limits bound diagnostic memory independently of soak duration; exceeding them does not suppress any mismatch count or change the verdict.

These diagnostics support investigation of [#364](https://github.com/starlinghq/starling/issues/364). They do not repair or qualify the CUDA image profile.
