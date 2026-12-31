# BloodRT CPU benchmarks

`src/benchmarks.blood` contains Blood `std.perf.Bencher` benchmarks for MLP session creation, warm MLP inference, and three float32 MatMul sizes. `tools/run_benchmarks.py` runs those benchmarks, measures fresh-process CLI inspection and execution, and writes the raw results JSON. The script uses the pinned development ONNX/NumPy environment only to validate and hash equivalent ONNX descriptors. ONNX Runtime is not used for timing.

## Reproduce

From the repository root, with the pinned Blood toolchain and `blood` on `PATH`:

```sh
blood build bloodrt.main -o /tmp/bloodrt-bench
uv run --python 3.12 --no-project \
  --with-requirements tools/requirements-oracle.txt \
  python tools/run_benchmarks.py /tmp/bloodrt-bench benchmarks/<date>-<platform>.json
```

The direct session sweep uses 9 samples, 100 ms warmup, and 100 ms minimum sample duration. The CLI measurements record one first-process timing, run 3 fresh-process warmups, then record 11 fresh-process samples. CLI samples do not reuse a `Session`; the MLP and MatMul `blood bench` functions measure warm `Session.run` calls.

## Recorded run

Raw output: [`2026-12-31-linux-x86_64.json`](2026-12-31-linux-x86_64.json).

Environment: Blood 0.0.28 (`#de7e0ab5`), Linux WSL2 x86_64, Intel Core Ultra 7 355, 8 logical CPUs. The Blood build used default flags with no explicit mode or optimization option. Runtime kernels are sequential. The built CLI SHA-256 is `e5fbc18a622d37d55136bc1452fb2ea4edf1b694edcacbf4c004ba5cea38e90b`.

| Benchmark | Median ns/iteration | p95 ns/iteration | Peak tracked tensor bytes | MatMul GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| MLP model construction and `Session.new` | 3,084.5 | 3,431.6 | 104 | n/a |
| Warm MLP `Session.run` | 700.0 | 981.3 | 188 | n/a |
| MatMul 8x8x8 | 1,667.0 | 1,842.3 | 768 | 0.614 |
| MatMul 32x64x32 | 224,599.5 | 312,846.0 | 20,480 | 0.584 |
| MatMul 64x128x64 | 1,608,195.8 | 3,842,239.4 | 81,920 | 0.652 |

For the 231-byte `fixtures/m2_linear.onnx` fixture, fresh-process `inspect` was 1,036,957 ns median and 1,335,400 ns p95. Fresh-process `run` was 930,744 ns median and 1,069,325 ns p95. The first process timings were 1,128,050 ns for `inspect` and 1,195,538 ns for `run`. These timings include process startup and JSON handling. “First process” does not guarantee a cold filesystem cache.

## Measurement boundaries

- `Session.peak_live_tensor_bytes` reports the session budget's peak tracked tensor buffers. It includes persistent initializers and tracked run tensors, but not caller-owned output copies, parser metadata, graph-plan vectors, or all process allocations. The raw Blood report also includes process RSS.
- The MatMul GFLOP/s values use `2*M*K*N` operations divided by median `Session.run` time. `bytes_per_iter` is a logical input/initializer/output tensor-byte estimate, not measured memory traffic or memory bandwidth.
- The model hashes for the MLP and MatMul cases are hashes of equivalent deterministic ONNX serializations. The direct Blood benchmarks construct equivalent `ModelInfo` values in memory instead of parsing those serialized files. The raw JSON records descriptors, hashes, shapes, dtype, and the fixture hash.
- CLI `inspect` measures parsing/validation plus JSON serialization for the small fixture. The MLP session-creation benchmark measures Blood `ModelInfo` construction, graph planning, and initializer setup, not protobuf decoding.
- Results are a single local run and are environment-specific. They are measurements, not performance or compatibility guarantees. The pinned ONNX Runtime 1.18.1 CPU oracle is recorded for reproducibility but is not invoked during this benchmark.
