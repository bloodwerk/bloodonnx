# BloodRT v0.1 CPU release candidate report

Date: 2026-12-31
Task: `task-0001` (`bloodrt-cpu`)
Status: M0 through M6 implementation scope completed locally for owner review. No release or hosted CI run was performed.

## Delivered scope

- Native Blood runtime for the audited ONNX IR 7, standard `ai.onnx` domain, opset 13 subset. Unsupported versions, operators, domains, attributes, types, and graph features are rejected.
- Checked float32 and int64 tensors, bounded protobuf and ONNX decoding, deterministic graph planning, and reference CPU kernels for Add, Sub, Mul, Div, MatMul, Gemm, Relu, Sigmoid, Identity, Reshape, Transpose, Constant, and Softmax.
- Reusable sequential sessions with named I/O, typed errors, initializer lifetime management, and run-local tensor cleanup.
- Native `bloodrt --version`, `inspect`, and `run` CLI commands with bounded reads, JSON validation, atomic output-file writing, int64 decimal strings, and finite-float validation.
- Pinned development-only differential, malformed-input, resource-limit, and benchmark tooling. Python and ONNX dependencies are not runtime dependencies.

This is a supported subset and reference implementation. It is not a claim of full ONNX conformance or optimized performance. There is no GPU support or parallel kernel execution.

## Final local validation

All final checks below used the pinned Blood 0.0.28 toolchain and frozen workspace state where applicable.

| Check | Result | Taskledger evidence |
| --- | --- | --- |
| `BLOOD_NO_VERDICT_CACHE=1 blood --frozen check` | Passed | `check-0293` |
| `BLOOD_NO_VERDICT_CACHE=1 blood --frozen lint` | 0 findings | `check-0294` |
| `BLOOD_NO_VERDICT_CACHE=1 blood --frozen test` | 48 passed, 0 failed | `check-0295` |
| `BLOOD_NO_VERDICT_CACHE=1 blood --frozen test --guard` | 48 passed, 0 failed | `check-0296` |
| `BLOOD_NO_VERDICT_CACHE=1 blood --frozen build bloodrt.main` | Passed | `check-0297` |
| `sh tools/test_cli.sh /tmp/bloodrt-release-candidate` | Passed | `check-0298` |
| `tools/differential.py /tmp/bloodrt-release-candidate` | Passed | `check-0299` |
| `git diff --check` | Passed | `check-0291` |

CLI mutation coverage: 7 fixed malformed inputs, 3 truncated prefixes, and all 231 single-byte high-bit mutations of the fixture. The sweep accepted 33, rejected 208, and found 0 crashes. The differential run passed 2 generated models and 4 outputs plus 2 official ONNX Add cases and 2 outputs. Six integer Add cases were skipped because they are outside BloodRT's float32-only Add contract. Float32 tolerance was `abs(error) <= 1e-5 + 1e-4 * abs(reference)`.

## Benchmark evidence

Reproduction instructions, full raw samples, model hashes, shapes, environment, RSS, and detailed measurement boundaries are in [`benchmarks/README.md`](../benchmarks/README.md) and [`benchmarks/2026-12-31-linux-x86_64.json`](../benchmarks/2026-12-31-linux-x86_64.json).

The local run used Blood 0.0.28 (`#de7e0ab5`), Linux WSL2 x86_64, Intel Core Ultra 7 355, 8 logical CPUs, and default Blood build flags. Runtime kernels are sequential. The release-candidate binary SHA-256 is `e5fbc18a622d37d55136bc1452fb2ea4edf1b694edcacbf4c004ba5cea38e90b`.

| Benchmark | Median ns/iteration | p95 ns/iteration | Peak tracked tensor bytes | MatMul GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| MLP model construction and `Session.new` | 3,084.5 | 3,431.6 | 104 | n/a |
| Warm MLP `Session.run` | 700.0 | 981.3 | 188 | n/a |
| MatMul 8x8x8 | 1,667.0 | 1,842.3 | 768 | 0.614 |
| MatMul 32x64x32 | 224,599.5 | 312,846.0 | 20,480 | 0.584 |
| MatMul 64x128x64 | 1,608,195.8 | 3,842,239.4 | 81,920 | 0.652 |

For the 231-byte metadata fixture, fresh-process `inspect` measured 1,036,957 ns median and 1,335,400 ns p95. Fresh-process `run` measured 930,744 ns median and 1,069,325 ns p95. These CLI times include process startup and JSON handling. Direct session measurements use 9 samples, 100 ms warmup, and 100 ms minimum sample duration. The CLI uses 3 fresh-process warmups and 11 recorded fresh-process iterations. “First process” is not a controlled cold filesystem-cache measurement.

Peak tensor bytes are the session budget high-water mark, not total process memory. They exclude caller-owned output copies, parser metadata, graph-plan vectors, and other non-tensor allocations. MatMul GFLOP/s uses `2*M*K*N` divided by median inference time. The reported byte throughput is a logical tensor-byte estimate, not measured memory bandwidth. These are single-run, environment-specific reference measurements, not performance guarantees.

## Limits and release boundary

- Parser metadata, plan-held constant payload vectors, and caller-owned output buffers are not fully represented by cumulative tensor-budget accounting. The CLI bounds file/stdin reads and JSON output, but there is no general CPU-time or computation-step limit.
- Mutation sweeps are deterministic regression checks, not proof of safety. The supported ONNX subset and threat model remain as documented in `docs/operator-support.md` and `docs/threat-model.md`.
- Hosted CI was not run because no push was authorized. No commit, release, publication, remote change, or repository rename was made.

The release candidate is ready for owner review. Hosted CI and any release action remain separate authorization decisions.
