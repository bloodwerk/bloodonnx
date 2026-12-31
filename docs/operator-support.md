# Operator support
The graph planner and shape inference support the rows below. Reference CPU kernels execute each row through `execute_cpu_operator`, and a reusable `Session` composes planned nodes sequentially with named inputs and outputs. The native CLI provides bounded `inspect`, `run`, and `--version` commands.

The pinned model scope is ONNX IR 7, standard `ai.onnx` domain, and opset 13. The planner supports float32 and int64 tensors with concrete dimensions, subject to operator-specific restrictions. It currently requires one named output per supported node. Other IR versions, opsets, domains, operators, types, attributes, and unsupported graph features are rejected.

| Operator | Graph planning and shape inference | CPU execution |
|---|---|---|
| Add, Sub, Mul, Div | Float32 inputs, multidirectional broadcasting, no attributes | Float32 broadcasting, scalars and empty dimensions; IEEE division behavior |
| MatMul | Float32 inputs, vector promotion/removal and batched broadcasting; scalars rejected | Vector promotion/removal, batch broadcasting, rectangular matrices and zero inner dimensions |
| Gemm | Float32 rank-2 A and B, `transA`, `transB`, `alpha`, `beta`, optional C with unidirectional broadcasting | Rank-2 reference kernel with both transpose flags and optional broadcast C |
| Relu, Sigmoid | Float32 input, preserve concrete shape | Elementwise; stable sigmoid; NaN propagates, infinities follow arithmetic |
| Identity | Float32 or int64 input, preserve dtype and shape | Float32 or int64 copy into budgeted output storage |
| Reshape | Float32 or int64 data, statically known int64 shape input, opset-13 zero and one `-1` semantics | Float32 or int64 copy with zero-dimension copying and one inferred `-1` |
| Transpose | Float32 or int64 input, default reverse permutation or valid explicit permutation | Float32 or int64 copy with normalized permutation, including scalar tensors |
| Constant | Dense float32 or int64 tensor attribute; int64 contents retained for planning | Dense float32 or int64 tensor value copied into budgeted output storage |
| Softmax | Float32 input, opset-13 axis normalization, preserve concrete shape | Stable max subtraction on the selected axis; a NaN or infinite maximum produces NaNs for that axis slice |

Planning checks graph value definitions and references, operator schemas, topology, inferred tensor limits, graph outputs, and `value_info` declarations. Dynamic Reshape shape values and initializer/input name overlap are not supported. Float32 and int64 initializer contents needed by Constant and static shape inference are retained in the plan.

These are reference kernels, not a claim of full ONNX conformance or optimized performance. `execute_cpu_operator` takes a planned node and borrowed inputs, checks output byte limits before allocating the result, and returns a separately owned tensor. `Session.new` validates the graph and materializes initializers once. `Session.run` validates exact named inputs, executes the graph, and returns owned named output buffers. Temporary tensors are released on success and failure; `Session.close` releases persistent initializer tensors. Returned output buffers are caller-owned and no longer counted by the session budget. `Session.peak_live_tensor_bytes` reports the budget's high-water mark, so it excludes those outputs and non-tensor memory. Kernel tests are colocated in `src/operators.blood`; session tests are in `src/session.blood`; graph planning remains covered in `src/graph.blood`.


## Conformance coverage

The operator matrix is a declared subset, not a claim of full ONNX conformance. `tools/differential.py` pins ONNX Runtime 1.18.1 with the CPU provider and compares an MLP plus a reshape/transpose/broadcast graph with three named outputs. It also executes ONNX 1.18.0 backend cases `test_add` and `test_add_bcast`, with their unchanged Add models relabeled to opset 13. The six official integer Add variants are skipped because this runtime's Add support is float32-only. The checked-in `m2_linear.onnx` remains a parser/metadata fixture, not a numerical oracle.

Resource ceilings and malformed-input coverage are listed in [`threat-model.md`](threat-model.md). The CLI mutation sweep accepts only valid JSON inspection results or status-2 errors, rejects fixed malformed encodings and truncated prefixes, and checks every single-byte high-bit mutation of the 231-byte metadata fixture for crashes and path disclosure.
