# Architecture

BloodRT is a native, embeddable inference runtime. The current implementation is a verified Blood executable, tensor core, bounded generic Protobuf wire reader, byte-based ONNX inspector, normalized graph planner with deterministic topology and concrete shape inference, reference CPU kernels for the documented operator subset, sequential reusable sessions with named I/O, and native inspect/run/version CLI adapters with bounded file access.

## Intended dependency flow

`ONNX bytes -> bounded protobuf reader -> ONNX metadata mapping and validation -> normalized graph -> operator resolution and shape inference -> execution plan -> sequential session -> CPU kernels`

- The protobuf reader knows only wire encoding and limits.
- ONNX mapping translates schema fields to a normalized graph and rejects unsupported semantics.
- Tensor storage is independent of ONNX. Operators own semantic validation and shape inference. CPU kernels own computation.
- The runtime owns scheduling, resource accounting, and intermediate lifetimes.
- CLI filesystem adapters depend on a public byte-based API. Core inference has no filesystem or network dependency.

Do not create a plugin framework, GPU boundary, or optimizer before MVP behavior and tests justify it. Record dependency changes, unsafe/FFI boundaries, API stability commitments, and major scope changes in architecture decision records before implementation.

## Current state


M1 provides contiguous float32 and int64 tensors, checked shape/byte calculations, broadcasting, reshape, transpose indexing, and explicit live-byte reserve/release accounting. Raw tensor bytes are length-checked and decoded little-endian. Tensor cleanup is explicit through `Tensor.release`; callers must pair successful construction with a release in this current internal API.


M2 uses the first-party `proto 0.1.0` package pinned to Blood v0.0.28 commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`. The adapter rejects message slices above 64 MiB, sets depth 32, discards unknown fields without copying, and enforces a 1,000,000-key document budget when one `WireBudget` is shared across nested readers. `src/onnx.blood` inspects the supported ModelProto, GraphProto, NodeProto, TensorProto, ValueInfoProto, TypeProto, TensorShapeProto, and OperatorSetIdProto fields. It validates metadata, concrete float32/int64 shapes, raw-data lengths, typed-data representation and counts, IR 7, and opset 13. It maps supported node attributes and graph `value_info`, and retains int64 initializer values needed for static shape inference. It rejects external data, sparse tensors, quantization annotations, training information, non-tensor values, symbolic dimensions, and unsupported attribute representations. Float32 and int64 initializer payloads needed by Constant and static shape inference are retained, and this layer does not execute models.

M3 uses the first-party `graph 0.1.0` package from Blood v0.0.28, pinned by ADR 0002. Its manifest has no dependencies, capabilities, or FFI, and its Kahn topological sort is deterministic for fixed insertion order. BloodRT uses it for operator-node topology and cycle detection while retaining ONNX value resolution, duplicate checks, schema resolution, and shape inference. The planner normalizes value IDs and validates a documented opset-13 operator subset, graph outputs, `value_info`, and shape/resource limits. Deterministic graph validation and inference tests cover stable plans, duplicates, missing values, cycles, optional Gemm input, unsupported semantics, and operator shapes.

M4 adds reusable `Session` execution. `Session.new` plans a `ModelInfo` and materializes persistent initializers under a shared tensor budget. `Session.run` validates named input dtype, shape, and data length, executes the plan sequentially, returns caller-owned named output buffers, and releases inputs and intermediates on both success and failure. `Session.close` releases initializer storage. M5 adds `bloodrt inspect`, `bloodrt run`, and `bloodrt --version`; filesystem operations stay in the CLI adapter and file/stdin reads are bounded. See `operator-support.md` and `threat-model.md` for current claims and pending protections.
