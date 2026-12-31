# M2 ONNX fixture

`m2_linear.onnx` is a deterministic ONNX ModelProto with IR version 7, standard opset 13, one float32 input, MatMul and Add nodes, two float32 initializers, and one float32 output. The fixture is generated and checked by `tools/generate_fixtures.py` using `onnx==1.18.0`, `numpy==2.2.4`, and `protobuf==7.37.1`, pinned in `tools/requirements-fixtures.txt`.

The generator calls `onnx.checker.check_model`, serializes deterministically, writes the JSON metadata reference and hex form, and records the model SHA-256 in `SHA256SUMS`. The Blood test embeds the hex bytes in `src/onnx.blood` and compares its inspected metadata to the generated reference values. Verify the checked binary from this directory with:

```sh
sha256sum -c SHA256SUMS
```

This is a metadata and parser fixture only. It is not a numerical oracle and does not establish operator support or ONNX compliance.