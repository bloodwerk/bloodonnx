BloodRT


BloodRT is a native Blood inference runtime. The current v0.1 scope is the CPU MVP in [`BloodRT_IMPLEMENTATION_BRIEF.md`](BloodRT_IMPLEMENTATION_BRIEF.md). A documented opset-13 subset has graph validation and shape inference, reference CPU kernels, reusable sessions with named I/O, and a native inspect/run CLI.

## Build and test

Use the Blood `0.0.28` toolchain pinned in `workspace.blood`, plus Clang 16 or newer:

```sh
blood check
blood lint
blood test
blood build bloodrt.main -o bloodrt
```


## CLI

```sh
bloodrt --version
bloodrt inspect model.onnx --json
bloodrt run model.onnx --inputs inputs.json --output outputs.json
```

The input JSON maps each model input name to an object with `dtype`, `shape`, and flat row-major `data` fields. Float32 input data must be finite JSON numbers, and nonfinite results are rejected because no special-value encoding is defined. Int64 data must be decimal strings to preserve all 64 bits. Results use the same named-object format and are written to stdout; `--output PATH` also writes the JSON atomically to a file. Use `-` for stdin as the model or input JSON, but not both; omit `--output` or use `--output -` for stdout only. Model and input files are read with a 64 MiB bound. JSON output is limited to 64 MiB. Errors go to stderr and return status 2. Run the native CLI smoke checks with `sh tools/test_cli.sh ./bloodrt`, which also runs deterministic malformed-model mutations.
The runtime and CLI are intended to have no Python or ONNX Runtime dependency. Those tools are reserved for development fixtures and differential testing.


## Differential tests

The development-only oracle pins `onnxruntime==1.18.1`, `onnx==1.18.0`, `numpy==1.26.4`, and `protobuf==7.37.1` in `tools/requirements-oracle.txt`. With Python 3.12 and a built CLI:

```sh
python3.12 -m venv /tmp/bloodrt-oracle
/tmp/bloodrt-oracle/bin/python -m pip install -r tools/requirements-oracle.txt
/tmp/bloodrt-oracle/bin/python tools/differential.py ./bloodrt
```

The script compares the MLP and a reshape/transpose/broadcast graph with three named outputs against ONNX Runtime's CPU provider. It also runs the pinned ONNX backend `test_add` and `test_add_bcast` cases after adapting their unchanged Add models from opset 14 to the runtime's opset-13 contract. It reports 2 generated models and 2 official cases passed; 6 official integer Add cases are skipped because this runtime's Add contract is float32-only. Float32 comparison uses `abs(error) <= 1e-5 + 1e-4 * abs(reference)` and checks NaN and infinity positions separately.


The M2 metadata fixture can be regenerated with the pinned development-only dependencies and verified by checksum:

```sh
uv run --no-project --with-requirements tools/requirements-fixtures.txt python tools/generate_fixtures.py
(cd fixtures && sha256sum -c SHA256SUMS)
```

Python and ONNX Runtime are not required to build or use the Blood runtime.
