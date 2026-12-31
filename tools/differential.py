from __future__ import annotations

import importlib
import copy
import json
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper
from onnx.backend.test.case import node as backend_node_cases

FLOAT_TOLERANCE = 1e-5
FLOAT_RELATIVE_TOLERANCE = 1e-4


def make_model(
    name: str,
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto],
) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        producer_name="bloodrt-differential",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 7
    onnx.checker.check_model(model)
    return model


def mlp_model() -> onnx.ModelProto:
    w1 = np.array(
        [[0.2, -0.3, 0.4, 0.1], [0.5, 0.2, -0.1, 0.7], [-0.4, 0.6, 0.3, -0.2]],
        dtype=np.float32,
    )
    b1 = np.array([0.1, -0.2, 0.05, 0.3], dtype=np.float32)
    w2 = np.array([[0.3, -0.6], [0.2, 0.4], [-0.5, 0.1], [0.7, -0.2]], dtype=np.float32)
    b2 = np.array([0.05, -0.15], dtype=np.float32)
    return make_model(
        "mlp",
        [
            helper.make_node("MatMul", ["X", "W1"], ["Z1"], name="matmul1"),
            helper.make_node("Add", ["Z1", "B1"], ["A1"], name="bias1"),
            helper.make_node("Relu", ["A1"], ["H"], name="relu"),
            helper.make_node("MatMul", ["H", "W2"], ["Z2"], name="matmul2"),
            helper.make_node("Add", ["Z2", "B2"], ["A2"], name="bias2"),
            helper.make_node("Softmax", ["A2"], ["Y"], name="softmax", axis=1),
        ],
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2])],
        [
            numpy_helper.from_array(w1, "W1"),
            numpy_helper.from_array(b1, "B1"),
            numpy_helper.from_array(w2, "W2"),
            numpy_helper.from_array(b2, "B2"),
        ],
    )


def multi_output_model() -> onnx.ModelProto:
    return make_model(
        "reshape_transpose_broadcast_multi_output",
        [
            helper.make_node("Reshape", ["X", "shape"], ["R"], name="reshape"),
            helper.make_node("Transpose", ["R"], ["T"], name="transpose", perm=[1, 0]),
            helper.make_node("Add", ["T", "bias"], ["Y"], name="broadcast_add"),
        ],
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [6])],
        [
            helper.make_tensor_value_info("R", TensorProto.FLOAT, [2, 3]),
            helper.make_tensor_value_info("T", TensorProto.FLOAT, [3, 2]),
            helper.make_tensor_value_info("Y", TensorProto.FLOAT, [3, 2]),
        ],
        [
            numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "shape"),
            numpy_helper.from_array(np.array([0.25, -0.75], dtype=np.float32), "bias"),
        ],
    )


def json_tensor(array: np.ndarray) -> dict[str, Any]:
    contiguous = np.asarray(array)
    if contiguous.dtype == np.dtype(np.float32):
        data: list[float] | list[str] = contiguous.reshape(-1).tolist()
        dtype = "float32"
    elif contiguous.dtype == np.dtype(np.int64):
        data = [str(int(value)) for value in contiguous.reshape(-1)]
        dtype = "int64"
    else:
        raise ValueError(f"unsupported differential input dtype {contiguous.dtype}")
    return {"dtype": dtype, "shape": list(contiguous.shape), "data": data}


def assert_equal(reference: np.ndarray, actual: np.ndarray, label: str) -> None:
    reference = np.asarray(reference)
    actual = np.asarray(actual)
    if actual.shape != reference.shape:
        raise AssertionError(f"{label}: shape {actual.shape} != {reference.shape}")
    if actual.dtype != reference.dtype:
        raise AssertionError(f"{label}: dtype {actual.dtype} != {reference.dtype}")
    if reference.dtype == np.dtype(np.int64):
        if not np.array_equal(actual, reference):
            raise AssertionError(f"{label}: int64 values differ")
        return
    if reference.dtype != np.dtype(np.float32):
        raise AssertionError(f"{label}: unsupported result dtype {reference.dtype}")
    if not np.array_equal(np.isnan(actual), np.isnan(reference)):
        raise AssertionError(f"{label}: NaN positions differ")
    if not np.array_equal(np.isposinf(actual), np.isposinf(reference)):
        raise AssertionError(f"{label}: positive infinity positions differ")
    if not np.array_equal(np.isneginf(actual), np.isneginf(reference)):
        raise AssertionError(f"{label}: negative infinity positions differ")
    finite = np.isfinite(reference)
    tolerance = FLOAT_TOLERANCE + FLOAT_RELATIVE_TOLERANCE * np.abs(reference[finite])
    if np.any(np.abs(actual[finite] - reference[finite]) > tolerance):
        raise AssertionError(f"{label}: float32 values exceed the pinned tolerance")


def run_bloodrt(binary: Path, model: onnx.ModelProto, inputs: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    model_inputs = {name: json_tensor(value) for name, value in inputs.items()}
    with tempfile.TemporaryDirectory(prefix="bloodrt-oracle-") as temporary:
        directory = Path(temporary)
        model_path = directory / "model.onnx"
        input_path = directory / "inputs.json"
        model_path.write_bytes(model.SerializeToString(deterministic=True))
        input_path.write_text(json.dumps(model_inputs, separators=(",", ":")), encoding="utf-8")
        result = subprocess.run(
            [str(binary), "run", str(model_path), "--inputs", str(input_path)],
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"BloodRT CLI failed with status {result.returncode}: {result.stderr.strip()}")
        decoded = json.loads(result.stdout)
        if not isinstance(decoded, dict):
            raise AssertionError("BloodRT output JSON is not a named object")
        return decoded


def compare_model(binary: Path, model: onnx.ModelProto, inputs: dict[str, np.ndarray]) -> int:
    with tempfile.TemporaryDirectory(prefix="bloodrt-ort-") as temporary:
        model_path = Path(temporary) / "model.onnx"
        model_path.write_bytes(model.SerializeToString(deterministic=True))
        session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        reference_outputs = session.run(None, inputs)
    expected_names = [output.name for output in model.graph.output]
    actual = run_bloodrt(binary, model, inputs)
    if set(actual) != set(expected_names):
        raise AssertionError(f"named outputs differ: {sorted(actual)} != {sorted(expected_names)}")
    for name, reference in zip(expected_names, reference_outputs, strict=True):
        item = actual[name]
        expected_dtype = "float32" if reference.dtype == np.dtype(np.float32) else "int64"
        if item.get("dtype") != expected_dtype:
            raise AssertionError(f"{name}: output dtype {item.get('dtype')} != {expected_dtype}")
        if item.get("shape") != list(reference.shape):
            raise AssertionError(f"{name}: output JSON shape differs")
        if expected_dtype == "float32":
            values = np.asarray(item.get("data"), dtype=np.float32)
        else:
            values = np.asarray([int(value) for value in item.get("data", [])], dtype=np.int64)
        assert_equal(np.asarray(reference), values.reshape(reference.shape), name)
    return len(expected_names)


def generated_cases(binary: Path) -> tuple[int, int]:
    cases = [
        (
            "mlp",
            mlp_model(),
            {"X": np.array([[0.2, -0.5, 1.0], [1.5, 0.3, -1.2]], dtype=np.float32)},
        ),
        (
            "reshape_transpose_broadcast_multi_output",
            multi_output_model(),
            {"X": np.array([1.0, -2.0, 3.5, 0.25, 4.0, -1.5], dtype=np.float32)},
        ),
    ]
    output_count = 0
    for name, model, inputs in cases:
        output_count += compare_model(binary, model, inputs)
        print(f"generated model passed: {name}")
    return len(cases), output_count


def official_add_cases(binary: Path) -> tuple[int, int, dict[str, int]]:
    selected = {"test_add", "test_add_bcast"}
    skipped: dict[str, int] = {}
    passed = 0
    output_count = 0
    backend_node_cases._TargetOpType = "Add"
    backend_node_cases._NodeTestCases.clear()
    importlib.import_module("onnx.backend.test.case.node.add")
    cases = backend_node_cases._NodeTestCases
    found: set[str] = set()
    for case in cases:
        if case.name not in selected:
            reason = "official integer Add dtype is outside BloodRT's float32-only Add contract"
            skipped[reason] = skipped.get(reason, 0) + len(case.data_sets)
            continue
        found.add(case.name)
        model = copy.deepcopy(case.model)
        for opset in model.opset_import:
            if opset.domain == "":
                opset.version = 13
        onnx.checker.check_model(model)
        for inputs_list, official_outputs in case.data_sets:
            inputs = {
                info.name: np.asarray(value)
                for info, value in zip(model.graph.input, inputs_list, strict=True)
            }
            for value in inputs.values():
                if value.dtype != np.dtype(np.float32):
                    raise AssertionError(f"selected official case {case.name} is not float32")
            output_count += compare_model(binary, model, inputs)
            with tempfile.TemporaryDirectory(prefix="bloodrt-official-ort-") as temporary:
                model_path = Path(temporary) / "model.onnx"
                model_path.write_bytes(model.SerializeToString(deterministic=True))
                session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
                reference_outputs = session.run(None, inputs)
            for index, (official, reference) in enumerate(zip(official_outputs, reference_outputs, strict=True)):
                assert_equal(np.asarray(official), np.asarray(reference), f"{case.name} official output {index}")
            passed += 1
    missing = selected - found
    if missing:
        raise AssertionError(f"pinned ONNX backend test cases were not found: {sorted(missing)}")
    return passed, output_count, skipped


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: differential.py BLOODRT_EXECUTABLE", file=sys.stderr)
        return 2
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    binary = Path(sys.argv[1]).resolve()
    generated_count, generated_outputs = generated_cases(binary)
    official_count, official_outputs, skipped = official_add_cases(binary)
    print(
        "Differential summary: "
        f"generated_models={generated_count} generated_outputs={generated_outputs} "
        f"official_cases_passed={official_count} official_outputs={official_outputs} "
        f"official_cases_skipped={sum(skipped.values())} failed=0"
    )
    for reason, count in sorted(skipped.items()):
        print(f"skip reason ({count}): {reason}")
    print(
        f"Oracle: onnxruntime=={ort.__version__}, provider=CPUExecutionProvider; "
        f"official cases from onnx=={onnx.__version__}; float32 tolerance "
        f"abs(error) <= {FLOAT_TOLERANCE} + {FLOAT_RELATIVE_TOLERANCE} * abs(reference)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
