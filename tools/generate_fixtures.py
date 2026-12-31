from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"


def tensor(name: str, dims: list[int], values: list[float]) -> onnx.TensorProto:
    data = np.asarray(values, dtype="<f4")
    return helper.make_tensor(name, TensorProto.FLOAT, dims, data.tobytes(), raw=True)


def value_info(value: onnx.ValueInfoProto) -> dict[str, object]:
    tensor_type = value.type.tensor_type
    return {
        "name": value.name,
        "dtype": tensor_type.elem_type,
        "shape": [int(dim.dim_value) for dim in tensor_type.shape.dim],
    }


def tensor_info(value: onnx.TensorProto) -> dict[str, object]:
    return {
        "name": value.name,
        "dtype": value.data_type,
        "shape": [int(dim) for dim in value.dims],
        "raw_bytes": len(value.raw_data),
    }


def verify_test_fixture(encoded: bytes) -> None:
    source = (ROOT / "src/onnx.blood").read_text(encoding="utf-8")
    prefix = 'const M2_LINEAR_HEX: str = "'
    embedded = [line[len(prefix) : -1] for line in source.splitlines() if line.startswith(prefix)]
    if embedded != [encoded.hex()]:
        raise RuntimeError("src/onnx.blood test fixture is out of sync")


def generate() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    graph = helper.make_graph(
        nodes=[
            helper.make_node("MatMul", ["X", "W"], ["Z"], name="matmul"),
            helper.make_node("Add", ["Z", "B"], ["Y"], name="bias"),
        ],
        name="m2-linear",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2])],
        initializer=[
            tensor("W", [3, 2], [1, 2, 3, 4, 5, 6]),
            tensor("B", [2], [-1, 0.5]),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="bloodrt-fixture",
        opset_imports=[helper.make_opsetid("", 13)],
    )
    model.ir_version = 7
    model.producer_version = "0.1.0"
    model.domain = "org.bloodrt.fixture"
    model.model_version = 1
    prop = model.metadata_props.add()
    prop.key = "fixture"
    prop.value = "m2"

    onnx.checker.check_model(model)
    encoded = model.SerializeToString(deterministic=True)
    verify_test_fixture(encoded)
    model_path = FIXTURES / "m2_linear.onnx"
    model_path.write_bytes(encoded)
    (FIXTURES / "m2_linear.hex").write_text(encoded.hex() + "\n", encoding="ascii")

    expected = {
        "ir_version": model.ir_version,
        "producer_name": model.producer_name,
        "producer_version": model.producer_version,
        "domain": model.domain,
        "model_version": model.model_version,
        "opsets": [
            {"domain": item.domain, "version": item.version}
            for item in model.opset_import
        ],
        "graph_name": model.graph.name,
        "inputs": [value_info(value) for value in model.graph.input],
        "outputs": [value_info(value) for value in model.graph.output],
        "nodes": [
            {
                "name": node.name,
                "op_type": node.op_type,
                "domain": node.domain,
                "inputs": list(node.input),
                "outputs": list(node.output),
            }
            for node in model.graph.node
        ],
        "initializers": [tensor_info(value) for value in model.graph.initializer],
        "metadata_props": [
            {"key": item.key, "value": item.value} for item in model.metadata_props
        ],
    }
    (FIXTURES / "m2_linear.json").write_text(
        json.dumps(expected, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    digest = hashlib.sha256(encoded).hexdigest()
    (FIXTURES / "SHA256SUMS").write_text(
        f"{digest}  m2_linear.onnx\n", encoding="ascii"
    )
    print(f"ONNX {onnx.__version__}; NumPy {np.__version__}")
    print(f"onnx.checker: passed; bytes={len(encoded)}; sha256={digest}")


if __name__ == "__main__":
    generate()
