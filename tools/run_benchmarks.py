from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

BENCH_SAMPLES = 9
BENCH_WARMUP_MS = 100
BENCH_MIN_MS = 100
CLI_WARMUPS = 3
CLI_ITERATIONS = 11


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cpu_description() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name") or line.startswith("Hardware"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "not reported by Python"


def make_onnx_model(
    name: str,
    nodes: list[onnx.NodeProto],
    inputs: list[onnx.ValueInfoProto],
    outputs: list[onnx.ValueInfoProto],
    initializers: list[onnx.TensorProto],
) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, name, inputs, outputs, initializers)
    model = helper.make_model(
        graph,
        producer_name="bloodrt-benchmark",
        producer_version="0.1.0",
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
    return make_onnx_model(
        "benchmark-mlp",
        [
            helper.make_node("MatMul", ["X", "W1"], ["Z1"], name="matmul1"),
            helper.make_node("Add", ["Z1", "B1"], ["A1"], name="bias1"),
            helper.make_node("Relu", ["A1"], ["H"], name="relu"),
            helper.make_node("MatMul", ["H", "W2"], ["Z2"], name="matmul2"),
            helper.make_node("Add", ["Z2", "B2"], ["A2"], name="bias2"),
            helper.make_node("Softmax", ["A2"], ["Y"], name="softmax", axis=1),
        ],
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2])],
        [
            numpy_helper.from_array(w1, "W1"),
            numpy_helper.from_array(b1, "B1"),
            numpy_helper.from_array(w2, "W2"),
            numpy_helper.from_array(b2, "B2"),
        ],
    )


def matmul_model(m: int, k: int, n: int) -> onnx.ModelProto:
    right = np.ones((k, n), dtype=np.float32)
    return make_onnx_model(
        f"benchmark-matmul-{m}x{k}x{n}",
        [helper.make_node("MatMul", ["A", "B"], ["Y"], name="matmul")],
        [helper.make_tensor_value_info("A", TensorProto.FLOAT, [m, k])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [m, n])],
        [numpy_helper.from_array(right, "B")],
    )


def percentile95(values: list[int]) -> int:
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def cli_once(command: list[str]) -> int:
    started = time.perf_counter_ns()
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    elapsed = time.perf_counter_ns() - started
    if result.returncode != 0:
        raise RuntimeError(f"CLI benchmark command failed ({result.returncode}): {result.stderr.strip()}")
    decoded = json.loads(result.stdout)
    if not isinstance(decoded, dict):
        raise AssertionError("CLI benchmark command returned non-object JSON")
    return elapsed


def cli_measure(command: list[str]) -> dict[str, Any]:
    cold_ns = cli_once(command)
    for _ in range(CLI_WARMUPS):
        cli_once(command)
    samples = [cli_once(command) for _ in range(CLI_ITERATIONS)]
    return {
        "cold_process_ns": cold_ns,
        "warmup_processes": CLI_WARMUPS,
        "iterations": CLI_ITERATIONS,
        "median_process_ns": int(np.median(samples)),
        "p95_process_ns": percentile95(samples),
        "raw_process_ns": samples,
        "interpretation": "Each sample starts a new CLI process and session; warm refers to host/file-cache warmup, not Session.run reuse.",
    }


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: run_benchmarks.py BLOODRT_EXECUTABLE OUTPUT.json", file=sys.stderr)
        return 2
    root = Path(__file__).resolve().parents[1]
    binary = Path(sys.argv[1]).resolve()
    output_path = Path(sys.argv[2]).resolve()
    fixture_path = root / "fixtures" / "m2_linear.onnx"
    fixture_bytes = fixture_path.read_bytes()
    models = {
        "mlp_1x3_to_1x2": mlp_model(),
        "matmul_8x8x8": matmul_model(8, 8, 8),
        "matmul_32x64x32": matmul_model(32, 64, 32),
        "matmul_64x128x64": matmul_model(64, 128, 64),
    }
    model_hashes = {
        "m2_linear.onnx": {
            "sha256": sha256(fixture_bytes),
            "bytes": len(fixture_bytes),
            "used_for": "CLI inspect and cold end-to-end run",
        }
    }
    for name, model in models.items():
        payload = model.SerializeToString(deterministic=True)
        model_hashes[name] = {
            "sha256": sha256(payload),
            "bytes": len(payload),
            "used_for": "equivalent ONNX descriptor hash; direct Blood session benchmarks construct ModelInfo in src/benchmarks.blood",
        }

    blood_version = subprocess.run(["blood", "--version"], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    with tempfile.TemporaryDirectory(prefix="bloodrt-benchmark-") as temporary:
        input_path = Path(temporary) / "inputs.json"
        input_path.write_text(
            json.dumps({"X": {"dtype": "float32", "shape": [2, 3], "data": [1, 2, 3, 4, 5, 6]}}),
            encoding="utf-8",
        )
        inspect_command = [str(binary), "inspect", str(fixture_path), "--json"]
        run_command = [str(binary), "run", str(fixture_path), "--inputs", str(input_path)]
        cli_results = {
            "inspect_model_parse_validation_and_json": cli_measure(inspect_command),
            "cold_end_to_end_run": cli_measure(run_command),
        }

    child_rss_units = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    rss_scale = 1 if platform.system() == "Darwin" else 1024
    child_peak_rss_bytes = int(child_rss_units * rss_scale)

    bench_command = [
        "blood",
        "bench",
        "src/benchmarks.blood",
        "--samples",
        str(BENCH_SAMPLES),
        "--warmup-ms",
        str(BENCH_WARMUP_MS),
        "--min-ms",
        str(BENCH_MIN_MS),
        "--json",
    ]
    bench_result = subprocess.run(bench_command, cwd=root, check=True, capture_output=True, text=True)
    direct_report = json.loads(bench_result.stdout)
    if not direct_report.get("ok"):
        raise AssertionError("Blood session benchmark reported failure")
    expected_peaks = {
        "bloodrt.bench_mlp_model_to_session": 104,
        "bloodrt.bench_mlp_warm_session": 188,
        "bloodrt.bench_matmul_8x8x8": 768,
        "bloodrt.bench_matmul_32x64x32": 20_480,
        "bloodrt.bench_matmul_64x128x64": 81_920,
    }
    found = {item["name"]: item for item in direct_report["benchmarks"]}
    if set(found) != set(expected_peaks):
        raise AssertionError(f"unexpected benchmark set: {sorted(found)}")
    for name, expected_peak in expected_peaks.items():
        if found[name]["checksum"] != expected_peak:
            raise AssertionError(f"{name} reported peak {found[name]['checksum']}, expected {expected_peak}")

    matmul_gflops = {}
    for name, (m, k, n) in {
        "bloodrt.bench_matmul_8x8x8": (8, 8, 8),
        "bloodrt.bench_matmul_32x64x32": (32, 64, 32),
        "bloodrt.bench_matmul_64x128x64": (64, 128, 64),
    }.items():
        matmul_gflops[name] = (2 * m * k * n) / found[name]["stats"]["median_ns_per_iter"]

    metadata = {
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "cpu_architecture": platform.machine(),
        "cpu_description": cpu_description(),
        "logical_cpu_count": os.cpu_count(),
        "blood_toolchain": blood_version,
        "blood_build_command": "blood build bloodrt.main -o BLOODRT_EXECUTABLE",
        "blood_build_flags": "no explicit mode or optimization flags; compiler defaults",
        "blood_c_compiler": os.environ.get("BLOOD_CC", "toolchain default"),
        "bloodrt_binary_sha256": sha256(binary.read_bytes()),
        "BLOOD_THREADS": os.environ.get("BLOOD_THREADS", "unset"),
        "runtime_execution": "single-threaded reference CPU kernels",
        "oracle": "onnxruntime==1.18.1 CPU provider, pinned but not invoked for timings",
        "onnx_model_builder": f"onnx=={onnx.__version__}",
        "cli_child_peak_rss_bytes_high_water": child_peak_rss_bytes,
        "cli_child_peak_rss_scope": "RUSAGE_CHILDREN high-water after CLI samples and blood --version, before Blood bench compilation; not per-command RSS",
    }
    result = {
        "schema_version": 1,
        "metadata": metadata,
        "model_hashes": model_hashes,
        "model_descriptors": {
            "mlp_1x3_to_1x2": {
                "dtype": "float32",
                "input_shapes": {"X": [1, 3]},
                "initializer_shapes": {"W1": [3, 4], "B1": [4], "W2": [4, 2], "B2": [2]},
                "output_shapes": {"Y": [1, 2]},
                "operators": ["MatMul", "Add", "Relu", "MatMul", "Add", "Softmax"],
            },
            "matmul_8x8x8": {"dtype": "float32", "input_shapes": {"A": [8, 8]}, "initializer_shapes": {"B": [8, 8]}, "output_shapes": {"Y": [8, 8]}},
            "matmul_32x64x32": {"dtype": "float32", "input_shapes": {"A": [32, 64]}, "initializer_shapes": {"B": [64, 32]}, "output_shapes": {"Y": [32, 32]}},
            "matmul_64x128x64": {"dtype": "float32", "input_shapes": {"A": [64, 128]}, "initializer_shapes": {"B": [128, 64]}, "output_shapes": {"Y": [64, 64]}},
        },
        "cli_timings": cli_results,
        "direct_session_benchmarks": {
            "command": " ".join(bench_command),
            "samples": BENCH_SAMPLES,
            "warmup_ms": BENCH_WARMUP_MS,
            "min_ms": BENCH_MIN_MS,
            "matmul_gflop_per_sec_from_median": matmul_gflops,
            "raw_blood_bench_json": direct_report,
            "peak_live_tensor_bytes_interpretation": "Benchmark checksum is Session.peak_live_tensor_bytes, which counts tracked tensor buffers but excludes caller-owned output copies and process metadata.",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {output_path}")
    print(f"bloodrt sha256: {metadata['bloodrt_binary_sha256']}")
    print(f"CLI inspect median/p95 ns: {cli_results['inspect_model_parse_validation_and_json']['median_process_ns']}/{cli_results['inspect_model_parse_validation_and_json']['p95_process_ns']}")
    print(f"CLI run median/p95 ns: {cli_results['cold_end_to_end_run']['median_process_ns']}/{cli_results['cold_end_to_end_run']['p95_process_ns']}")
    for name in sorted(found):
        print(
            f"{name}: median_ns={found[name]['stats']['median_ns_per_iter']:.1f} "
            f"p95_ns={found[name]['stats']['p95_ns_per_iter']:.1f} "
            f"peak_live_tensor_bytes={found[name]['checksum']} "
            f"rss_bytes={found[name]['peak_rss_bytes']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
