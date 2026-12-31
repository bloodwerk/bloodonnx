from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path


def inspect(binary: Path, model_path: Path, payload: bytes, expect_invalid: bool | None) -> bool:
    model_path.write_bytes(payload)
    result = subprocess.run(
        [str(binary), "inspect", str(model_path), "--json"],
        check=False,
        capture_output=True,
        text=True,
    )
    if str(model_path) in result.stderr:
        raise AssertionError("CLI error exposed the temporary model path")
    if result.returncode == 0:
        if expect_invalid is True:
            raise AssertionError("malformed model unexpectedly passed inspection")
        decoded = json.loads(result.stdout)
        if not isinstance(decoded, dict):
            raise AssertionError("successful inspection did not return a JSON object")
        return True
    if result.returncode != 2 or result.stdout:
        raise AssertionError(f"CLI did not return a typed error: status={result.returncode}")
    if not result.stderr.startswith("bloodrt:"):
        raise AssertionError("CLI error did not use the documented diagnostic prefix")
    if expect_invalid is False:
        raise AssertionError("expected a valid model to pass inspection")
    return False


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: test_model_mutations.py BLOODRT_EXECUTABLE FIXTURE.onnx", file=sys.stderr)
        return 2
    binary = Path(sys.argv[1]).resolve()
    fixture_path = Path(sys.argv[2]).resolve()
    fixture = fixture_path.read_bytes()
    invalid_models = {
        "empty": b"",
        "zero_field_number": b"\x00",
        "truncated_varint": b"\x08\x80",
        "length_out_of_bounds": b"\x0a\x05\x01",
        "invalid_wire_type": b"\x0e",
        "truncated_nested_message": b"\x3a\x01\x08",
        "truncated_fixed32": b"\x0d\x01",
    }
    accepted = 0
    rejected = 0
    with tempfile.TemporaryDirectory(prefix="bloodrt-mutation-") as temporary:
        model_path = Path(temporary) / "candidate.onnx"
        for name, payload in invalid_models.items():
            inspect(binary, model_path, payload, expect_invalid=True)
            rejected += 1
        truncation_points = sorted({1, len(fixture) // 2, len(fixture) - 1})
        for end in truncation_points:
            if inspect(binary, model_path, fixture[:end], expect_invalid=True):
                raise AssertionError(f"truncated prefix at {end} bytes unexpectedly passed")
            rejected += 1
        for offset in range(len(fixture)):
            mutated = bytearray(fixture)
            mutated[offset] ^= 0x80
            if inspect(binary, model_path, bytes(mutated), expect_invalid=None):
                accepted += 1
            else:
                rejected += 1
    print(
        "Model mutation checks: "
        f"fixed_malformed={len(invalid_models)} truncated_prefixes={len(truncation_points)} "
        f"single_byte_mutations={len(fixture)} accepted={accepted} rejected={rejected} crashes=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
