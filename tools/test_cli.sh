#!/bin/sh
set -eu

root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
binary=${1:-"$root/bloodrt"}
case "$binary" in
    /*) ;;
    *) binary="$PWD/$binary" ;;
esac
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM

[ "$("$binary" --version)" = "bloodrt 0.1.0" ]
"$binary" inspect "$root/fixtures/m2_linear.onnx" --json > "$work/inspect-file.json"
grep -F '"graph_name":"m2-linear"' "$work/inspect-file.json" >/dev/null
cat "$root/fixtures/m2_linear.onnx" | "$binary" inspect - --json > "$work/inspect-stdin.json"
cmp "$work/inspect-file.json" "$work/inspect-stdin.json"

printf '%s' '{"X":{"dtype":"float32","shape":[2,3],"data":[1,2,3,4,5,6]}}' > "$work/inputs.json"
"$binary" run "$root/fixtures/m2_linear.onnx" --inputs "$work/inputs.json" --output "$work/outputs.json" > "$work/stdout.json"
cmp "$work/outputs.json" "$work/stdout.json"
grep -F '"data":[21.0,28.5,48.0,64.5]' "$work/outputs.json" >/dev/null
cat "$work/inputs.json" | "$binary" run "$root/fixtures/m2_linear.onnx" --inputs - > "$work/run-stdin.json"
cmp "$work/outputs.json" "$work/run-stdin.json"

printf '%s' '{"X":{"dtype":"float32","shape":[1],"data":[1]}}' > "$work/bad-shape.json"
set +e
"$binary" run "$root/fixtures/m2_linear.onnx" --inputs "$work/bad-shape.json" > "$work/error-out" 2> "$work/error-err"
status=$?
set -e
[ "$status" -eq 2 ]
[ ! -s "$work/error-out" ]
grep -F 'bloodrt:' "$work/error-err" >/dev/null

printf '{' > "$work/bad-json.json"
set +e
"$binary" run "$root/fixtures/m2_linear.onnx" --inputs "$work/bad-json.json" > "$work/json-out" 2> "$work/json-err"
status=$?
set -e
[ "$status" -eq 2 ]
[ ! -s "$work/json-out" ]
grep -F 'InvalidJson' "$work/json-err" >/dev/null

truncate -s 67108865 "$work/oversized.onnx"
set +e
"$binary" inspect "$work/oversized.onnx" --json > "$work/oversized-out" 2> "$work/oversized-err"
status=$?
set -e
[ "$status" -eq 2 ]
[ ! -s "$work/oversized-out" ]
grep -F 'read bounded regular file' "$work/oversized-err" >/dev/null

set +e
head -c 67108865 /dev/zero | "$binary" inspect - --json > "$work/oversized-stdin-out" 2> "$work/oversized-stdin-err"
status=$?
set -e
[ "$status" -eq 2 ]
[ ! -s "$work/oversized-stdin-out" ]
grep -F 'read bounded stdin' "$work/oversized-stdin-err" >/dev/null
set +e
"$binary" run "$root/fixtures/m2_linear.onnx" --inputs "$work/oversized.onnx" > "$work/oversized-input-out" 2> "$work/oversized-input-err"
status=$?
set -e
[ "$status" -eq 2 ]
[ ! -s "$work/oversized-input-out" ]
grep -F 'read bounded regular file' "$work/oversized-input-err" >/dev/null
python3 "$root/tools/test_model_mutations.py" "$binary" "$root/fixtures/m2_linear.onnx"
