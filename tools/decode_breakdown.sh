#!/bin/sh
set -eu

cd "$(dirname "$0")/.."
python=${QWEN_PYTHON:-python3}
model=${1:-weights/qwen35-q8-planar.bin}
prefix=build/q8-other

benchmark() {
    "$python" tools/benchmark.py --model "$model" --q8-fast --runtime-stats \
        --question-id 81 --question-id 131 --question-id 140 "$@"
}

benchmark --output "$prefix-base.json"
benchmark --profile-decode budget-detail --output "$prefix-detail.json"
benchmark --profile-decode budget-kernels --output "$prefix-kernels.json"

"$python" - "$prefix" <<'PY'
import json
import sys
from pathlib import Path

prefix = sys.argv[1]
reports = {
    mode: json.loads(Path(f"{prefix}-{mode}.json").read_text())["groups"][0]
    for mode in ("base", "detail", "kernels")
}
base = reports["base"]
expected = [(row["question_id"], row["generated_ids"]) for row in base["requests"]]
base_gpu_ms = base["summary"]["runtime"]["decode"]["gpu_ms"]
result = {
    "baseline_tpot_ms": base["summary"]["tpot_ms"]["mean"],
    "baseline_gpu_ms": base_gpu_ms,
}
for mode in ("detail", "kernels"):
    group = reports[mode]
    actual = [(row["question_id"], row["generated_ids"]) for row in group["requests"]]
    if expected != actual:
        raise SystemExit(f"{mode}: generated tokens differ from baseline")
    runtime = group["summary"]["runtime"]["decode"]
    if runtime["command_buffers"] != 1 or runtime["syncs"] != 1:
        raise SystemExit(f"{mode}: expected one submission and one wait per step")
    profile = group["summary"]["decode_profile"]
    if mode == "kernels" and profile["sampled_passes_per_token"] != runtime["dispatches"]:
        raise SystemExit("kernels: timestamp sample count does not match dispatch count")
    result[mode] = {
        "gpu_delta_vs_baseline_ms": profile["ms_per_token"]["gpu_ms"] - base_gpu_ms,
        "passes_per_token": profile["sampled_passes_per_token"],
        **profile["ms_per_token"],
    }
print(json.dumps(result, indent=2))
PY
