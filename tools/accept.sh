#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
checkpoint=weights/hf35
python=${QWEN_PYTHON:-python3}
hf download Qwen/Qwen3.5-0.8B --local-dir "$checkpoint"
make metal
"$python" tools/verify.py --checkpoint "$checkpoint" --binary build/qwen-metal \
  --both --packed-dir weights --backend cpu --backend metal-step --backend metal \
  --tokens 248045 872 198 9707 11 12345 248046 198 248045 77091 198
