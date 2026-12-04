#!/usr/bin/env bash
# MODEL_PATH=/path/to/BF16 OUT=/path/to/new-package bash script/quantize/iquest_q1_w4a8c8_oneshot.sh
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
MODEL_PATH=${MODEL_PATH:?用 MODEL_PATH 指定 IQuest-Q1 BF16 模型目录}
OUT=${OUT:?用 OUT 指定新的输出目录}
DEVICE=${DEVICE:-npu}
PYTHON=${PYTHON:-python3}

[[ -d "$MODEL_PATH" && -f "$MODEL_PATH/config.json" ]] || { echo "源模型目录缺少 config.json" >&2; exit 2; }
[[ "$DEVICE" =~ ^(cpu|npu(:[0-9]+)?)$ ]] || { echo "DEVICE 支持 cpu、npu 或 npu:<单卡编号>" >&2; exit 2; }
if [[ "${IQUEST_MAX_LAYERS:-0}" != 0 ]]; then
    echo "成品量化要求取消 IQUEST_MAX_LAYERS。分层冒烟请直接调用量化 CLI。" >&2
    exit 2
fi
mkdir -p -- "$OUT"
if [[ -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    echo "输出目录已有文件，请选择空目录: $OUT" >&2
    exit 2
fi
MODEL_PATH=$(cd "$MODEL_PATH" && pwd -P)
OUT=$(cd "$OUT" && pwd -P)
if [[ "$PYTHON" == */* ]]; then
    PYTHON=$(realpath -- "$PYTHON")
fi

# Execute outside the repository root so a non-editable installation can find
# the package data and entry points installed by setup.py.
(
    cd "$here"
    "$PYTHON" -m msmodelslim.cli quant \
        --model_type IQuest-Q1 \
        --model_path "$MODEL_PATH" \
        --save_path "$OUT" \
        --device "$DEVICE" \
        --config "$repo/lab_practice/iquest_q1/iquest_q1_w4a8c8_mxfp4.yaml" \
        --trust_remote_code true
)

"$PYTHON" "$here/postfix_c8.py" --src-pkg "$OUT" --in-place --mtp-src "$MODEL_PATH"
"$PYTHON" "$here/verify_quant.py" "$OUT" --mode w4a8c8
