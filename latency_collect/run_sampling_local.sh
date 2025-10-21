#!/usr/bin/env bash
set -euo pipefail

# ===== 配置 =====
NUM=0
SEED=42
OUTDIR="./result/results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTDIR"

# 你的本地模型清单（与 ollama list 一致）
MODELS=(
  "phi4:latest"
  "qwen2.5:7b-instruct"
  "phi4-mini:latest"
  "qwen2.5:3b-instruct"
  "llama3.2:3b"
  "deepseek-r1:1.5b"
  "mathstral:7b"
  "mightykatun/qwen2.5-math:7b"
  "qwen2.5:3b"
  "llama3:8b"
)

# 评测的数据集名（文件名用这个），并映射到 --task
# DATASETS=("musr" "mbpp" "mmlu" "gsm8k" "arceasy")
DATASETS=("mbpp" "mmlu" "gsm8k")
task_flag_from_dataset () {
  local ds="$1"
  case "$ds" in
    arceasy) echo "arc_easy" ;;
    *)       echo "$ds" ;;
  esac
}

# ===== 跑起来 =====
echo "Logs -> $OUTDIR/"
for model in "${MODELS[@]}"; do
  for ds in "${DATASETS[@]}"; do
    task="$(task_flag_from_dataset "$ds")"

    # 输出 CSV 到 ./data/{模型名称}/local_{数据集名称}.csv
    csv_dir="./data/${model}"
    csv_path="${csv_dir}/local_${ds}.csv"
    mkdir -p "$csv_dir"

    # 日志路径
    log_path="${OUTDIR}/local_$(echo "$model" | tr '/:' '__')_${ds}.log"

    echo "==> model='$model'  dataset='$ds'  (--task $task)"
    echo "    CSV: $csv_path"
    echo "    LOG: $log_path"

    # 串行跑（每个子任务独立日志、独立输出）
    nohup python -m latency_eval.main \
      --mode local \
      --task "$task" \
      --local-model "$model" \
      --num-samples "$NUM" \
      --seed "$SEED" \
      --concurrency 1 \
      --out "$csv_path" \
      > "$log_path" 2>&1 &

    PID=$!
    wait "$PID"
  done
done

echo "All done. CSVs are under ./data/{model}/ ; logs are in $OUTDIR/"
