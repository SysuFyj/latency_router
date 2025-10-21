#!/usr/bin/env bash

OUTDIR="./result/results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTDIR"

NUM=1000
SEED=42

# ====== 本地模型 ======
# nohup python -m latency_eval.main \
#   --mode local --task arc_easy \
#   --local-model "llama3.2:3b" \
#   --num-samples $NUM --seed $SEED \
#   --out "$OUTDIR/local_arc.csv" \
#   > "$OUTDIR/local_arc.log" 2>&1 &
# PID=$!
# wait $PID   # 等第一个跑完
# nohup python -m latency_eval.main \
#   --mode local --task gsm8k \
#   --local-model "llama3.2:3b" \
#   --num-samples $NUM --seed $SEED \
#   --out "$OUTDIR/local_gsm.csv" \
#   > "$OUTDIR/local_gsm.log" 2>&1 &

# ====== 远程模型 ======
# 需要事先 export API_KEY 与 BASE_URL / 或在命令行传参
# nohup python -m latency_eval.main \
#   --mode remote --task musr \
#   --remote-model "starlight/DeepSeek-R1-671B" \
#   --remote-base-url "https://deepseek.nscc-gz.cn" \
#   --remote-api-key "sk-AttGfF9fq7TJ9z-KEXBL3Q" \
#   --num-samples 0 --seed $SEED \
#   --out "$OUTDIR/remote_musr.csv" \
#   > "$OUTDIR/remote_musr.log" 2>&1 &

# PID=$!
# wait $PID   # 等第一个跑完
# nohup python -m latency_eval.main \
#   --mode remote --task mbpp \
#   --remote-model "starlight/DeepSeek-R1-671B" \
#   --remote-base-url "https://deepseek.nscc-gz.cn" \
#   --remote-api-key "sk-AttGfF9fq7TJ9z-KEXBL3Q" \
#   --num-samples 6 --seed $SEED \
#   --out "$OUTDIR/remote_mbpp.csv" \
#   > "$OUTDIR/remote_mbpp.log" 2>&1 &

# PID=$!
# wait $PID   # 等第一个跑完
nohup python -m latency_eval.main \
  --mode remote --task mmlu \
  --remote-model "starlight/DeepSeek-R1-671B" \
  --remote-base-url "https://deepseek.nscc-gz.cn" \
  --remote-api-key "sk-AttGfF9fq7TJ9z-KEXBL3Q" \
  --concurrency 4 \
  --num-samples 0 --seed $SEED \
  --out "$OUTDIR/remote_mmlu.csv" \
  > "$OUTDIR/remote_mmlu.log" 2>&1 &
# PID=$!
# wait $PID   # 等第一个跑完
# nohup python -m latency_eval.main \
#   --mode remote --task arc_easy \
#   --remote-model "starlight/DeepSeek-R1-671B" \
#   --remote-base-url "https://deepseek.nscc-gz.cn" \
#   --remote-api-key "sk-AttGfF9fq7TJ9z-KEXBL3Q" \
#   --num-samples 0 --seed $SEED \
#   --out "$OUTDIR/remote_arceasy.csv" \
#   > "$OUTDIR/remote_arceasy.log" 2>&1 &
# PID=$!
# wait $PID   # 等第一个跑完
# nohup python -m latency_eval.main \
#   --mode remote --task gsm8k \
#   --remote-model "starlight/DeepSeek-R1-671B" \
#   --remote-base-url "https://deepseek.nscc-gz.cn" \
#   --remote-api-key "sk-AttGfF9fq7TJ9z-KEXBL3Q" \
#   --num-samples 0 --seed $SEED \
#   --out "$OUTDIR/remote_gsm.csv" \
#   > "$OUTDIR/remote_gsm.log" 2>&1 &

echo "Started. Logs in $OUTDIR/*.log ; CSVs will be in $OUTDIR/"
