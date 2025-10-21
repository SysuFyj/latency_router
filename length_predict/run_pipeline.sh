#!/usr/bin/env bash
set -euo pipefail

############################
# ======= 配置区 ========= #
############################

# 数据集
DATASETS=("musr" "arceasy")

# 弱模型列表
WEAK_MODELS=(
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

# 强模型列表
STRONG_MODELS=(
  "deepseek-R1-671b"
  "gemma3:27b"
)

# 各步骤脚本路径（如不在同一目录请改绝对/相对路径）
MAKE_ROUTER_CSV="python make_router_csv.py"
PREPARE_SAMPLES="python prepare_samples.py"
EMBED_TEXTS="python embed_texts.py"
LENGTH_PREDICTOR="python length_predictor_sf.py"

# Step-2/3/4 常用参数
SEED=42
EMBED_MODEL="sentence-transformers/all-MiniLM-L6-v2"
EMBED_NORMALIZE=1     # 1=加 --normalize, 0=不加
EPOCHS=250
BATCH_SIZE=8
DEVICE="cuda:0"       # or "cpu"
CUDA_VISIBLE=""       # 例如 "3"；留空则不设置环境变量

# 输出与数据根目录
DATA_DIR="./data"
OUT_DIR="./outputs"
FINAL_COPY_BASE="../router_lab/work/length_predict"  # pt 最终复制的根目录

# 运行控制
DRY_RUN=0   # 1=只打印命令不执行
FORCE=0     # 1=无视缓存强制重跑

############################
# ======= 工具函数 ======= #
############################

# 将模型名转为安全目录名：替换 / -> _  , : -> -
sanitize() {
  local s="$1"
  s="${s//\//_}"
  s="${s//:/-}"
  echo "$s"
}

# 执行或干跑
run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    eval "$@"
  fi
}

# 条件执行：若目标已存在则跳过（除非 FORCE=1）
maybe_run() {
  local target="$1"; shift
  if [[ -n "$target" && -e "$target" && "$FORCE" -ne 1 ]]; then
    echo "✔ 跳过（已存在）: $target"
  else
    run_cmd "$@"
  fi
}

# 创建目录（含父级）
ensure_dir() {
  local d="$1"
  [[ -d "$d" ]] || run_cmd "mkdir -p \"$d\""
}

# 可选环境变量设置
maybe_set_cuda_visible() {
  if [[ -n "$CUDA_VISIBLE" ]]; then
    export CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE"
    echo "ENV: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE"
  fi
}

############################
# ======== 主流程 ========= #
############################

main() {
  maybe_set_cuda_visible
  echo "=== PIPELINE START ==="
  echo "DATASETS=${DATASETS[*]}"
  echo "WEAK_MODELS=${WEAK_MODELS[*]}"
  echo "STRONG_MODELS=${STRONG_MODELS[*]}"
  echo "DEVICE=$DEVICE  DRY_RUN=$DRY_RUN  FORCE=$FORCE"
  echo

  for dataset in "${DATASETS[@]}"; do
    for weak in "${WEAK_MODELS[@]}"; do
      for strong in "${STRONG_MODELS[@]}"; do
        weak_s=$(sanitize "$weak")
        strong_s=$(sanitize "$strong")
        weak_s=$weak
        strong_s=$strong
        pair="${weak_s}-${strong_s}"

        echo
        echo "------------------------------------------------------------"
        echo ">> dataset=$dataset | weak=$weak_s | strong=$strong_s"
        echo "------------------------------------------------------------"

        # 路径准备
        weak_dir="${DATA_DIR}/${weak_s}"
        strong_dir="${DATA_DIR}/${strong_s}"
        pair_dir="${DATA_DIR}/${pair}"
        ensure_dir "$weak_dir"
        ensure_dir "$strong_dir"
        ensure_dir "$pair_dir"
        ensure_dir "$OUT_DIR"

        # ============ 1) 合并两份csv并选择字段 ============
        # in: ./data/{weak}/local_{dataset}.csv, ./data/{strong}/remote_{dataset}.csv
        # out: ./data/{weak}-{strong}/{dataset}.csv
        local_csv="${weak_dir}/local_${dataset}.csv"
        remote_csv="${strong_dir}/remote_${dataset}.csv"
        merged_csv="${pair_dir}/${dataset}.csv"

        if [[ ! -f "$local_csv" ]]; then echo "!! 缺少文件: $local_csv"; fi
        if [[ ! -f "$remote_csv" ]]; then echo "!! 缺少文件: $remote_csv"; fi

        maybe_run "$merged_csv" \
          "$MAKE_ROUTER_CSV --task \"$dataset\" --weak \"$local_csv\" --strong \"$remote_csv\" --out \"$merged_csv\""

        # ============ 2) 数据切分 ============
        # out: ./data/{pair}/{dataset}_toembed.csv
        toembed_csv="${pair_dir}/${dataset}_toembed.csv"
        maybe_run "$toembed_csv" \
          "$PREPARE_SAMPLES --input_csv \"$merged_csv\" --out_csv \"$toembed_csv\" --seed $SEED"

        # ============ 3) 文本 embed (csv -> npz) ============
        # out: ./data/{pair}/{dataset}.npz
        npz_path="${pair_dir}/${dataset}.npz"
        embed_cmd="$EMBED_TEXTS --in_csv \"$toembed_csv\" --out_npz \"$npz_path\" --model \"$EMBED_MODEL\""
        if [[ "$EMBED_NORMALIZE" -eq 1 ]]; then
          embed_cmd="$embed_cmd --normalize"
        fi
        maybe_run "$npz_path" "$embed_cmd"

        # ============ 4) 预测长度（训练） ============
        # out model/plot: ./outputs/{pair}/sf_words_regressor.pt, ./outputs/{pair}/sf_words_loss_curve.png
        out_pair_dir="${OUT_DIR}/${pair}"
        ensure_dir "$out_pair_dir"
        out_model="${out_pair_dir}/sf_words_regressor.pt"
        out_plot="${out_pair_dir}/sf_words_loss_curve.png"

        # 你给的第二条简写命令（只传 --npz）会用到默认输出路径；
        # 这里采用**显式**输出路径，便于后续复制与管理。
        train_cmd="$LENGTH_PREDICTOR --npz \"$npz_path\" \
          --out-model \"$out_model\" \
          --out-plot \"$out_plot\" \
          --epochs $EPOCHS \
          --batch-size $BATCH_SIZE \
          --device \"$DEVICE\""

        maybe_run "$out_model" "$train_cmd"

        # ============ 5) 复制 pt 到最终工作目录 ============
        final_dir="${FINAL_COPY_BASE}/${pair}/${dataset}"
        ensure_dir "$final_dir"
        # 目标文件名沿用 sf_words_regressor.pt，也可改成携带 dataset 的名字
        cp -f "$out_model" "${final_dir}/sf_words_regressor.pt"

        echo "✅ 完成：$dataset | $pair"
      done
    done
  done

  echo
  echo "=== ALL DONE ==="
}

main \"$@\"
