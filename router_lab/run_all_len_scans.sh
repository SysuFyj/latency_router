#!/usr/bin/env bash
set -euo pipefail

########################################
#              配置区                  #
########################################

# 数据集
DATASETS=("musr" "arceasy")

# 弱/强模型
# WEAK_MODELS=(
#   "phi4:latest"
#   "qwen2.5:7b-instruct"
#   "phi4-mini:latest"
#   "qwen2.5:3b-instruct"
#   "llama3.2:3b"
#   "deepseek-r1:1.5b"
#   "mathstral:7b"
#   "mightykatun/qwen2.5-math:7b"
#   "qwen2.5:3b"
#   "llama3:8b"
# )
WEAK_MODELS=(
  "phi4:latest"
  "qwen2.5:7b-instruct"
  "qwen2.5:3b-instruct"
  "llama3.2:3b"
  "mathstral:7b"
  "mightykatun/qwen2.5-math:7b"
  "qwen2.5:3b"
  "llama3:8b"
)
STRONG_MODELS=(
  "deepseek-R1-671b"
  "gemma3:27b"
)

# 跑哪些 router
# ROUTERS=("ffn" "linear" "gmm" "kmeans" "knn")
ROUTERS=("knn")
# 脚本入口
TRAIN_ROUTER=(python train.py)
SCAN_LEN=(python auto_scan_len_based.py)
SCAN_F1LEN=(python auto_scan_router_select_f1_len.py)

# 根路径
DATA_ROOT="./data/weak-strong"
WORK_ROOT="./work"
LENGTH_PRED_BASE="./work/length_predict"

# 运行控制
DRY_RUN=0          # 1=只打印命令；0=实际执行
FORCE=1            # 1=忽略缓存强制重跑（对 scan 生效；对训练也会生效，除非 --scan-only）
SCAN_ONLY=1        # 1=只跑 scan + 画图，跳过训练
CUDA_VISIBLE=""    # 例: "3"；留空不设置
SANITIZE_SLASH=1   # 1=仅替换斜杠为下划线，保留冒号

# 扫描公共参数
SPLITS="valid,test"
ROUTER_OVERHEAD_LEN=0.0
ROUTER_OVERHEAD_MS=3.0
MAX_POINTS=25000
LAT_PRED_PKL=""    # 为空则用 npz 自带延迟矩阵

########################################
#              工具函数                #
########################################

sanitize() {
  local s="$1"
  if [[ "$SANITIZE_SLASH" -eq 1 ]]; then
    s="${s//\//_}"   # 仅替换 /，保留 :
  fi
  echo "$s"
}

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

maybe_run() {
  local target="$1"; shift
  if [[ -n "$target" && -e "$target" && "$FORCE" -ne 1 ]]; then
    echo "✔ 跳过（已存在）: $target"
  else
    run_cmd "$@"
  fi
}

maybe_set_cuda() {
  if [[ -n "$CUDA_VISIBLE" ]]; then
    export CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE"
    echo "ENV: CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE"
  fi
}

# 训练命令构造（按你给的超参）
build_train_cmd() {
  local router="$1" data_npz="$2" out_dir="$3" dataset="$4"
  case "$router" in
    ffn)
      echo "${TRAIN_ROUTER[*]} --data_npz \"$data_npz\" --router ffn \
        --hidden_list 256,512 --depth_list 2,3 --dropout_list 0.1 \
        --lr_list 1e-3,3e-4 --wd_list 0.0,1e-4 \
        --epochs 25 --batch_size 512 --patience 5 \
        --out_dir \"$out_dir\""
      ;;
    linear)
      echo "${TRAIN_ROUTER[*]} --data_npz \"$data_npz\" --router linear \
        --lr_list 1e-3,3e-4,1e-4 --wd_list 0.0,1e-4 \
        --epochs 20 --batch_size 512 --patience 5 \
        --out_dir \"$out_dir\""
      ;;
    gmm)
      echo "${TRAIN_ROUTER[*]} --data_npz \"$data_npz\" --router gmm \
        --n_clusters_list 4,8,12 --out_dir \"$out_dir\""
      ;;
    kmeans)
      echo "${TRAIN_ROUTER[*]} --data_npz \"$data_npz\" --router kmeans \
        --n_clusters_list 4,8,12 --out_dir \"$out_dir\""
      ;;
    knn)
      echo "${TRAIN_ROUTER[*]} --data_npz \"$data_npz\" --router knn \
        --knn_k_list 5,10,20,25,30 --out_dir \"$out_dir\""
      ;;
    *)
      echo "未知 router: $router" >&2; return 1;;
  esac
}

# 为保证步骤2/3能用 best_router_{dataset}.pkl，这里创建软链
ensure_router_symlink() {
  local pkl_true="$1"   # best_{router}_{dataset}.pkl
  local pkl_link="$2"   # best_router_{dataset}.pkl
  local out_dir
  out_dir="$(dirname "$pkl_link")"

  # 已有软链/文件则返回
  if [[ -e "$pkl_link" ]]; then
    return 0
  fi

  # 优先使用指定的 pkl_true
  if [[ -e "$pkl_true" ]]; then
    ( cd "$out_dir" && ln -s "$(basename "$pkl_true")" "$(basename "$pkl_link")" ) \
      || cp -f "$pkl_true" "$pkl_link"
    echo "→ 已创建链接: $pkl_link -> $(basename "$pkl_true")"
    return 0
  fi

  # 兜底：在目录里找任意 best_*_{dataset}.pkl
  local dataset suffix
  suffix="${pkl_true##*_}"       # e.g. arceasy.pkl
  dataset="${suffix%.pkl}"       # arceasy
  local found
  found="$(ls "$out_dir"/best_*_"$dataset".pkl 2>/dev/null | head -n1 || true)"
  if [[ -n "$found" && -e "$found" ]]; then
    ln -s "$(basename "$found")" "$pkl_link" || cp -f "$found" "$pkl_link"
    echo "→ 已创建链接(兜底): $pkl_link -> $(basename "$found")"
    return 0
  fi

  return 1
}

########################################
#           简单参数解析（可选）       #
########################################
# 支持：
#   --force         → FORCE=1
#   --scan-only     → SCAN_ONLY=1
#   --dry-run       → DRY_RUN=1
#   --cuda=IDX      → CUDA_VISIBLE=IDX
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1; shift;;
    --scan-only) SCAN_ONLY=1; shift;;
    --dry-run) DRY_RUN=1; shift;;
    --cuda=*) CUDA_VISIBLE="${1#*=}"; shift;;
    *) echo "未知参数: $1"; exit 1;;
  esac
done

########################################
#                主体                  #
########################################

main() {
  maybe_set_cuda
  echo "=== START ==="
  echo "DATASETS: ${DATASETS[*]}"
  echo "WEAK: ${WEAK_MODELS[*]}"
  echo "STRONG: ${STRONG_MODELS[*]}"
  echo "ROUTERS: ${ROUTERS[*]}"
  echo "DRY_RUN=$DRY_RUN FORCE=$FORCE SCAN_ONLY=$SCAN_ONLY"
  echo

  for dataset in "${DATASETS[@]}"; do
    for weak in "${WEAK_MODELS[@]}"; do
      for strong in "${STRONG_MODELS[@]}"; do
        weak_s=$(sanitize "$weak")
        strong_s=$(sanitize "$strong")
        pair="${weak_s}-${strong_s}"

        data_npz="${DATA_ROOT}/${pair}/${dataset}.npz"
        if [[ ! -f "$data_npz" ]]; then
          echo "!! 缺少数据: $data_npz"
          continue
        fi

        echo
        echo "------------------------------------------------------------"
        echo ">> dataset=$dataset | pair=$pair"
        echo "------------------------------------------------------------"

        # 长度预测器
        wr_pt="${LENGTH_PRED_BASE}/${pair}/${dataset}/sf_words_regressor.pt"
        if [[ ! -f "$wr_pt" ]]; then
          echo "!! 缺少长度预测器: $wr_pt"
          continue
        fi

        for router in "${ROUTERS[@]}"; do
          # 训练输出目录：./work/{router}/{pair}
          out_dir="${WORK_ROOT}/${router}/${pair}"
          mkdir -p "$out_dir"

          # 训练产物：best_{router}_{dataset}.pkl
          true_pkl="${out_dir}/best_${router}_${dataset}.pkl"
          # 扫描期望：best_router_{dataset}.pkl（脚本会创建软链）
          link_pkl="${out_dir}/best_router_${dataset}.pkl"

          # 1) 训练不同 router（可跳过）
          if [[ "$SCAN_ONLY" -eq 1 ]]; then
            echo "⏭ 跳过训练（--scan-only）"
          else
            train_cmd=$(build_train_cmd "$router" "$data_npz" "$out_dir" "$dataset")
            if [[ -e "$true_pkl" && "$FORCE" -ne 1 ]]; then
              echo "✔ 跳过训练（已存在）: $true_pkl"
            else
              # shellcheck disable=SC2086
              run_cmd bash -lc "$train_cmd"
            fi
          fi

          # 确保软链存在（scan 依赖）
          if ! ensure_router_symlink "$true_pkl" "$link_pkl"; then
            echo "!! 未找到可用的 router pkl（缺少 $true_pkl 且目录下也无 best_*_${dataset}.pkl），跳过该组合"
            continue
          fi

          # 公共输出目录
          out_scan_dir="${WORK_ROOT}/${router}/auto_scan/${dataset}_len/${pair}"
          mkdir -p "$out_scan_dir"

          # 2) 运行 auto_scan_len_based.py
          maybe_run "${out_scan_dir}/valid/utility_scan_len_based_valid.csv" \
            "${SCAN_LEN[@]}" \
              --data_npz "$data_npz" \
              --router_pkl "$link_pkl" \
              --words_regressor_pt "$wr_pt" \
              --out_dir "$out_scan_dir" \
              --splits "$SPLITS" \
              --latency_predictor_pkl "$LAT_PRED_PKL" \
              --router_overhead_len "$ROUTER_OVERHEAD_LEN" \
              --router_overhead_ms "$ROUTER_OVERHEAD_MS" \
              --max_points "$MAX_POINTS"

        #   # 3) 运行 auto_scan_router_select_f1_len.py
        #   maybe_run "${out_scan_dir}/tradeoff_summary_F1LENplusTHR.csv" \
        #     "${SCAN_F1LEN[@]}" \
        #       --data_npz "$data_npz" \
        #       --router_pkl "$link_pkl" \
        #       --words_regressor_pt "$wr_pt" \
        #       --out_dir "$out_scan_dir" \
        #       --splits "$SPLITS" \
        #       --latency_predictor_pkl "$LAT_PRED_PKL" \
        #       --router_overhead_len "$ROUTER_OVERHEAD_LEN" \
        #       --router_overhead_ms "$ROUTER_OVERHEAD_MS" \
        #       --max_points "$MAX_POINTS"

          echo "✅ 完成：router=$router | dataset=$dataset | pair=$pair"
        done
      done
    done
  done

  echo
  echo "=== ALL DONE ==="
}

main "$@"
