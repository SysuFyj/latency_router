#!/usr/bin/env bash
# run_auto_scan_all.sh
# 用同一参数扫描 gsm / arceasy / musr / mmlu 四个数据集

set -euo pipefail

PY=python
SCRIPT=auto_scan_router.py

# 固定参数（除了 data_npz / out_dir 之外）
ROUTER_PKL="work/knn/best_router_all.pkl"
SPLITS="valid,test"
ROUTER_OVERHEAD_MS="3.0"
REWARD_CORRECT="10.0"
EDGE_TOL="1e-5"
MAX_POINTS="2500"
LAT_PRED_PKL="./work/latency_pair_all.pkl"

# 数据集到文件名的映射（根据你的命名习惯改这里即可）
declare -A NPZ_MAP=(
  [gsm]="data/gsm.npz"
  [arceasy]="data/arceasy.npz"   # 如果你是 data/arc_easy.npz，就改成那个
  [musr]="data/musr.npz"
  [mmlu]="data/mmlu.npz"
)

# 1) 基础检查
[[ -f "${SCRIPT}" ]] || { echo "找不到 ${SCRIPT}"; exit 1; }
[[ -f "${ROUTER_PKL}" ]] || { echo "找不到 ${ROUTER_PKL}"; exit 1; }
[[ -f "${LAT_PRED_PKL}" ]] || { echo "找不到 ${LAT_PRED_PKL}"; exit 1; }

# 2) 逐个数据集执行
for ds in gsm arceasy musr mmlu; do
  data_npz="${NPZ_MAP[$ds]}"
  out_dir="work/knn/auto_scan/all_${ds}_lp"
  log="${out_dir}/run.log"

  [[ -f "${data_npz}" ]] || { echo "数据不存在: ${data_npz}（请检查路径/文件名）"; exit 1; }
  mkdir -p "${out_dir}"

  echo "==== 开始 ${ds} ===="
  echo "日志: ${log}"

  set -x
  ${PY} "${SCRIPT}" \
    --data_npz "${data_npz}" \
    --router_pkl "${ROUTER_PKL}" \
    --splits "${SPLITS}" \
    --router_overhead_ms "${ROUTER_OVERHEAD_MS}" \
    --reward_correct "${REWARD_CORRECT}" \
    --edge_tol "${EDGE_TOL}" \
    --max_points "${MAX_POINTS}" \
    --latency_predictor_pkl "${LAT_PRED_PKL}" \
    --out_dir "${out_dir}" \
    2>&1 | tee "${log}"
  set +x

  echo "==== 完成 ${ds}（输出目录：${out_dir}）===="
done

echo "✅ 全部完成。"
