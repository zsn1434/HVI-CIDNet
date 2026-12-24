#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "bash experiments/run_bg_response_memory.sh build DATASET DATA_DIR OUT_DIR [--global-only] [builder options]"
  echo "bash experiments/run_bg_response_memory.sh {train|resume|eval} DATASET DATA_DIR OUT_DIR {off|global|gain|joint|shuffle} [options]"
  echo "DATASET is real, v1 or syn. Set BG_RESPONSE to the frozen bg_local_response checkpoint."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 4 )); then usage >&2; exit 2; fi
action=$1
dataset=$2
data=$3
out=$4
shift 4
python_bin=${BG_PYTHON:-python}
seed=${BG_SEED:-1140625143}
teacher=${BG_RESPONSE:-$out/$dataset/response/seed_$seed/best.pt}
root="$out/$dataset/response_memory/seed_$seed"
bank=${BG_BANK:-$root/bank.pt}
train=${BG_TRAIN:-$data/Train}
val=${BG_VAL:-$data/Val}
test=${BG_TEST:-$data/Test}
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    protocol=(--eval-protocol lolv2-real) ;;
  v1)
    train_args=(--crop 256 --batch-size 8)
    protocol=(--eval-protocol lolv1 --gt-mean)
    if [[ -z ${BG_TEST:-} && -d "$data/eval15" ]]; then test="$data/eval15"; fi ;;
  syn)
    train_args=(--crop 0 --batch-size 1)
    protocol=(--eval-protocol plain) ;;
  *) usage >&2; exit 2 ;;
esac
if [[ $action == build ]]; then
  exec "$python_bin" -m experiments.build_response_bank --checkpoint "$teacher" \
    --train-dir "$train" --output "$bank" "$@"
fi
mode=${1:-}
case "$mode" in
  off) memory=() ;;
  global|gain|joint|shuffle) memory=(--bank "$bank") ;;
  *) usage >&2; exit 2 ;;
esac
shift
run="$root/${BG_RUN:-$mode}"
case "$action" in
  train|resume)
    init=(--init-bg-local-response "$teacher")
    if [[ $action == resume ]]; then init=(--resume); fi
    exec "$python_bin" -m experiments.bg_local_response_memory train --train-dir "$train" \
      --val-dir "$val" --out "$run" --memory-mode "$mode" "${memory[@]}" "${init[@]}" \
      --lr 0.00001 --epochs 100 --eval-every 5 --seed "$seed" "${train_args[@]}" "${protocol[@]}" "$@" ;;
  eval)
    exec "$python_bin" -m experiments.bg_local_response_memory eval --val-dir "$test" \
      --checkpoint "${BG_CHECKPOINT:-$run/best.pt}" "${protocol[@]}" "${memory[@]}" "$@" ;;
  *) usage >&2; exit 2 ;;
esac
