#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_response_scratch.sh {train|resume|eval} {real|v1|syn} DATA_DIR OUT_DIR {fixed|online|offline} {off|global|gain|joint|shuffle|all-lca} [extra options]"
  echo "Fixed builds once after warmup. Online refreshes periodically. Both start with an empty bank."
  echo "Offline uses BG_BANK or the bank built by run_bg_response_memory.sh."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 6 )); then usage >&2; exit 2; fi
action=$1
dataset=$2
data=$3
out=$4
source=$5
mode=$6
shift 6
python_bin=${BG_PYTHON:-python}
seed=${BG_SEED:-1140625143}
run="$out/$dataset/response_scratch/seed_$seed/$source/${BG_RUN:-$mode}"
train=${BG_TRAIN:-$data/Train}
val=${BG_VAL:-$data/Val}
test=${BG_TEST:-$data/Test}

case "$mode" in
  off|global|gain|joint|shuffle) ;;
  all-lca) [[ $source == online ]] || { usage >&2; exit 2; } ;;
  *) usage >&2; exit 2 ;;
esac
memory=()
case "$source" in
  offline)
    module=experiments.bg_local_response_memory
    if [[ $mode != off ]]; then
      memory=(--bank "${BG_BANK:-$out/$dataset/response_memory/seed_$seed/bank.pt}")
    fi ;;
  fixed|online)
    module=experiments.bg_local_response_online
    if [[ $mode == all-lca ]]; then module=experiments.bg_local_response_all_lca; fi
    if [[ $source == fixed && $action != eval ]]; then memory=(--online-refresh 0); fi ;;
  *) usage >&2; exit 2 ;;
esac
for arg in "$@"; do
  if [[ $source == fixed && ${arg%%=*} == --online-refresh ]]; then
    echo "Use online for a custom refresh interval." >&2
    exit 2
  fi
  case "${arg%%=*}" in
    --init*|--resume|--bank|--memory-mode)
      echo "Scratch launcher controls initialization, resume, bank and mode. Remove $arg." >&2
      exit 2 ;;
  esac
done
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --epochs 1500 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    protocol=(--eval-protocol lolv2-real) ;;
  v1)
    train_args=(--crop 256 --batch-size 8 --epochs 1500)
    protocol=(--eval-protocol lolv1 --gt-mean)
    if [[ -z ${BG_TEST:-} && -d "$data/eval15" ]]; then test="$data/eval15"; fi ;;
  syn)
    train_args=(--crop 0 --batch-size 1 --epochs 500)
    protocol=(--eval-protocol plain) ;;
  *) usage >&2; exit 2 ;;
esac
case "$action" in
  train|resume)
    if [[ $action == resume ]]; then train_args+=(--resume); fi
    exec "$python_bin" -m "$module" train --train-dir "$train" --val-dir "$val" \
      --out "$run" --memory-mode "$mode" "${memory[@]}" --seed "$seed" \
      --eval-every 10 --lr 0.0001 --hvi-weight 1 --perceptual-weight 0.01 \
      --intensity-order 2 --beta-mode image --local-mode joint "${train_args[@]}" "${protocol[@]}" "$@" ;;
  eval)
    exec "$python_bin" -m "$module" eval --val-dir "$test" --checkpoint "${BG_CHECKPOINT:-$run/best.pt}" \
      --seed "$seed" "${protocol[@]}" "${memory[@]}" "$@" ;;
  *) usage >&2; exit 2 ;;
esac
