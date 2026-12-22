#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_local_guides.sh {train|resume|eval|inspect} {real|v1|syn} DATA_DIR OUT_DIR {structure|response|baseline} [extra options]"
  echo "Optional: BG_SEED, BG_RUN, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST, BG_CHECKPOINT"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 5 )); then usage >&2; exit 2; fi

action=$1
dataset=$2
data=$3
seed=${BG_SEED:-1140625143}
out="$4/$dataset/${BG_RUN:-$5}/seed_$seed"
python_bin=${BG_PYTHON:-python}
ckpt=${BG_CHECKPOINT:-$out/best.pt}
train_dir=${BG_TRAIN:-$data/Train}
val_dir=${BG_VAL:-$data/Val}
test_dir=${BG_TEST:-$data/Test}
case "$5" in
  baseline) module=experiments.bg_local ;;
  structure|response) module="experiments.bg_local_$5" ;;
  *) usage >&2; exit 2 ;;
esac
shift 5
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --epochs 1500 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    eval_args=(--eval-protocol lolv2-real) ;;
  v1)
    train_args=(--crop 256 --batch-size 8 --epochs 1500)
    eval_args=(--eval-protocol lolv1 --gt-mean)
    if [[ -z ${BG_TEST:-} && -d "$data/eval15" ]]; then test_dir=$data/eval15; fi ;;
  syn)
    train_args=(--crop 0 --batch-size 1 --epochs 500)
    eval_args=(--eval-protocol plain) ;;
  *) usage >&2; exit 2 ;;
esac
case "$action" in
  train|resume)
    if [[ $action == resume ]]; then train_args+=(--resume); fi
    exec "$python_bin" -m "$module" train --train-dir "$train_dir" --val-dir "$val_dir" \
      --out "$out" --seed "$seed" --eval-every 10 --lr 0.0001 --hvi-weight 1 --perceptual-weight 0.01 \
      --intensity-order 2 --beta-mode image --local-mode joint "${train_args[@]}" "${eval_args[@]}" "$@" ;;
  eval)
    exec "$python_bin" -m "$module" eval --val-dir "$test_dir" --checkpoint "$ckpt" \
      --seed "$seed" "${eval_args[@]}" "$@" ;;
  inspect)
    exec "$python_bin" -m experiments.bg_local_analysis --val-dir "$val_dir" --checkpoint "$ckpt" \
      --out "$out/inspection.json" --eval-protocol "${eval_args[1]}" "$@" ;;
  *) usage >&2; exit 2 ;;
esac
