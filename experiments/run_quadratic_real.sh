#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_quadratic_real.sh {train|resume|eval} REAL_DIR OUT_DIR {bg|bg_quadratic|g1|g2|g3|g4|g5} [extra arguments]"
  echo "Set BG_SEED to select the seed directory. Defaults to 1140625143."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 4 )); then usage >&2; exit 2; fi

action=$1
real=$2
seed=${BG_SEED:-1140625143}
group=$4
out="$3/$group/seed_$seed"
shift 4
variant_args=()
case "$group" in
  bg|bg_quadratic) module="experiments.$group" ;;
  g[1-5]) module=experiments.hvi_joint; variant_args=(--group "$group" --diagnose-every 10) ;;
  *) usage >&2; exit 2 ;;
esac
case "$action" in
  train|resume)
    if [[ ! -d "$real/Train" || ! -d "$real/Val" ]]; then
      echo "Need separate Train and Val directories under $real" >&2
      exit 2
    fi
    if [[ "$action" == resume ]]; then variant_args+=(--resume); fi
    exec "${BG_PYTHON:-python}" -m "$module" train \
      --train-dir "$real/Train" --val-dir "$real/Val" \
      --crop 0 --batch-size 1 --epochs 1500 --eval-every 10 --lr 0.0001 \
      --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01 \
      --eval-protocol lolv2-real "${variant_args[@]}" "$@" --seed "$seed" --out "$out"
    ;;
  eval)
    exec "${BG_PYTHON:-python}" -m "$module" eval --val-dir "$real/Test" \
      --checkpoint "$out/best.pt" --eval-protocol lolv2-real "$@"
    ;;
  *) usage >&2; exit 2 ;;
esac
