#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_hue.sh {train|resume|eval} {real|v1|syn} DATA OUT GROUP [extra options]"
  echo "GROUP: hue_joint, i2_no_obs, i2_additive, both (first two), all (all three)"
  echo "Extra options such as --hue-weight are forwarded to the Python entry point."
  echo "Optional environment: BG_SEED, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 5 )); then usage >&2; exit 2; fi
action=$1
dataset=$2
data=$3
out=$4
selection=$5
shift 5
case "$action" in train|resume|eval) ;; *) usage >&2; exit 2 ;; esac
groups=(hue_joint i2_no_obs)
case "$selection" in
  both) ;;
  all) groups+=(i2_additive) ;;
  hue_joint|i2_no_obs|i2_additive) groups=("$selection") ;;
  *) usage >&2; exit 2 ;;
esac

# Also reject abbreviations and --flag=value spellings of managed arguments.
for arg in "$@"; do
  if [[ $arg == --help || $arg == -h ]]; then usage; exit 0; fi
  flag=${arg%%=*}
  [[ $flag == --?* ]] || continue
  for fixed in --group --seed --train-dir --val-dir --out --checkpoint --resume --init --eval-protocol --gt-mean; do
    if [[ $fixed == "$flag"* ]]; then
      echo "The launcher sets $fixed. Remove $arg and use the group or environment settings." >&2
      exit 2
    fi
  done
done

seed=${BG_SEED:-1140625143}
test_dir=${BG_TEST:-$data/Test}
epochs=1500
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    protocol=(--eval-protocol lolv2-real) ;;
  v1)
    train_args=(--crop 256 --batch-size 8)
    protocol=(--eval-protocol lolv1 --gt-mean)
    if [[ -z ${BG_TEST:-} && -d "$data/eval15" ]]; then test_dir="$data/eval15"; fi ;;
  syn)
    epochs=500
    train_args=(--crop 0 --batch-size 1)
    protocol=(--eval-protocol plain) ;;
  *) usage >&2; exit 2 ;;
esac
if [[ $action == resume ]]; then train_args+=(--resume); fi

for group in "${groups[@]}"; do
  run="$out/$dataset/seed_$seed/bg_hue/$group"
  echo "[$action] $run" >&2
  if [[ $action == eval ]]; then
    args=(eval --val-dir "$test_dir" --checkpoint "$run/best.pt")
  else
    args=(train --train-dir "${BG_TRAIN:-$data/Train}" --val-dir "${BG_VAL:-$data/Val}"
          --out "$run" --epochs "$epochs" --lr 0.0001 --eval-every 10
          --hvi-weight 1 --perceptual-weight 0.01 "${train_args[@]}")
  fi
  "${BG_PYTHON:-python}" -m experiments.bg_hue "${args[@]}" --group "$group" --seed "$seed" "${protocol[@]}" "$@"
done
