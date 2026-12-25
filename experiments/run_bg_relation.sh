#!/usr/bin/env bash
set -euo pipefail

brightness=(max_additive y_additive i2_additive shared_y_additive adaptive_y_additive)
i2_heads=(i2_coarse i2_fine i2_joint)
y_heads=(y_coarse y_joint)
priors=(ring_y_additive smooth_y_additive ring_ay_additive)
all=("${brightness[@]}" "${i2_heads[@]}" "${y_heads[@]}" "${priors[@]}")

usage() {
  echo "Usage: bash experiments/run_bg_relation.sh {train|resume|eval} {real|v1|syn} DATA OUT GROUP [extra options]"
  echo "Select one group or a set below. The all set runs each group once."
  echo "  main       i2_additive i2_coarse i2_joint"
  echo "  factorial  i2_additive ${i2_heads[*]}"
  echo "  brightness ${brightness[*]}"
  echo "  prior      y_additive ${priors[*]}"
  echo "  y          y_additive ${y_heads[*]}"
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
case "$selection" in
  main) groups=(i2_additive i2_coarse i2_joint) ;;
  factorial) groups=(i2_additive "${i2_heads[@]}") ;;
  brightness) groups=("${brightness[@]}") ;;
  prior) groups=(y_additive "${priors[@]}") ;;
  y) groups=(y_additive "${y_heads[@]}") ;;
  all) groups=("${all[@]}") ;;
  *)
    groups=()
    for group in "${all[@]}"; do
      if [[ $selection == "$group" ]]; then groups=("$group"); break; fi
    done
    if (( ${#groups[@]} == 0 )); then usage >&2; exit 2; fi ;;
esac

# Argparse accepts abbreviations and --flag=value. Neither may change a run's identity.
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
if [[ ! $seed =~ ^[0-9]+$ ]]; then echo "BG_SEED must be a nonnegative integer" >&2; exit 2; fi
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
  run="$out/$dataset/seed_$seed/bg_relation/$group"
  echo "[$action] $run" >&2
  if [[ $action == eval ]]; then
    args=(eval --val-dir "$test_dir" --checkpoint "$run/best.pt")
  else
    args=(train --train-dir "${BG_TRAIN:-$data/Train}" --val-dir "${BG_VAL:-$data/Val}"
          --out "$run" --epochs "$epochs" --lr 0.0001 --eval-every 10
          --hvi-weight 1 --perceptual-weight 0.01 "${train_args[@]}")
  fi
  "${BG_PYTHON:-python}" -m experiments.bg_relation "${args[@]}" --group "$group" --seed "$seed" "${protocol[@]}" "$@"
done
