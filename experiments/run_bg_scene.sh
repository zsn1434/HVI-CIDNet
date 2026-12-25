#!/usr/bin/env bash
set -euo pipefail

main=(i2_additive scene_rgb scene_hvi)
controls=(i2_additive scalar_rgb cnn_rgb scene_rgb scene_hvi)
placement=(scene_rgb scene_i scene_hv scene_hvi)
all=("${controls[@]}" scene_i scene_hv)

usage() {
  echo "Usage: bash experiments/run_bg_scene.sh {train|resume|eval} {real|v1|syn} DATA OUT GROUP [extra options]"
  echo "Select one group or a set below. The all set runs each group once."
  echo "  main       ${main[*]}"
  echo "  controls   ${controls[*]}"
  echo "  placement  ${placement[*]}"
  echo "Optional environment: BG_SEED, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST"
  echo "Use BG_APPLY=rgb|i|hv|hvi to change placement at eval for scene_* groups only."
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
  main) groups=("${main[@]}") ;;
  controls) groups=("${controls[@]}") ;;
  placement) groups=("${placement[@]}") ;;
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
  for fixed in --group --seed --train-dir --val-dir --out --checkpoint --resume --init --eval-protocol --gt-mean --apply-at; do
    if [[ $fixed == "$flag"* ]]; then
      echo "The launcher sets $fixed. Remove $arg and use the group or environment settings." >&2
      exit 2
    fi
  done
done

# Check the whole set before launching any jobs, and keep the source checkpoint unchanged.
apply=${BG_APPLY:-}
if [[ -n $apply ]]; then
  if [[ $action != eval || ! $apply =~ ^(rgb|i|hv|hvi)$ ]]; then
    echo "BG_APPLY must be rgb, i, hv or hvi and can only be used with eval." >&2
    exit 2
  fi
  for group in "${groups[@]}"; do
    if [[ $group != scene_* ]]; then
      echo "Choose a scene_* group or the placement set when setting BG_APPLY." >&2
      exit 2
    fi
  done
fi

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
  run="$out/$dataset/seed_$seed/bg_scene/$group"
  echo "[$action] $run" >&2
  if [[ $action == eval ]]; then
    args=(eval --val-dir "$test_dir" --checkpoint "$run/best.pt")
    if [[ -n $apply ]]; then args+=(--apply-at "$apply"); fi
  else
    args=(train --train-dir "${BG_TRAIN:-$data/Train}" --val-dir "${BG_VAL:-$data/Val}"
          --out "$run" --epochs "$epochs" --lr 0.0001 --eval-every 10
          --hvi-weight 1 --perceptual-weight 0.01 "${train_args[@]}")
  fi
  "${BG_PYTHON:-python}" -m experiments.bg_scene "${args[@]}" --group "$group" --seed "$seed" "${protocol[@]}" "$@"
done
