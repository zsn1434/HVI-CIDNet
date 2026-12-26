#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_anchor.sh {train|resume|eval} {real|v1|syn} DATA OUT {relative|transport|consensus|all} [extra options]"
  echo "Optional environment: BG_SEED, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST"
  echo "For train only, set BG_RESPONSE to a Response checkpoint to warm-start every selected group."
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
  all) groups=(relative transport consensus) ;;
  relative|transport|consensus) groups=("$selection") ;;
  *) usage >&2; exit 2 ;;
esac

# Reject abbreviated argparse options and --flag=value overrides before starting any job.
for arg in "$@"; do
  if [[ $arg == --help || $arg == -h ]]; then usage; exit 0; fi
  flag=${arg%%=*}
  [[ $flag == --?* ]] || continue
  for fixed in --group --seed --train-dir --val-dir --out --checkpoint --resume --init --init-response --eval-protocol --gt-mean; do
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

if [[ -n ${BG_RESPONSE:-} ]]; then
  if [[ $action != train || ! -f $BG_RESPONSE ]]; then
    echo "BG_RESPONSE must name an existing checkpoint and is only valid for train: $BG_RESPONSE" >&2
    exit 2
  fi
  train_args+=(--init-response "$BG_RESPONSE")
fi
if [[ $action == resume ]]; then train_args+=(--resume); fi

for group in "${groups[@]}"; do
  run="$out/$dataset/seed_$seed/bg_anchor/$group"
  echo "[$action] $run" >&2
  if [[ $action == eval ]]; then
    args=(eval --val-dir "$test_dir" --checkpoint "$run/best.pt")
  else
    args=(train --train-dir "${BG_TRAIN:-$data/Train}" --val-dir "${BG_VAL:-$data/Val}"
          --out "$run" --epochs "$epochs" --lr 0.0001 --eval-every 10
          --hvi-weight 1 --perceptual-weight 0.01 "${train_args[@]}")
  fi
  "${BG_PYTHON:-python}" -m experiments.bg_anchor "${args[@]}" --group "$group" --seed "$seed" "${protocol[@]}" "$@"
done
