#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_hue_retrieval.sh {train|resume|eval} {real|v1|syn} DATA OUT {retrieve|shared|decoder|all} [extra options]"
  echo "Optional environment: BG_SEED, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST"
  echo "Training uses BG_VAL or DATA/Val when available. Evaluation uses best.pt or falls back to latest.pt."
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 5 )); then usage >&2; exit 2; fi
action=$1 dataset=$2 data=$3 out=$4 selection=$5
shift 5
case "$action" in train|resume|eval) ;; *) usage >&2; exit 2 ;; esac
case "$selection" in
  all) groups=(retrieve shared decoder) ;;
  retrieve|shared|decoder) groups=("$selection") ;;
  *) usage >&2; exit 2 ;;
esac

# Argparse also accepts abbreviations and --flag=value.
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
train_dir=${BG_TRAIN:-$data/Train}
test_dir=${BG_TEST:-$data/Test}
epochs=1500
interval=10
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    protocol=(--eval-protocol lolv2-real)
    interval=1 ;;
  v1)
    train_args=(--crop 256 --batch-size 8)
    protocol=(--eval-protocol lolv1 --gt-mean)
    if [[ -z ${BG_TRAIN:-} && -d "$data/our485" ]]; then train_dir="$data/our485"; fi
    if [[ -z ${BG_TEST:-} && -d "$data/eval15" ]]; then test_dir="$data/eval15"; fi ;;
  syn)
    train_args=(--crop 0 --batch-size 1)
    protocol=(--eval-protocol plain)
    epochs=500 ;;
  *) usage >&2; exit 2 ;;
esac

if [[ $action != eval ]]; then
  if [[ -n ${BG_VAL:-} || -d "$data/Val" ]]; then
    val_dir=${BG_VAL:-$data/Val}
    for split in "$train_dir" "$test_dir"; do
      if [[ $val_dir == "$split" || $val_dir -ef $split ]]; then
        echo "Warning: validation overlaps $split. Best scores will not be independent." >&2
      fi
    done
    train_args+=(--val-dir "$val_dir")
  else
    echo "No Val directory. Saving latest.pt without selecting on Test." >&2
  fi
  if [[ $action == resume ]]; then train_args+=(--resume); fi
fi

for group in "${groups[@]}"; do
  run="$out/$dataset/seed_$seed/bg_hue_retrieval/$group"
  echo "[$action] $run" >&2
  if [[ $action == eval ]]; then
    checkpoint="$run/best.pt"
    if [[ ! -f $checkpoint ]]; then checkpoint="$run/latest.pt"; fi
    args=(eval --val-dir "$test_dir" --checkpoint "$checkpoint")
  else
    args=(train --train-dir "$train_dir" --out "$run" --epochs "$epochs" --lr 0.0001
          --eval-every "$interval" --hvi-weight 1 --perceptual-weight 0.01 "${train_args[@]}")
  fi
  "${BG_PYTHON:-python}" -m experiments.bg_hue_retrieval "${args[@]}" --group "$group" --seed "$seed" "${protocol[@]}" "$@"
done
