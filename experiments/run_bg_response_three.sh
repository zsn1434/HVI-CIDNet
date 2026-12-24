#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_response_three.sh {train|resume|eval} {real|v1|syn} DATA OUT {warm_lca2|online_lca2|online_all_lca} [extra options]"
  echo "All groups build and refresh their own memory. Only a fresh warm_lca2 run needs BG_RESPONSE."
  echo "Optional: SCENE_MAP, BG_SEED, BG_RUN, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST, BG_CHECKPOINT"
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 5 )); then usage >&2; exit 2; fi
action=$1
dataset=$2
data=$3
out=$4
group=$5
shift 5
case "$action" in train|resume|eval) ;; *) usage >&2; exit 2 ;; esac
case "$group" in
  warm_lca2|online_lca2) mode=lca2 ;;
  online_all_lca) mode=all-lca ;;
  warm_global|online_global)
    echo "The old $group group is not part of this dynamic comparison. Use ${group%_global}_lca2 for a new run." >&2
    exit 2 ;;
  *) usage >&2; exit 2 ;;
esac

# Protect the comparison even when argparse accepts abbreviated flags.
for arg in "$@"; do
  if [[ $arg == --help || $arg == -h ]]; then usage; exit 0; fi
  flag=${arg%%=*}
  [[ $flag == --?* ]] || continue
  for fixed in --memory-mode --init-bg-local-response --resume --bank --scene-map \
               --train-dir --val-dir --out --checkpoint --seed --local-mode --response-mode --beta-mode; do
    if [[ $fixed == "$flag"* ]]; then
      echo "The launcher sets $fixed. Remove $arg and use the group or environment settings." >&2
      exit 2
    fi
  done
done

python_bin=${BG_PYTHON:-python}
module=experiments.bg_local_response_all_lca
seed=${BG_SEED:-1140625143}
run="$out/three_dynamic/$dataset/seed_$seed/${BG_RUN:-$group}"
test=${BG_TEST:-$data/Test}
epochs=1500
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    protocol=(--eval-protocol lolv2-real) ;;
  v1)
    train_args=(--crop 256 --batch-size 8)
    protocol=(--eval-protocol lolv1 --gt-mean)
    if [[ -z ${BG_TEST:-} && -d "$data/eval15" ]]; then test="$data/eval15"; fi ;;
  syn)
    epochs=500
    train_args=(--crop 0 --batch-size 1)
    protocol=(--eval-protocol plain) ;;
  *) usage >&2; exit 2 ;;
esac
if [[ $action == eval ]]; then
  exec "$python_bin" -m "$module" eval --val-dir "$test" --checkpoint "${BG_CHECKPOINT:-$run/best.pt}" \
    --memory-mode "$mode" --seed "$seed" "${protocol[@]}" "$@"
fi

if [[ $group == warm_lca2 ]]; then
  schedule=(--epochs 100 --lr 0.00001 --eval-every 5 --online-warmup 0 --online-ramp 1 --online-refresh 50)
  if [[ $action == train ]]; then
    teacher=${BG_RESPONSE:-$out/$dataset/response/seed_$seed/best.pt}
    if [[ ! -f $teacher ]]; then
      echo "Missing Response checkpoint: $teacher. Set BG_RESPONSE to the trained Response checkpoint." >&2
      exit 2
    fi
    train_args+=(--init-bg-local-response "$teacher")
  fi
else
  schedule=(--epochs "$epochs" --lr 0.0001 --eval-every 10)
fi
if [[ $action == resume ]]; then train_args+=(--resume); fi
if [[ -n ${SCENE_MAP:-} ]]; then train_args+=(--scene-map "$SCENE_MAP"); fi
exec "$python_bin" -m "$module" train --train-dir "${BG_TRAIN:-$data/Train}" --val-dir "${BG_VAL:-$data/Val}" \
  --out "$run" --memory-mode "$mode" --seed "$seed" --hvi-weight 1 --perceptual-weight 0.01 \
  --intensity-order 2 --beta-mode image --local-mode joint "${schedule[@]}" "${train_args[@]}" "${protocol[@]}" "$@"
