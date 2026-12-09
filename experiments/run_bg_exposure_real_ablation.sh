#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash experiments/run_bg_exposure_real_ablation.sh {train|resume|eval} REAL_DIR OUT_DIR [GROUP ...]

Default groups: full fixed_max shared_beta mean_views no_encoder_sharing bilinear coarse_only
Full module removals: no_heads no_observations no_beta
Optional detail group: fine_only
HELP
}

if [[ ${1:-} == --help ]]; then
  usage
  exit 0
fi
if (( $# < 3 )); then
  usage >&2
  exit 2
fi

action=$1
real=$2
out=$3
shift 3

case "$action" in
  train|resume) required_splits=(Train Val) ;;
  eval) required_splits=(Test) ;;
  *) usage >&2; exit 2 ;;
esac
for split in "${required_splits[@]}"; do
  if [[ ! -d "$real/$split" ]]; then
    printf 'Missing split: %s\n' "$real/$split" >&2
    exit 2
  fi
done

if (( $# == 0 )); then
  set -- full fixed_max shared_beta mean_views no_encoder_sharing bilinear coarse_only
fi
for group; do
  case "$group" in
    full|fixed_max|shared_beta|mean_views|no_encoder_sharing|bilinear|coarse_only|fine_only|no_heads|no_observations|no_beta) ;;
    *) printf 'Unknown BG Exposure group: %s\n' "$group" >&2; exit 2 ;;
  esac
  if [[ "$action" == eval && ! -f "$out/$group/best.pt" ]]; then
    printf 'Missing checkpoint: %s\n' "$out/$group/best.pt" >&2
    exit 2
  fi
done

python_bin=${BG_PYTHON:-python}
training_args=(
  --train-dir "$real/Train" --val-dir "$real/Val"
  --crop "${BG_CROP:-400}" --batch-size "${BG_BATCH_SIZE:-8}"
  --epochs "${BG_EPOCHS:-1500}" --eval-every "${BG_EVAL_EVERY:-10}"
  --workers "${BG_WORKERS:-4}" --seed "${BG_SEED:-42}" --lr 0.0001
  --l1-weight 0 --ssim-weight 0 --edge-weight 0 --hvi-weight 1 --perceptual-weight 0.01
  --region-mean-weight 0.1 --affinity-weight 0.01 --affinity-temperature 0.05
)
if [[ "$action" == resume ]]; then
  training_args+=(--resume)
fi

for group; do
  printf '\nBG Exposure Real %s %s\n' "$action" "$group"
  if [[ "$action" == eval ]]; then
    "$python_bin" -m experiments.bg_exposure eval --checkpoint "$out/$group/best.pt" \
      --val-dir "$real/Test" --eval-protocol lolv2-real --lpips
    continue
  fi
  ablation=()
  if [[ "$group" != full ]]; then
    ablation=(--ablation "$group")
  fi
  "$python_bin" -m experiments.bg_exposure train "${training_args[@]}" "${ablation[@]}" \
    --out "$out/$group" --eval-protocol lolv2-real
done
