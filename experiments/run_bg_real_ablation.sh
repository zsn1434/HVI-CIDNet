#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'HELP'
Usage: bash experiments/run_bg_real_ablation.sh {train|resume|eval} REAL_DIR OUT_DIR [GROUP ...]

Default groups: full ay_control encoder_only decoder_only uniform_edges blind_skip
                no_heads coarse_only fine_only
Optional groups: beta_shared beta_max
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
  set -- full ay_control encoder_only decoder_only uniform_edges blind_skip no_heads coarse_only fine_only
fi

for group; do
  case "$group" in
    full|ay_control|encoder_only|decoder_only|uniform_edges|blind_skip|no_heads|coarse_only|fine_only|beta_shared|beta_max) ;;
    *) printf 'Unknown BG group: %s\n' "$group" >&2; exit 2 ;;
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
)
if [[ "$action" == resume ]]; then
  training_args+=(--resume)
elif [[ "$action" == train && -n "${BG_INIT_AF_WIDE:-}" ]]; then
  training_args+=(--init-af-wide "$BG_INIT_AF_WIDE")
fi

for group; do
  printf '\nBG Real %s %s\n' "$action" "$group"
  if [[ "$action" == eval ]]; then
    "$python_bin" -m experiments.bg eval --checkpoint "$out/$group/best.pt" \
      --val-dir "$real/Test" --eval-protocol lolv2-real --lpips
    continue
  fi
  case "$group" in
    full) switches=() ;;
    ay_control) switches=(--ay-encoder --ay-decoder) ;;
    encoder_only) switches=(--ay-decoder) ;;
    decoder_only) switches=(--ay-encoder) ;;
    uniform_edges) switches=(--uniform-edges) ;;
    blind_skip) switches=(--blind-skip) ;;
    no_heads) switches=(--no-coarse-head --no-fine-head) ;;
    coarse_only) switches=(--no-fine-head) ;;
    fine_only) switches=(--no-coarse-head) ;;
    beta_shared) switches=(--beta-mode shared) ;;
    beta_max) switches=(--beta-mode max) ;;
  esac
  "$python_bin" -m experiments.bg train "${training_args[@]}" "${switches[@]}" \
    --out "$out/$group" --eval-protocol lolv2-real
done
