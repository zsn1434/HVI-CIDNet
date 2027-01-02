#!/usr/bin/env bash
set -euo pipefail

# These families share data splits, protocols and resume logic, but never output paths.
if [[ ${1:-} == --fine ]]; then
  shift
  variant=bg_hue_fine
  groups=(split bilateral selective)
elif [[ ${1:-} == --refine ]]; then
  shift
  variant=bg_hue_refine
  groups=(dual_chroma selective_direction exposure_consistency scene_selective)
elif [[ ${1:-} == --consistency ]]; then
  shift
  variant=bg_hue_consistency
  groups=(scene_b consistent)
elif [[ ${1:-} == --direction ]]; then
  shift
  variant=bg_hue_direction
  groups=(protect decompose decision)
else
  variant=bg_hue_reconstruction
  groups=(multiscale_exposure frequency_chroma bilateral_mapping progressive_decoder exposure_chroma)
fi

usage() {
  echo "Usage: bash experiments/run_$variant.sh {train|resume|eval} {real|v1|syn} DATA OUT {all|GROUP} [options]"
  echo "Groups: ${groups[*]}. The alias lolv1 uses the v1 output directory."
  echo "New runs only: --init-i2-hue PATH (i2_hue_residual) or --init PATH (original CIDNet)."
  if [[ $variant == bg_hue_fine ]]; then
    echo "Optional: --calibration-only with --init-i2-hue on a new run, --readout {original|fixed075|learned} at eval."
  elif [[ $variant == bg_hue_refine ]]; then
    echo "all includes exposure_consistency on Real only. Explicit selection requires repeated training GTs."
    echo "Optional: --exposure-weight FLOAT. Eval: --readout (see README for per-group options)."
  elif [[ $variant == bg_hue_consistency ]]; then
    echo "Optional: --calibration-only with --init-i2-hue on a new run. Eval: --readout {model|scene|no_margin|original|fixed075}."
  elif [[ $variant == bg_hue_direction ]]; then
    echo "Optional: --prior-weight FLOAT for all groups, --decision-weight FLOAT for decision."
  fi
  echo "resume all resumes existing groups. Repeat any warm start for the groups yet to start."
  echo "Optional environment: BG_SEED, BG_PYTHON, BG_TRAIN, BG_VAL, BG_TEST, DRY_RUN=1"
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# < 5 )); then usage >&2; exit 2; fi
action=$1 dataset=$2 data=$3 out=$4 selection=$5
shift 5
case "$action" in train|resume|eval) ;; *) usage >&2; exit 2 ;; esac
if [[ $selection != all ]]; then
  [[ $selection != *' '* && " ${groups[*]} " == *" $selection "* ]] || { usage >&2; exit 2; }
  groups=("$selection")
elif [[ $variant == bg_hue_refine && $dataset != real ]]; then
  echo "all on $dataset runs the three color groups. Select exposure_consistency explicitly for repeated GTs." >&2
  groups=(dual_chroma selective_direction scene_selective)
fi

# Keep initialization separate so that a resumed serial run only uses it for fresh groups.
warm=()
extra=()
while (( $# )); do
  flag=${1%%=*}
  case "$flag" in
    --help|-h) usage; exit 0 ;;
    --init-i2-hue|--init)
      if [[ $action == eval || ( $action == resume && $selection != all ) || ${#warm[@]} -gt 0 ]]; then
        echo "Specify at most one warm start for train or resume all." >&2; exit 2
      fi
      if [[ $1 == *=* ]]; then
        path=${1#*=}
      else
        shift
        path=${1:-}
      fi
      if [[ -z $path || $path == --* ]]; then echo "$flag needs a checkpoint path" >&2; exit 2; fi
      warm=("$flag" "$path") ;;
    --?*)
      # Reject abbreviated overrides as well as --flag=value.
      for fixed in --group --seed --train-dir --val-dir --out --checkpoint --resume --init-i2-hue --eval-protocol --gt-mean; do
        if [[ $fixed == "$flag"* ]]; then
          echo "Unsupported override $1. Check the launcher options with --help." >&2; exit 2
        fi
      done
      extra+=("$1") ;;
    *) extra+=("$1") ;;
  esac
  shift
done

seed=${BG_SEED:-1140625143}
if [[ ! $seed =~ ^[0-9]+$ ]]; then echo "BG_SEED must be a nonnegative integer" >&2; exit 2; fi
if [[ ! ${DRY_RUN:-0} =~ ^[01]$ ]]; then echo "DRY_RUN must be 0 or 1" >&2; exit 2; fi
train_dir=${BG_TRAIN:-$data/Train}
test_dir=${BG_TEST:-$data/Test}
epochs=1500
interval=10
case "$dataset" in
  real)
    train_args=(--crop 0 --batch-size 1 --l1-weight 0 --ssim-weight 0 --edge-weight 0)
    protocol=(--eval-protocol lolv2-real)
    interval=1 ;;
  v1|lolv1)
    dataset=v1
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
fi

for group in "${groups[@]}"; do
  run="$out/$dataset/seed_$seed/$variant/$group"
  echo "[$action] $run" >&2
  if [[ $action == eval ]]; then
    checkpoint="$run/best.pt"
    if [[ ! -f $checkpoint ]]; then
      checkpoint="$run/latest.pt"
      echo "No best.pt. Evaluating $checkpoint" >&2
    fi
    args=(eval --val-dir "$test_dir" --checkpoint "$checkpoint")
  else
    args=(train --train-dir "$train_dir" --out "$run" --epochs "$epochs" --lr 0.0001
          --eval-every "$interval" --hvi-weight 1 --perceptual-weight 0.01 "${train_args[@]}")
    if [[ $action == resume && ( $selection != all || -f "$run/latest.pt" ) ]]; then
      args+=(--resume)
    else
      if [[ $action == resume && ${#warm[@]} -eq 0 ]]; then
        echo "No latest.pt for $group. Starting from scratch. Use --init-i2-hue to warm-start new groups." >&2
      fi
      args+=("${warm[@]}")
    fi
  fi
  cmd=("${BG_PYTHON:-python}" -m "experiments.$variant" "${args[@]}"
       --group "$group" --seed "$seed" "${protocol[@]}" "${extra[@]}")
  if [[ ${DRY_RUN:-0} == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
done
