#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash experiments/run_bg_response_three.sh {train|resume|eval} {real|v1|syn} DATA OUT {warm_global|online_global|online_all_lca} [extra options]"
  echo "Warm start uses BG_RESPONSE and builds BG_BANK if needed. Online runs start from scratch."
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
case "$dataset" in real|v1|syn) ;; *) usage >&2; exit 2 ;; esac

# Protect the comparison even when argparse accepts abbreviated flags.
device=()
for ((i=1; i<=$#; i++)); do
  arg=${!i}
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
  if [[ $flag == --device ]]; then
    if [[ $arg == --device ]]; then
      next=$((i + 1))
      if (( next > $# )); then usage >&2; exit 2; fi
      device=(--device "${!next}")
    else
      device=("$arg")
    fi
  fi
done

scripts=$(dirname "${BASH_SOURCE[0]}")
root=$out/three
export BG_RUN=${BG_RUN:-$group}
scene=()
if [[ -n ${SCENE_MAP:-} && $action != eval ]]; then scene=(--scene-map "$SCENE_MAP"); fi

case "$group" in
  warm_global)
    seed=${BG_SEED:-1140625143}
    export BG_RESPONSE=${BG_RESPONSE:-$out/$dataset/response/seed_$seed/best.pt}
    export BG_BANK=${BG_BANK:-$root/$dataset/response_memory/seed_$seed/global.pt}
    launcher=$scripts/run_bg_response_memory.sh
    if [[ $action == train ]]; then
      if [[ ! -f $BG_RESPONSE ]]; then
        echo "Missing Response checkpoint: $BG_RESPONSE. Set BG_RESPONSE to the trained Response checkpoint." >&2
        exit 2
      fi
      if [[ ! -f $BG_BANK ]]; then
        bash "$launcher" build "$dataset" "$data" "$root" --global-only "${scene[@]}" "${device[@]}"
      fi
    elif [[ ! -f $BG_BANK ]]; then
      echo "Missing original warm_global bank: $BG_BANK. Set BG_BANK to the bank used for training." >&2
      exit 2
    fi
    exec bash "$launcher" "$action" "$dataset" "$data" "$root" global "$@" ;;
  online_global|online_all_lca)
    mode=global
    if [[ $group == online_all_lca ]]; then mode=all-lca; fi
    exec bash "$scripts/run_bg_response_scratch.sh" "$action" "$dataset" "$data" "$root" \
      online "$mode" "${scene[@]}" "$@" ;;
  *) usage >&2; exit 2 ;;
esac
