#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RADAR_WORK="${RADAR_WORK:-$PWD/work/radar}"
export NNENV="${NNENV:-$PWD/nnunet_env}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$RADAR_WORK/tmp" HF_HOME="$RADAR_WORK/huggingface" TORCH_HOME="$RADAR_WORK/torch-cache"
mkdir -p "$TMPDIR"
py="$RADAR_WORK/env/bin/python"
bundle="${EXPANDED2_BUNDLE:-$RADAR_WORK/expanded2}"
case "${1:-help}" in
  setup)
    bash scripts/run_radar.sh setup
    PYBIN=python3.10 bash scripts/run_nnunet.sh setup
    test -x "$NNENV/bin/nnUNetv2_predict_from_modelfolder"
    ;;
  export)
    shift
    "$py" -u scripts/expanded2.py export --work "$RADAR_WORK" --bundle "$bundle" "$@"
    ;;
  predict)
    if [[ $# != 3 ]]; then echo "Usage: $0 predict CASE_DIR OUTPUT_DIR" >&2; exit 2; fi
    flock -n -E 75 "$RADAR_WORK/run.lock" "$py" -u scripts/expanded2.py predict \
        --work "$RADAR_WORK" --bundle "$bundle" --nn-env "$NNENV" --case "$2" --output "$3"
    ;;
  test)
    "$py" tests/test_expanded2.py
    ;;
  *) echo "Usage: $0 setup | export | test | predict CASE_DIR OUTPUT_DIR" >&2; exit 2 ;;
esac
