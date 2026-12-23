#!/usr/bin/env bash
# Existing LiverProject checkout with the completed Expanded2 screen.
set -euo pipefail
cd "$(dirname "$0")/.."
R="${RADAR_WORK:-/data/$USER/liver-radar}"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$R/tmp" TOTALSEG_HOME_DIR="$R/totalseg-home"
mkdir -p "$TMPDIR"
py="$R/env/bin/python"
"$py" -c 'import nibabel, SimpleITK, sklearn'
case "${1:-auto}" in
  auto)
    tool="${TOTALSEG_BIN:-$R/totalseg-env/bin/TotalSegmentator}"
    if [[ ! -x "$tool" && -z "${TOTALSEG_BIN:-}" ]]; then
      python3.10 -m venv "$R/totalseg-env"
      "$R/totalseg-env/bin/python" -m pip install --no-cache-dir TotalSegmentator
    fi
    [[ -x "$tool" ]] || { echo "Missing executable: $tool" >&2; exit 1; }
    source_args=(--totalseg "$tool")
    ;;
  archive) source_args=(--archive) ;;
  *) echo "Usage: bash scripts/run_expanded3.sh [auto|archive]" >&2; exit 2 ;;
esac
exec flock -n -E 75 "$R/expanded3.lock" "$py" -u scripts/train_radar_expanded3.py \
  --work "$R" "${source_args[@]}"
