#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
mkdir -p results figures
if [ -d cache ] && [ -n "$(ls -A cache)" ]; then
    mv cache "cache-before-$(date +%Y%m%d-%H%M%S)-$$"
fi
for stage in model decisions precision paired supplemental ode_check verify schedule minimax certificate_check field_check independent audit refine followup lifetime verify_audit growth_check scale_check check_article figures new_figures audit_figures; do
    echo "Running $stage"
    python "$stage.py"
done
python -m unittest -v test_decisions test_schedule test_audit test_lifetime
