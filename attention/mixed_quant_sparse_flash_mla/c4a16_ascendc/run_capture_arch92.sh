#!/bin/bash
set -e
out=/home/z00651799/mqsmla_c4a16_ascendc_20261230_1
source /home/x00939321/CANN_9.3_1219/cann/set_env.sh >/dev/null
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=/home/z00651799/mqsmla_check_1229_Hlso4M
export PATH=/home/x00961093/venv/bin:$d/bin:$PATH
export PYTHONPATH="$d/src:$d/compat:$d/lib:$PYTHONPATH"
export PYTHONSAFEPATH=1
export TMPDIR="$out/tmp"
mkdir -p "$out/tmp"
cd "$out"
command -v python3
python3 -B -u "$out/capture_arch92.py"
