#!/bin/bash
# Run every non-comment line of a joblist as one invocation of SCRIPT, at most MAX_PARALLEL at a time, each
# pinned to THREADS threads and logged to its own file. Same contract as run_joblist.sh (which is bound to the
# one-barrier pilot), for any experiment script. For the CMAP machines (no SLURM): launch detached with
#   nohup bash bash_scripts/cluster/cmap/run_script_joblist.sh <script> <joblist> [max_parallel] [threads] \
#       < /dev/null > launch.log 2>&1 & disown
# Logs: data/<script stem>/launch_logs/<timestamp>/jobNN.log. The thread count is passed to the script
# (--num-threads) and to the environment: float32 runs of one comparison must share it.
set -euo pipefail
SCRIPT="${1:?usage: run_script_joblist.sh <script> <joblist> [max_parallel] [threads]}"
JOBLIST="${2:?usage: run_script_joblist.sh <script> <joblist> [max_parallel] [threads]}"
MAX_PARALLEL="${3:-4}"
THREADS="${4:-4}"
cd "$(dirname "$0")/../../.."
source venv/venv_learning_option_pricing/bin/activate
LOGDIR="data/$(basename "$SCRIPT" .py)/launch_logs/$(date +%Y%m%d_%H%M%S)_$(hostname -s)"
mkdir -p "$LOGDIR/jobs"
echo "host=$(hostname)  script=$SCRIPT  joblist=$JOBLIST  max_parallel=$MAX_PARALLEL  threads=$THREADS  logs=$LOGDIR"
echo "git: $(git rev-parse HEAD) ($(git rev-parse --abbrev-ref HEAD))"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
n=0
grep -vE '^\s*(#|$)' "$JOBLIST" | while read -r args; do
    n=$((n + 1)); tag=$(printf 'job%02d' "$n")
    printf 'python3 %s %s --num-threads %s > %s/%s.log 2>&1\n' "$SCRIPT" "$args" "$THREADS" "$LOGDIR" "$tag" > "$LOGDIR/jobs/$tag.sh"
done
xargs_status=0
ls "$LOGDIR"/jobs/*.sh | xargs -P "$MAX_PARALLEL" -n 1 bash || xargs_status=$?
if [ "$xargs_status" -ne 0 ]; then
    echo "WARNING: xargs exited with status $xargs_status: at least one job failed; per-job logs in $LOGDIR."
fi
echo "ALL JOBS FINISHED $(date)  (xargs status $xargs_status)"
