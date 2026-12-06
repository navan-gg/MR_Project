#!/bin/bash
# Recreate every result in the final report from the per-sequence caches.
#
# Needs: the KLT cache ($MR_CACHE) and CoTracker3 cache ($MR_CACHE_CT), both with LiDAR labels
# (steps 1-3 in README.md). Everything is written to $MR_RESULTS (default results/local_rerun),
# so the committed results/ stay untouched. Takes several hours; each step logs to
# $MR_RESULTS/logs/<step>.log and appends one line to $MR_RESULTS/logs/status.
# A step that already finished (listed as "ok" in status) is skipped when the script is rerun.
#
# Usage:  bash scripts/run_all.sh            then   python scripts/check_results.py

cd "$(dirname "$0")/.."
export MR_RESULTS="${MR_RESULTS:-$PWD/results/local_rerun}"
LOG="$MR_RESULTS/logs"
mkdir -p "$LOG"
PY=python
[ -x .venv/bin/python ] && PY=.venv/bin/python

step() {  # step <name> <command...>
    local name=$1; shift
    if grep -q "^ok $name " "$LOG/status" 2>/dev/null; then return; fi
    echo "start $name $(date '+%F %T')" >> "$LOG/status"
    local t0=$SECONDS
    if "$@" > "$LOG/$name.log" 2>&1; then
        echo "ok $name $(( (SECONDS - t0) / 60 )) min $(date '+%F %T')" >> "$LOG/status"
    else
        echo "FAILED $name $(date '+%F %T') (see $LOG/$name.log)" >> "$LOG/status"
    fi
}

# precompute for the alternative models (CPU)
step essential_pre   $PY scripts/essential.py --workers 8
step kundu_pre       $PY scripts/kundu.py --workers 8
step trifocal_pre    $PY scripts/trifocal.py --workers 8

# geometric models, LiDAR labels (main results)
step eval_klt        $PY scripts/evaluate.py --labels lidar
step eval_essential  $PY scripts/evaluate.py --labels lidar --model essential --quick
step eval_kundu      $PY scripts/evaluate.py --labels lidar --kundu --quick
step eval_trifocal   $PY scripts/evaluate.py --labels lidar --trifocal --quick
step trifocal_segs   $PY scripts/trifocal.py --analyse
step eval_depthlidar $PY scripts/evaluate.py --labels lidar --depth lidar --quick
step eval_cotracker  $PY scripts/evaluate.py --tracker cotracker --labels lidar

# stereo (mid-term) labels, for the appendix comparison
step eval_klt_st       $PY scripts/evaluate.py
step eval_cotracker_st $PY scripts/evaluate.py --tracker cotracker

# learned classifiers (about 10 GB RAM each; run one at a time)
step learned          $PY scripts/learned.py --labels lidar
step learned_nopos    $PY scripts/learned.py --labels lidar --no-position
step learned_st       $PY scripts/learned.py
step learned_nopos_st $PY scripts/learned.py --no-position
step ablation         $PY scripts/learned_study.py --study ablation --trackers klt

# analyses
step failure_cases   $PY scripts/failure_cases.py
step stopped_lead    $PY scripts/stopped_lead.py --score
step synthetic       $PY scripts/synthetic.py
step speed_hist      $PY scripts/speed_hist.py

echo "all done $(date '+%F %T')" >> "$LOG/status"
