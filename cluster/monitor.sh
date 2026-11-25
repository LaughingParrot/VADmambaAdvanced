#!/usr/bin/env bash
# Follow a job or a task log.
#
#   bash cluster/monitor.sh            menu: your queued/running jobs, then the 5 most recent task logs
#   bash cluster/monitor.sh <job_id>   stream that job's Slurm output (the path is asked from Slurm)
#
# Ctrl+C only detaches the viewer; jobs keep running.
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
trap 'echo; echo "Detached (jobs keep running)."; exit 0' INT

# A job's stdout path, from Slurm itself: no guessing of file names or folders.
job_stdout() {
    scontrol show job "$1" 2>/dev/null | tr ' ' '\n' | sed -n 's/^StdOut=//p' | head -n 1
}

stream() {
    echo "Streaming $1"
    while [ ! -f "$1" ]; do sleep 2; done
    tail -n 40 -f "$1"
}

if [ $# -ge 1 ]; then
    f="$(job_stdout "$1")"
    if [ -z "$f" ]; then
        echo "Slurm no longer knows job $1. Its output is in experiments/<dataset>/<run>/jobs/." >&2
        exit 1
    fi
    stream "$f"
    exit 0
fi

files=()
labels=()
if command -v squeue >/dev/null 2>&1; then
    while IFS='|' read -r id name state elapsed node; do
        [ -n "$id" ] || continue
        files+=("$(job_stdout "$id")")
        labels+=("job $id  $name  $state  $elapsed  $node")
    done < <(squeue -u "$USER" --noheader --format="%i|%j|%T|%M|%R" 2>/dev/null)
fi
while IFS= read -r f; do
    files+=("$f")
    labels+=("task log  $f")
done < <(ls -t experiments/*/*/logs/*.log 2>/dev/null | head -n 5)

if [ ${#files[@]} -eq 0 ]; then
    echo "No jobs and no task logs yet. Submit one with: bash cluster/submit.sh train --dataset_type <name>"
    exit 0
fi
for i in "${!files[@]}"; do
    printf "  [%d] %s\n" "$((i + 1))" "${labels[$i]}"
done
read -rp "Stream which? [1-${#files[@]}, q] (default 1): " choice
choice="${choice:-1}"
[ "$choice" = "q" ] && exit 0
if ! [[ "$choice" =~ ^[0-9]+$ ]] || [ "$choice" -lt 1 ] || [ "$choice" -gt ${#files[@]} ]; then
    echo "invalid choice"
    exit 1
fi
stream "${files[$((choice - 1))]}"
