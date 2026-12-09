#!/bin/bash
# Push Kaggle jobs in order whenever a GPU slot is free (Kaggle allows 2 at once), pull each finished job's summary/
# and log to kaggle_runs/<slug>, and stop early (exit 3) if a job fails or the GPU quota is used up, so the operator can react.
# Usage: queue_kaggle.sh slug1 slug2 ...   Progress: kaggle_runs/queue.log
K=${KAGGLE_CLI:-kaggle}
cd "$(dirname "$0")/.."
: "${KAGGLE_USERNAME:?set KAGGLE_USERNAME to your Kaggle user name}"
LOG=kaggle_runs/queue.log
queue=("$@"); running=()
log() { echo "$(date -u +%FT%H:%MZ) $*" | tee -a $LOG; }
check_running() {
  local still=()
  for slug in "${running[@]}"; do
    s=$($K kernels status $KAGGLE_USERNAME/$slug 2>&1 | grep -v outdated)
    case "$s" in
      *COMPLETE*|*ERROR*|*CANCEL*)
        mkdir -p kaggle_runs/$slug
        $K kernels output $KAGGLE_USERNAME/$slug -p kaggle_runs/$slug --file-pattern '^summary/.*|.*\.log$' >/dev/null 2>&1
        echo "$s" > kaggle_runs/$slug/.done; log "DONE $slug: $s"
        if [[ "$s" != *COMPLETE* ]] || [ -f kaggle_runs/$slug/summary/FAILED.txt ]; then log "FAILED $slug"; FAILED=1; fi;;
      *) still+=("$slug");;
    esac
  done
  running=("${still[@]}")
}
FAILED=0
while [ ${#queue[@]} -gt 0 ] || [ ${#running[@]} -gt 0 ]; do
  check_running
  [ $FAILED = 1 ] && { log "stopping: a job failed"; exit 3; }
  if [ ${#queue[@]} -gt 0 ]; then
    next=${queue[0]}
    dir=kaggle/$next
    out=$($K kernels push -p $dir 2>&1 | grep -v outdated)
    if [[ "$out" == *"successfully pushed"* ]]; then
      log "PUSHED $next"; running+=("$next"); queue=("${queue[@]:1}"); sleep 20; continue
    elif [[ "$out" == *"Maximum batch GPU session"* ]]; then
      :  # both slots busy: wait
    elif [[ "$out" == *ConnectionError* || "$out" == *NameResolution* || "$out" == *"Max retries"* || "$out" == *imed\ out* || "$out" == *" 50"[0-9]" "* ]]; then
      log "network error pushing $next, retrying"  # transient: wait and retry instead of stopping the queue
    else
      log "PUSH ERROR $next: $out"; exit 3
    fi
  fi
  sleep 120
done
log "queue finished"
