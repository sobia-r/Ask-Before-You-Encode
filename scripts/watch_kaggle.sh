#!/bin/bash
# Wait for Kaggle jobs to finish, then pull summary/ and logs to kaggle_runs/<slug>. Usage: watch_kaggle.sh slug...
K=${KAGGLE_CLI:-kaggle}
cd "$(dirname "$0")/.."
: "${KAGGLE_USERNAME:?set KAGGLE_USERNAME to your Kaggle user name}"
for i in $(seq 1 400); do
  pending=0
  for slug in "$@"; do
    [ -f "kaggle_runs/$slug/.done" ] && continue
    s=$($K kernels status $KAGGLE_USERNAME/$slug 2>&1 | grep -v outdated)
    case "$s" in
      *COMPLETE*|*ERROR*|*CANCEL*) mkdir -p kaggle_runs/$slug; $K kernels output $KAGGLE_USERNAME/$slug -p kaggle_runs/$slug --file-pattern '^summary/.*|.*\.log$' >/dev/null 2>&1
         echo "$s" > kaggle_runs/$slug/.done; echo "DONE $slug: $s";;
      *) pending=1;;  # running, queued, or a network hiccup: keep waiting
    esac
  done
  [ $pending = 0 ] && break
  sleep 120
done
