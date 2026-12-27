#!/usr/bin/env bash
# Runs `radar ARGS...` as the Cloud Run job radar-collect, waits for it and prints its log.
#
#   CLOUDSDK_CORE_PROJECT=... CLOUDSDK_RUN_REGION=... scripts/run_job.sh coverage --from 2026-12-01
#   scripts/run_job.sh --log EXECUTION      # only the log of an earlier execution
#
# For commands that end by themselves; a file written with --out stays in the job.
# A command that spends money spends it here too.
# Exits 1 when the job failed, was cancelled or its state is unknown; 3 when the job
# succeeded but its log could not be read or lacks its last line. With --log the exit code
# is about the log only.
# Cloud Logging does not say when a log is complete. The log is printed once it has its last
# line and has not grown for three pauses (15 s); a line that comes later is missed.
set -uo pipefail
: "${CLOUDSDK_CORE_PROJECT:?set it to the Google Cloud project}"
: "${CLOUDSDK_RUN_REGION:?set it to the region of the job}"
export CLOUDSDK_CORE_PROJECT CLOUDSDK_RUN_REGION
job=radar-collect
pause=${RUN_JOB_PAUSE:-5}
command -v jq >/dev/null || { echo "jq is not installed" >&2; exit 1; }

# "Container called exit" is the last line; a killed container never writes it.
print_log() {
  local filter="resource.type=\"cloud_run_job\" AND labels.\"run.googleapis.com/execution_name\"=\"$1\""
  local read state entries= before= quiet=0
  local again="again: CLOUDSDK_CORE_PROJECT=$CLOUDSDK_CORE_PROJECT CLOUDSDK_RUN_REGION=$CLOUDSDK_RUN_REGION $0 --log $1"
  for _ in $(seq 15); do
    read=$(gcloud logging read "$filter" --order=asc --format=json) \
      && state=$(jq -r '"\(length) \(any(.[]; .textPayload // "" | startswith("Container called exit")))"' <<<"$read") \
      || { quiet=0; sleep "$pause"; continue; }
    entries=$read
    if [[ "$state" == "$before" && "$state" == *true ]]; then ((++quiet)); else quiet=0; fi
    (( quiet < 3 )) || break
    before=$state
    sleep "$pause"
  done
  [[ -n "$entries" ]] || { echo "could not read the log; $again" >&2; return 3; }
  jq -r '.[] | .textPayload // (.jsonPayload | select(.)
      | if keys == ["message"] then .message else tojson end)' <<<"$entries" \
    || { echo "could not print the log; $again" >&2; return 3; }
  (( quiet == 3 )) || { echo "the end of the log may be missing; $again" >&2; return 3; }
}

if [[ "${1:-}" == --log ]]; then
  print_log "${2:?name the execution}"
  exit
fi
(( $# )) || { sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 2; }

# ^|^ makes | the separator of --args, so that an argument may hold a comma.
for arg in "$@"; do
  [[ "$arg" != *'|'* ]] || { echo "an argument cannot hold |" >&2; exit 2; }
done
args=$(IFS='|'; echo "$*")
name=$(gcloud run jobs execute "$job" --args="^|^$args" --async --format='value(metadata.name)') \
  && [[ -n "$name" ]] || { echo "could not start $job" >&2; exit 1; }
echo "execution $name" >&2

# The Completed condition is True or False once the execution ended, cancelled ones included.
completed=Unknown
unread=0
while [[ "$completed" == Unknown ]]; do
  sleep "$pause"
  if status=$(gcloud run jobs executions describe "$name" --format=json) \
    && completed=$(jq -er '[.status.conditions[]? | select(.type == "Completed") | .status][0] // "Unknown"' <<<"$status"); then
    unread=0
  else
    completed=Unknown
    (( ++unread < 10 )) \
      || { echo "cannot read the state of $name; it may still run" >&2; exit 1; }
  fi
done
print_log "$name"
log=$?
jq -r '.status | "succeeded \(.succeededCount // 0), failed \(.failedCount // 0), cancelled \(.cancelledCount // 0)"' <<<"$status" >&2
[[ "$completed" == True ]] || exit 1
exit "$log"
