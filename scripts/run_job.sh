#!/usr/bin/env bash
# Runs `radar ARGS...` as the Cloud Run job radar-collect, waits for it and prints its log.
#
#   CLOUDSDK_CORE_PROJECT=... CLOUDSDK_RUN_REGION=... scripts/run_job.sh coverage --from 2026-12-01
#   scripts/run_job.sh --log EXECUTION      # only the log of an earlier execution
#
# A command that spends money spends it here too. Exits 1 when the job failed.
set -uo pipefail
: "${CLOUDSDK_CORE_PROJECT:?set it to the Google Cloud project}"
: "${CLOUDSDK_RUN_REGION:?set it to the region of the job}"
export CLOUDSDK_CORE_PROJECT CLOUDSDK_RUN_REGION
job=radar-collect

# Log lines arrive after the execution ends; "Container called exit" is the last of them.
print_log() {
  local entries=
  for _ in $(seq 20); do
    entries=$(gcloud logging read \
      "resource.type=\"cloud_run_job\" AND labels.\"run.googleapis.com/execution_name\"=\"$1\"" \
      --freshness=30d --limit=9000 --order=asc --format=json) || return 1
    grep -q 'Container called exit' <<<"$entries" && break
    sleep 4
  done
  jq -r '.[] | (.textPayload // .jsonPayload.message // empty)' <<<"$entries"
}

if [[ "${1:-}" == --log ]]; then
  print_log "${2:?name the execution}"
  exit
fi
(( $# )) || { sed -n '2,7s/^# \{0,1\}//p' "$0"; exit 2; }

# ^|^ makes | the separator of --args, so that an argument may hold a comma.
for arg in "$@"; do
  [[ "$arg" != *'|'* ]] || { echo "an argument cannot hold |" >&2; exit 2; }
done
args=$(IFS='|'; echo "$*")
name=$(gcloud run jobs execute "$job" --args="^|^$args" --async --format='value(metadata.name)') \
  && [[ -n "$name" ]] || { echo "could not start $job" >&2; exit 1; }
echo "execution $name" >&2

result="0 0"
while [[ "$result" == "0 0" ]]; do
  sleep 5
  result=$(gcloud run jobs executions describe "$name" --format=json \
    | jq -r '.status | "\(.succeededCount // 0) \(.failedCount // 0)"') || result="0 0"
done
print_log "$name"
echo "succeeded/failed: $result" >&2
[[ "$result" == "1 0" ]]
