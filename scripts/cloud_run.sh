# Questions deploy.yml asks Cloud Run, sourced by its steps. Both fail when gcloud does, so
# that "cannot tell" is never read as "no": use them in an assignment, not in a condition,
# where `set -e` is off.

# Prints something when the service exists, nothing when there is none. `describe` fails for
# a missing service and for any other error alike; a filtered list does not.
find_service() {
  gcloud run services list --region="$CLOUDSDK_RUN_REGION" \
    --filter="metadata.name=$1" --format='value(metadata.name)'
}

# Prints true when anyone may call the service, false when not. Needs pipefail.
is_public() {
  gcloud run services get-iam-policy "$1" --format=json | jq \
    'any(.bindings[]?; .role == "roles/run.invoker" and any(.members[]?; . == "allUsers"))'
}
