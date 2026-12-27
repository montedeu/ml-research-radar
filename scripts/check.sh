#!/usr/bin/env bash
# The checks CI's `checks` job runs: lint, format and the whole test suite, the test files
# split into eight parts that run at once (each part starts its own Postgres).
# Exits 1 when anything failed. .githooks/pre-push runs it before every push.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# Inside a git hook these point at this repository, and tests that call git would use it.
unset $(git rev-parse --local-env-vars)

parts=8
logs=$(mktemp -d)
trap 'rm -rf "$logs"' EXIT
failed=0

uv sync --locked --quiet || exit 1
uv run ruff check --quiet --output-format concise || failed=1
uv run ruff format --check --quiet || { echo "format: run uv run ruff format"; failed=1; }

mapfile -t files < <(find tests -name 'test_*.py' | sort)
(( ${#files[@]} >= parts )) || { echo "only ${#files[@]} test files found"; exit 1; }
pids=()
for ((part = 0; part < parts; part++)); do
  own=()
  for ((i = part; i < ${#files[@]}; i += parts)); do own+=("${files[i]}"); done
  uv run pytest -q "${own[@]}" >"$logs/$part" 2>&1 &
  pids+=($!)
done
for part in "${!pids[@]}"; do
  if wait "${pids[part]}"; then
    tail -1 "$logs/$part"
  else
    failed=1
    tail -40 "$logs/$part"
  fi
done

(( failed )) && { echo "checks FAILED"; exit 1; }
echo "checks passed"
