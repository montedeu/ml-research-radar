#!/usr/bin/env bash
# Lint, format and the whole test suite, as in CI's `checks` job; the test files are split
# into eight parts that run at once, each with its own Postgres. With TEST_DATABASE_URL set
# they use that one database (its contents are lost), so they run one after another.
# Exits 1 when anything failed. .githooks/pre-push runs it on the tip of every pushed ref.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# Inside a git hook these point at this repository, and tests that call git would use it.
unset $(git rev-parse --local-env-vars)
unset VIRTUAL_ENV

parts=8
[[ -z "${TEST_DATABASE_URL:-}" ]] || parts=1
pids=()
# Without its own directory the cleanup below would match other runs.
logs=$(mktemp -d) && [[ -n "$logs" ]] || { echo "no temporary directory"; exit 1; }
# Interrupted, pytest does not always stop the Postgres it started. The pytest and Postgres
# processes of this run, and only of it, have $logs in their command line.
finish() {
  trap '' INT TERM
  pkill -TERM -f -- "pytest .*$logs/" 2>/dev/null
  if pkill -INT -f -- "-D $logs/"; then
    for _ in $(seq 50); do pgrep -f -- "-D $logs/" >/dev/null || break; sleep 0.1; done
    pkill -KILL -f -- "-D $logs/"
  fi
  rm -rf "$logs"
}
trap finish EXIT
trap 'exit 130' INT TERM
failed=0

uv sync --locked --quiet || exit 1
# Without a database the tests that need one are skipped, and the rest would look like a pass.
[[ -n "${TEST_DATABASE_URL:-}" ]] || uv run python -c 'import pgserver' 2>/dev/null \
  || { echo "no pgserver on this platform: set TEST_DATABASE_URL to an empty database"; exit 1; }
uv run ruff check --quiet --output-format concise || failed=1
uv run ruff format --check --quiet || { echo "format: run uv run ruff format"; failed=1; }

# Both names pytest collects by default.
mapfile -t files < <(find tests -name 'test_*.py' -o -name '*_test.py' | sort)
(( ${#files[@]} >= parts )) || { echo "only ${#files[@]} test files found"; exit 1; }
for ((part = 0; part < parts; part++)); do
  own=()
  for ((i = part; i < ${#files[@]}; i += parts)); do own+=("${files[i]}"); done
  uv run pytest -q -p no:cacheprovider --basetemp="$logs/part$part" "${own[@]}" >"$logs/$part" 2>&1 &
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
