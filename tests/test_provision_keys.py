"""Step 11 of scripts/provision.sh, run against fake gcloud, curl and gh: no real calls."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXTRACTION = "sk-ant-api03-EXTRACTIONEXTRACTION0000"
AGENT = "sk-ant-api03-AGENTAGENTAGENTAGENT00000"
EXTRACTION_SECRET = "anthropic-extraction-key"
AGENT_SECRET = "anthropic-agent-key"

# A secret is the file $FAKE_SECRETS/<name>, its enabled version 1; <name>.2 is an enabled
# version 2, listed after it unless the command sorts by the newest; <name>.newer-disabled
# marks a disabled version above them. FAKE_LIST_FAILS=<name> makes its listings fail. Only
# `versions add` reads stdin: anywhere else it would eat the answers meant for the wizard.
# Like the real one, it copies its stdout into a log file under $CLOUDSDK_CONFIG unless file
# logging is turned off.
FAKE_GCLOUD = r"""#!/usr/bin/env bash
printf 'gcloud %s\n' "$*" >> "$FAKE_SECRETS/argv.log"
not_found() { echo "ERROR: NOT_FOUND: Secret [$1] not found." >&2; exit 1; }
main() {
for arg in "$@"; do [[ "$arg" == --secret=* ]] && secret="${arg#--secret=}"; done
case "$2 $3" in
  "describe "*) [[ -e "$FAKE_SECRETS/$3" ]] || not_found "$3" ;;
  "create "*) : > "$FAKE_SECRETS/$3" ;;
  "versions list")
    [[ "${FAKE_LIST_FAILS:-}" != "$4" ]] || { echo "ERROR: UNAVAILABLE" >&2; exit 1; }
    [[ -e "$FAKE_SECRETS/$4" ]] || not_found "$4"
    if [[ -s "$FAKE_SECRETS/$4" && -e "$FAKE_SECRETS/$4.2" ]]; then
      if [[ "$*" == *--sort-by=~createTime* ]]; then printf '2\n1\n'; else printf '1\n2\n'; fi
    elif [[ -s "$FAKE_SECRETS/$4" ]]; then echo 1; else echo "Listed 0 items." >&2; fi ;;
  "versions access")
    [[ -z "${FAKE_ACCESS_FAILS:-}" ]] || { echo "ERROR: PERMISSION_DENIED" >&2; exit 1; }
    [[ -s "$FAKE_SECRETS/$secret" ]] || not_found "$secret"
    if [[ "$4" == latest && -e "$FAKE_SECRETS/$secret.newer-disabled" ]]; then
      echo "ERROR: FAILED_PRECONDITION: version is DISABLED" >&2; exit 1
    fi
    if [[ "$4" == 2 ]]; then cat "$FAKE_SECRETS/$secret.2"; exit; fi
    [[ "$4" == latest || "$4" == 1 ]] || not_found "$secret"
    cat "$FAKE_SECRETS/$secret" ;;
  "versions add")
    cat > "$FAKE_SECRETS/$4"
    # What a real one logs with core/log_http on: the request's body.
    [[ " $* " == *" --no-log-http "* ]] || cat "$FAKE_SECRETS/$4" ;;
  "versions disable" | "add-iam-policy-binding "*) ;;
  *) echo "fake gcloud: unknown command: $*" >&2; exit 2 ;;
esac
}
if [[ "${CLOUDSDK_CORE_DISABLE_FILE_LOGGING:-}" == 1 ]]; then main "$@"; exit; fi
mkdir -p "$CLOUDSDK_CONFIG/logs"
main "$@" | tee -a "$CLOUDSDK_CONFIG/logs/gcloud.log"
exit "${PIPESTATUS[0]}"
"""
FAKE_CURL = r"""#!/usr/bin/env bash
printf 'curl %s ANTHROPIC_KEY=%s\n' "$*" "${ANTHROPIC_KEY:-}" >> "$FAKE_SECRETS/argv.log"
cat > /dev/null
printf '200'
"""


@pytest.fixture
def wizard(tmp_path):
    fakes = tmp_path / "bin"
    secrets = tmp_path / "secrets"
    fakes.mkdir()
    secrets.mkdir()
    scripts = {"gcloud": FAKE_GCLOUD, "curl": FAKE_CURL, "gh": "#!/bin/sh\nexit 1\n"}
    for name, body in scripts.items():
        (fakes / name).write_text(body)
        (fakes / name).chmod(0o755)

    class Wizard:
        def put(self, name, value):
            (secrets / name).write_text(value)

        def disable_a_newer_version(self, name):
            (secrets / f"{name}.newer-disabled").touch()

        def put_a_second_version(self, name, value):
            (secrets / f"{name}.2").write_text(value)

        def stored(self, name):
            path = secrets / name
            return path.read_text() if path.exists() else None

        def argv_log(self):
            return (secrets / "argv.log").read_text()

        def run(self, *answers, code=0, script="store_anthropic_keys", **env):
            result = subprocess.run(
                ["bash", "-c", f"source scripts/provision.sh; {script}"],
                cwd=ROOT,
                input="".join(f"{a}\n" for a in answers),
                capture_output=True,
                text=True,
                timeout=30,
                env={
                    "PATH": f"{fakes}{os.pathsep}{os.environ['PATH']}",
                    "HOME": str(tmp_path),
                    "CLOUDSDK_CONFIG": str(tmp_path / "gcloud"),
                    # Never the repository's own .env.
                    "ENV_FILE": str(tmp_path / ".env"),
                    "FAKE_SECRETS": str(secrets),
                    "GCP_PROJECT_ID": "test-project",
                    "GCP_RUNTIME_SA": "radar-runtime@test-project.iam.gserviceaccount.com",
                    "GCP_AGENT_SA": "radar-agent@test-project.iam.gserviceaccount.com",
                    **env,
                },
            )
            result.out = result.stdout + result.stderr
            assert result.returncode == code, result.out
            # No key in the output, nor in any file but the secrets themselves: argv.log,
            # gcloud's own logs, .env.
            kept = {
                secrets / f"{n}{v}" for n in (EXTRACTION_SECRET, AGENT_SECRET) for v in ("", ".2")
            }
            written = [p for p in tmp_path.rglob("*") if p.is_file() and p not in kept]
            for key in (EXTRACTION, AGENT):
                assert key not in result.out
                for path in written:
                    assert key not in path.read_text(), path
            return result.out

    return Wizard()


def test_agent_key_equal_to_kept_extraction_key_is_rejected(wizard):
    wizard.put(EXTRACTION_SECRET, EXTRACTION)

    out = wizard.run("n", EXTRACTION, AGENT)

    assert "the agent needs a key of its own" in out
    assert wizard.stored(AGENT_SECRET) == AGENT
    assert wizard.stored(EXTRACTION_SECRET) == EXTRACTION


def test_extraction_key_equal_to_kept_agent_key_is_rejected(wizard):
    wizard.put(AGENT_SECRET, AGENT)

    out = wizard.run(AGENT, EXTRACTION, "n")

    assert "extraction needs a key of its own" in out
    assert wizard.stored(EXTRACTION_SECRET) == EXTRACTION
    assert wizard.stored(AGENT_SECRET) == AGENT


def test_same_key_twice_in_one_run_is_rejected(wizard):
    out = wizard.run(EXTRACTION, EXTRACTION, AGENT)

    assert "the agent needs a key of its own" in out
    assert wizard.stored(EXTRACTION_SECRET) == EXTRACTION
    assert wizard.stored(AGENT_SECRET) == AGENT


def test_distinct_keys_are_stored(wizard):
    out = wizard.run(EXTRACTION, AGENT)

    assert wizard.stored(EXTRACTION_SECRET) == EXTRACTION
    assert wizard.stored(AGENT_SECRET) == AGENT
    assert "of its own" not in out
    assert "same key" not in out
    assert "not compared" not in out


def test_each_key_is_readable_only_by_the_account_that_spends_it(wizard):
    wizard.run(EXTRACTION, AGENT)

    bindings = [line for line in wizard.argv_log().splitlines() if "add-iam-policy-binding" in line]
    readers = {EXTRACTION_SECRET: "radar-runtime@", AGENT_SECRET: "radar-agent@"}
    assert len(bindings) == 2
    for secret, reader in readers.items():
        (line,) = [line for line in bindings if secret in line]
        assert f"serviceAccount:{reader}" in line


def test_both_kept_and_equal_warns(wizard):
    wizard.put(EXTRACTION_SECRET, EXTRACTION)
    wizard.put(AGENT_SECRET, EXTRACTION)

    out = wizard.run("n", "n")

    assert "hold the same key" in out
    assert "versions add" not in wizard.argv_log()


def test_unreadable_other_secret_warns_and_continues(wizard):
    wizard.put(AGENT_SECRET, AGENT)

    out = wizard.run(EXTRACTION, "n", FAKE_ACCESS_FAILS="1")

    assert "Could not read anthropic-agent-key" in out
    assert wizard.stored(EXTRACTION_SECRET) == EXTRACTION


def test_key_never_on_command_line(wizard):
    # Every scenario checks this in Wizard.run; here both secrets are read and replaced.
    wizard.put(EXTRACTION_SECRET, EXTRACTION)
    wizard.put(AGENT_SECRET, AGENT)

    wizard.run("y", AGENT, EXTRACTION, "y", EXTRACTION, AGENT)

    log = wizard.argv_log()
    assert "versions access" in log
    assert EXTRACTION not in log
    assert AGENT not in log


def test_stored_key_with_a_trailing_newline_still_matches(wizard):
    # A key added by hand with `echo | gcloud ... --data-file=-` keeps the newline.
    wizard.put(EXTRACTION_SECRET, f"{EXTRACTION}\r\n")

    out = wizard.run("n", EXTRACTION, AGENT)

    assert "the agent needs a key of its own" in out
    assert wizard.stored(AGENT_SECRET) == AGENT


def test_both_kept_and_distinct_is_quiet(wizard):
    wizard.put(EXTRACTION_SECRET, EXTRACTION)
    wizard.put(AGENT_SECRET, AGENT)

    out = wizard.run("n", "n")

    assert "same key" not in out
    assert "not compared" not in out


def test_secret_without_a_version_is_not_unreadable(wizard):
    # Left by a run that created the secret and failed to add the key.
    wizard.put(AGENT_SECRET, "")

    out = wizard.run(EXTRACTION, AGENT)

    assert "Could not read" not in out
    assert wizard.stored(EXTRACTION_SECRET) == EXTRACTION
    assert wizard.stored(AGENT_SECRET) == AGENT


def test_disabled_newer_version_is_compared_with_the_enabled_one(wizard):
    wizard.put(EXTRACTION_SECRET, EXTRACTION)
    wizard.disable_a_newer_version(EXTRACTION_SECRET)

    out = wizard.run("n", EXTRACTION, AGENT)

    assert "Could not read" not in out
    assert "the agent needs a key of its own" in out
    assert wizard.stored(AGENT_SECRET) == AGENT


def test_newest_of_two_enabled_versions_is_compared(wizard):
    wizard.put(EXTRACTION_SECRET, AGENT)
    wizard.put_a_second_version(EXTRACTION_SECRET, EXTRACTION)

    out = wizard.run("n", EXTRACTION, AGENT)

    assert "the agent needs a key of its own" in out
    assert wizard.stored(AGENT_SECRET) == AGENT


def test_both_older_versions_are_disabled_when_a_key_is_replaced(wizard):
    wizard.put(AGENT_SECRET, "old")
    wizard.put_a_second_version(AGENT_SECRET, "newer")

    wizard.run(EXTRACTION, "y", AGENT)

    for version in ("1", "2"):
        assert f"versions disable {version} --secret={AGENT_SECRET}" in wizard.argv_log()


def test_exported_key_is_not_inherited_by_the_commands(wizard):
    wizard.run(EXTRACTION, AGENT, ANTHROPIC_KEY="from the shell")

    # Wizard.run checks that no typed key got into argv.log, where curl writes its environment.
    assert "ANTHROPIC_KEY=" in wizard.argv_log()


def test_failed_listing_is_not_read_as_a_missing_key(wizard):
    wizard.put(AGENT_SECRET, AGENT)

    out = wizard.run(EXTRACTION, "n", code=1, FAKE_LIST_FAILS=AGENT_SECRET)

    assert f"Could not list the versions of the secret {AGENT_SECRET}" in out
    assert "Paste the key for anthropic-agent-key" not in out


def test_new_value_is_stored_when_the_old_versions_could_not_be_listed(wizard):
    wizard.put(EXTRACTION_SECRET, "old")

    out = wizard.run(
        "y",
        "n",
        script=f"store_secret {EXTRACTION_SECRET} value",
        FAKE_LIST_FAILS=EXTRACTION_SECRET,
    )

    assert out.count("Could not list the versions of the secret") == 2
    assert wizard.stored(EXTRACTION_SECRET) == "value"


def test_swapped_keys_are_explained(wizard):
    wizard.put(EXTRACTION_SECRET, AGENT)
    wizard.put(AGENT_SECRET, EXTRACTION)

    out = wizard.run("y", EXTRACTION, "", "n")

    assert "create a new key for one of them first" in out


def test_advice_on_swapped_keys_is_not_given_for_a_key_pasted_twice(wizard):
    assert "create a new key for one of them first" not in wizard.run(EXTRACTION, EXTRACTION, AGENT)
