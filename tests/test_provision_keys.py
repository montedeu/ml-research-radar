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

# A secret is the file $FAKE_SECRETS/<name>. Only `versions add` reads stdin: anywhere
# else it would eat the answers meant for the wizard.
FAKE_GCLOUD = r"""#!/usr/bin/env bash
printf 'gcloud %s\n' "$*" >> "$FAKE_SECRETS/argv.log"
not_found() { echo "ERROR: NOT_FOUND: Secret [$1] not found." >&2; exit 1; }
for arg in "$@"; do [[ "$arg" == --secret=* ]] && secret="${arg#--secret=}"; done
case "$2 $3" in
  "describe "*) [[ -e "$FAKE_SECRETS/$3" ]] || not_found "$3" ;;
  "create "*) : > "$FAKE_SECRETS/$3" ;;
  "versions list")
    [[ -e "$FAKE_SECRETS/$4" ]] || not_found "$4"
    if [[ -s "$FAKE_SECRETS/$4" ]]; then echo 1; else echo "Listed 0 items." >&2; fi ;;
  "versions access")
    [[ -z "${FAKE_ACCESS_FAILS:-}" ]] || { echo "ERROR: PERMISSION_DENIED" >&2; exit 1; }
    [[ -s "$FAKE_SECRETS/$secret" ]] || not_found "$secret"
    cat "$FAKE_SECRETS/$secret" ;;
  "versions add") cat > "$FAKE_SECRETS/$4" ;;
  "versions disable" | "add-iam-policy-binding "*) ;;
  *) echo "fake gcloud: unknown command: $*" >&2; exit 2 ;;
esac
"""
FAKE_CURL = r"""#!/usr/bin/env bash
printf 'curl %s\n' "$*" >> "$FAKE_SECRETS/argv.log"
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

        def stored(self, name):
            path = secrets / name
            return path.read_text() if path.exists() else None

        def argv_log(self):
            return (secrets / "argv.log").read_text()

        def run(self, *answers, **env):
            result = subprocess.run(
                ["bash", "-c", "source scripts/provision.sh; store_anthropic_keys"],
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
                    **env,
                },
            )
            result.out = result.stdout + result.stderr
            assert result.returncode == 0, result.out
            for key in (EXTRACTION, AGENT):
                assert key not in self.argv_log()
                assert key not in result.out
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
