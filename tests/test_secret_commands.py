"""Every command in the repository that reads a secret is written one way: with the variable
that keeps gcloud from storing the output in its own log, directly before `gcloud`.

The test does not parse shell. Another spelling fails even when it is safe; write it this way.
"""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
READ = "secrets versions access"
SAFE_READ = f"CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1 gcloud {READ}"


def other_reads(text):
    """How many secret reads the text has that are not written as SAFE_READ."""
    text = re.sub(r"(\s|\\\n)+", " ", text)
    return len(re.findall(r"\bversions access\b", text)) - text.count(SAFE_READ)


def test_every_secret_read_keeps_the_secret_out_of_the_gcloud_log():
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", ".", ":!tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    files = [ROOT / name for name in listed.split("\0") if name and (ROOT / name).is_file()]
    texts = {f: f.read_text(encoding="utf-8", errors="replace") for f in files}
    assert any(SAFE_READ in text for text in texts.values()), "the test looks at no command"
    assert {str(f.relative_to(ROOT)): n for f, t in texts.items() if (n := other_reads(t))} == {}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (f"x=$({SAFE_READ} 1)", 0),
        (SAFE_READ.replace(" gcloud", " \\\n  gcloud"), 0),
        ("gcloud secrets versions add a --data-file=-", 0),
        (f"gcloud {READ} 1", 1),
        (f"gcloud --project secrets-prod beta {READ} 1", 1),
        (f"{SAFE_READ} 1; gcloud {READ} 2", 1),
        (f"`{SAFE_READ} 1` or `gcloud {READ} 2`", 1),
        (f"CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1 foo & gcloud {READ} 1", 1),
    ],
)
def test_reads_written_otherwise_are_counted(text, expected):
    assert other_reads(text) == expected
