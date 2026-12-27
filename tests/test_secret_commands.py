import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
# Flags, with or without a value, may stand between the words.
_FLAGS = r"(?:\s+-\S+(?:\s+(?!secrets\b|versions\b|access\b)[^\s-]\S*)?)*"
READ = re.compile(
    rf"\bgcloud(?:\s+(?:alpha|beta))?{_FLAGS}\s+secrets{_FLAGS}\s+versions{_FLAGS}\s+access\b"
)


def unsafe_reads(text):
    """The commands that read a secret and would leave a copy of it in gcloud's own log."""
    unsafe = []
    for part in re.split(r"[\n;`]|&&|\|", text.replace("\\\n", " ")):
        reads = list(READ.finditer(part))
        # Each read is judged by what stands between its neighbours, and by its own flags.
        starts = [0, *(read.end() for read in reads)]
        ends = [*(read.start() for read in reads), len(part)]
        for n, read in enumerate(reads):
            before = part[starts[n] : ends[n]]
            flags = part[read.start() : ends[n + 1]]
            if "CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1" not in before or "--no-log-http" not in flags:
                unsafe.append(part[read.start() :].strip())
    return unsafe


def test_no_command_that_reads_a_secret_leaves_a_copy_in_the_gcloud_log():
    listed = subprocess.run(
        ["git", "ls-files", "-z", "*.md", "*.sh", "*.yml"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    files = [ROOT / name for name in listed.split("\0") if name and (ROOT / name).exists()]
    texts = {file: file.read_text(encoding="utf-8") for file in files}
    assert any(READ.search(text) for text in texts.values()), "the check looks at no command"
    assert {
        str(f.relative_to(ROOT)): bad for f, t in texts.items() if (bad := unsafe_reads(t))
    } == {}


SAFE = "CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1 gcloud secrets versions access 1 --no-log-http"


@pytest.mark.parametrize(
    "text",
    [
        SAFE,
        f"x=$({SAFE})",
        SAFE.replace(" --no", " \\\n  --secret=a --no"),
        SAFE.replace(" --no", ' --secret="$(name)" 2>&1 --no'),
        SAFE.replace("gcloud", "gcloud --project p"),
        "gcloud secrets versions add a --data-file=-",
    ],
)
def test_safe_reads_pass(text):
    assert unsafe_reads(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "gcloud secrets versions access 1 --no-log-http",
        SAFE.replace(" --no-log-http", ""),
        "gcloud --project=p secrets versions access 1",
        "gcloud beta --project p secrets versions access 1",
        f"{SAFE}; gcloud secrets versions access 2",
        f"a=$({SAFE}) b=$(gcloud secrets versions access 2)",
        f"`{SAFE}` or `gcloud secrets versions access 2`",
        f"gcloud secrets versions access 2 then {SAFE}",
    ],
)
def test_one_unsafe_read_is_seen(text):
    assert len(unsafe_reads(text)) == 1
