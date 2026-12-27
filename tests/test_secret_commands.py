import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent.parent
READ = re.compile(r"gcloud\s+secrets\s+versions\s+access")


def unsafe_reads(text):
    """The commands that read a secret and would leave a copy of it in gcloud's own log."""
    commands = re.split(r"[\n;|&()]", text.replace("\\\n", " "))
    return [
        command.strip()
        for command in commands
        if (read := READ.search(command))
        and not (
            "CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1" in command[: read.start()]
            and "--no-log-http" in command[read.end() :]
        )
    ]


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


def test_unsafe_reads_are_seen():
    safe = (
        "x=$(CLOUDSDK_CORE_DISABLE_FILE_LOGGING=1 gcloud secrets versions access 1 \\\n"
        "  --secret=a --no-log-http)"
    )
    assert unsafe_reads(safe) == []
    assert unsafe_reads("gcloud secrets versions access latest --secret=a --no-log-http")
    assert unsafe_reads(safe.replace(" --no-log-http", ""))
    assert len(unsafe_reads(f"{safe}; y=$(gcloud secrets versions access 1 --secret=b)")) == 1
