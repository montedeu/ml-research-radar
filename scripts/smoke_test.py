"""Checks a deployed MCP server, or with --agent the agent, from outside: it is up, and it
refuses callers without a token. No check reaches the model, so none costs money.

Usage: python3 scripts/smoke_test.py URL [--agent]

Standard library only: the deploy workflow runs it without installing the project. It holds
no token, so it proves the protection rather than a tool call.
"""

import sys
import time
import urllib.error
import urllib.request

# A sleeping Cloud Run instance has to start before it answers.
TIMEOUT_SECONDS = 60
# Cloud Run answers 403 until --allow-unauthenticated has reached every front end.
ACCESS_WAIT_SECONDS = 60
ACCESS_PAUSE_SECONDS = 10


def fetch(url: str, data: bytes | None = None) -> tuple[int, str]:
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, ""


def fetch_when_public(url: str, deadline: float, data: bytes | None = None) -> tuple[int, str]:
    """`fetch`, repeated while the answer is 403 and there is time before the deadline."""
    while True:
        code, body = fetch(url, data=data)
        if code != 403 or time.monotonic() + ACCESS_PAUSE_SECONDS > deadline:
            return code, body
        time.sleep(ACCESS_PAUSE_SECONDS)


def main() -> None:
    arguments = sys.argv[1:]
    agent = "--agent" in arguments
    (base,) = [argument for argument in arguments if argument != "--agent"]
    base = base.rstrip("/")
    # The agent's protected path is /ask; the body is never read without a token.
    protected = "/ask" if agent else "/mcp"
    deadline = time.monotonic() + ACCESS_WAIT_SECONDS  # for both requests together
    code, body = fetch_when_public(f"{base}/health", deadline)
    refused, _ = fetch_when_public(f"{base}{protected}", deadline, data=b"{}")
    checks = {
        "GET /health answers 200": code == 200,
        f"POST {protected} without a token answers 401": refused == 401,
    }
    if agent:
        checks["GET /health says ok"] = body == "ok"
    for name, passed in checks.items():
        print(("ok    " if passed else "FAILED") + " " + name)
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
