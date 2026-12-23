"""Checks a deployed MCP server, or with --agent the agent, from outside: it is up, and it
refuses callers without a token. No check reaches the model, so none costs money.

Usage: python3 scripts/smoke_test.py URL [--agent]

Standard library only: the deploy workflow runs it without installing the project. It holds
no token, so it proves the protection rather than a tool call.
"""

import sys
import urllib.error
import urllib.request

# A sleeping Cloud Run instance has to start before it answers.
TIMEOUT_SECONDS = 60


def fetch(url: str, data: bytes | None = None) -> tuple[int, str]:
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, response.read().decode(errors="replace")
    except urllib.error.HTTPError as error:
        return error.code, ""


def main() -> None:
    arguments = sys.argv[1:]
    agent = "--agent" in arguments
    (base,) = [argument for argument in arguments if argument != "--agent"]
    base = base.rstrip("/")
    # The agent's protected path is /ask; the body is never read without a token.
    protected = "/ask" if agent else "/mcp"
    code, body = fetch(f"{base}/health")
    checks = {
        "GET /health answers 200": code == 200,
        f"POST {protected} without a token answers 401": fetch(f"{base}{protected}", data=b"{}")[0]
        == 401,
    }
    if agent:
        checks["GET /health says ok"] = body == "ok"
    for name, passed in checks.items():
        print(("ok    " if passed else "FAILED") + " " + name)
    if not all(checks.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
