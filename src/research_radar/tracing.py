"""What the agent did for each question, step by step, in Langfuse (docs/adr/0006).

The names of the steps are used by filters and dashboards there: renaming one breaks them.

Off unless the three LANGFUSE_* variables are set. The agent's work never depends on it: what
cannot be sent is lost, and the answer goes out all the same.
"""

import logging
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from decimal import Decimal
from typing import Any

import anyio
import anyio.to_thread
from langfuse import Langfuse
from langfuse.span_filter import is_langfuse_span

from research_radar.settings import (
    AGENT_LONG_PROMPT_FACTOR,
    AGENT_LONG_PROMPT_TOKENS,
    AGENT_PRICES_USD_PER_MTOK,
)

log = logging.getLogger(__name__)

VARIABLES = ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_BASE_URL")
PRODUCTION, DEVELOPMENT = "production", "development"
# The answer waits for the sending: Cloud Run gives a process no CPU between requests.
FLUSH_TIMEOUT_SECONDS = 5.0


class Step:
    """One recorded step; does nothing when tracing is off."""

    def __init__(self, observation=None) -> None:
        self._observation = observation

    @property
    def trace_id(self) -> str | None:
        return self._observation.trace_id if self._observation else None

    def result(self, output: Any, *, error: str | None = None, **metadata: Any) -> None:
        if self._observation:
            fields = {"level": "ERROR", "status_message": error} if error else {}
            if metadata:
                fields["metadata"] = metadata
            self._observation.update(output=output, **fields)

    def tokens(self, model: str, input_tokens: int, output_tokens: int) -> None:
        if self._observation:
            cost = cost_usd(model, input_tokens, output_tokens)
            self._observation.update(
                usage_details={"input": input_tokens, "output": output_tokens},
                **({} if cost is None else {"cost_details": {"total": float(cost)}}),
            )


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> Decimal | None:
    """Of one model call; None for a model without a price here."""
    if model not in AGENT_PRICES_USD_PER_MTOK:
        return None
    input_price, output_price = AGENT_PRICES_USD_PER_MTOK[model]
    cost = (input_tokens * input_price + output_tokens * output_price) / Decimal(10**6)
    return cost * (AGENT_LONG_PROMPT_FACTOR if input_tokens > AGENT_LONG_PROMPT_TOKENS else 1)


class Tracing:
    def __init__(self, client: Langfuse | None = None) -> None:
        self._client = client

    @contextmanager
    def step(self, kind: str, name: str, input: Any = None, **fields: Any) -> Iterator[Step]:
        """A step inside the one that is open now; `kind` is a Langfuse observation type."""
        if self._client is None:
            yield Step()
            return
        error = None
        with self._client.start_as_current_observation(
            as_type=kind, name=name, input=input, **fields
        ) as observation:
            try:
                yield Step(observation)
            except BaseException as raised:
                # Kept from the library, which would send the message and the traceback: they
                # may name hosts. The type is what the client of the agent sees as well.
                error = raised
                cause = raised
                while isinstance(cause, BaseExceptionGroup):  # a task group wraps the cause
                    cause = cause.exceptions[0]
                observation.update(level="ERROR", status_message=type(cause).__name__)
        if error is not None:
            raise error

    def score(
        self, trace_id: str | None, name: str, passed: bool, comment: str, *, environment: str
    ) -> None:
        """`environment` is that of the graded agent, not of this process."""
        if self._client and trace_id:
            self._client.create_score(
                trace_id=trace_id,
                name=name,
                value=float(passed),
                data_type="BOOLEAN",
                comment=comment or None,
                environment=environment,
            )

    async def send(self) -> None:
        """Sends what is recorded, for FLUSH_TIMEOUT_SECONDS at most."""
        if self._client is None:
            return
        with anyio.move_on_after(FLUSH_TIMEOUT_SECONDS) as deadline:
            try:
                await anyio.to_thread.run_sync(self._client.flush, abandon_on_cancel=True)
            except Exception:  # the answer is ready and paid for
                log.exception("the trace was not sent")
        if deadline.cancelled_caught:
            log.warning("the trace was not sent within %.0f s", FLUSH_TIMEOUT_SECONDS)


def from_environment(environ: Mapping[str, str] = os.environ) -> Tracing:
    given = [name for name in VARIABLES if environ.get(name)]
    if len(given) < len(VARIABLES):
        if given:
            missing = ", ".join(name for name in VARIABLES if name not in given)
            log.warning("tracing is off: %s not set", missing)
        return Tracing()
    public_key, secret_key, base_url = (environ[name].strip() for name in VARIABLES)
    # Cloud Run sets both: what a developer asks at home stays out of the service's figures,
    # and a change in them can be tied to the revision that brought it.
    in_cloud = bool(environ.get("K_SERVICE"))
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=base_url,
        environment=PRODUCTION if in_cloud else DEVELOPMENT,
        release=environ.get("K_REVISION"),
        # Only the steps recorded here: the MCP library opens spans of its own.
        should_export_span=is_langfuse_span,
    )
    return Tracing(client)
