"""Fixed choices of the project that code in several modules needs."""

from datetime import date
from decimal import Decimal

# Slices that are collected. Adding one here is all the collector needs; the cost of
# extracting the new papers is a separate decision (CLAUDE.md).
CATEGORIES = ("cs.CL",)

# The history starts here and only grows; nothing older is stored (docs/adr/0003).
HISTORY_START = date(2025, 11, 1)

# Extraction (docs/adr/0005; the ceiling is CLAUDE.md's $20 for the whole extraction).
EXTRACTION_MODEL = "claude-haiku-5-5"
EXTRACTION_CEILING_USD = Decimal(20)

# Papers in one batch of a full run. The Batches API takes far more per batch; the parts are
# small so that a stop at the ceiling leaves the parts that fit sent and the rest waiting.
EXTRACTION_BATCH_SIZE = 5000

# Message Batches price per model, USD per million tokens (input, output). Claude Haiku 5.5
# for prompts up to 100,000 tokens (an abstract is far below): half of the standard
# $0.10 / $0.50. A run of a model that is not here cannot be submitted: its cost is unknown.
# Source: https://platform.claude.com/docs/en/about-claude/pricing#batch-processing
BATCH_PRICES_USD_PER_MTOK = {
    "claude-haiku-5-5": (Decimal("0.05"), Decimal("0.25")),
}

# Haiku 5.5 thinks by default and thinking counts toward max_tokens, so the cap is well
# above the few hundred tokens of the mentions. The cost estimate assumes every paper
# uses all of it: a batch is never allowed to cost more than the estimate said.
# In the pilot of 24 December 2026 the longest of 400 answers took 748 tokens (#6); twice that.
EXTRACTION_MAX_OUTPUT_TOKENS = 1536

# Models that reason when the request says nothing about it (claude-api skill, Haiku 5.5:
# adaptive thinking on by default). A run with reasoning sends no thinking parameter, so it
# is allowed only for these; for any other model what that request does is not known.
REASONING_BY_DEFAULT_MODELS = frozenset({"claude-haiku-5-5"})

# How many answers of the run to the paper's current abstract may be unusable (paid for but
# not in the schema, or a request the API rejects as errored) before the run gives up on
# the paper: it is not sent again in that run, and a full run does not wait for it to become
# current. Expired and canceled requests are not counted: they say nothing about the paper.
EXTRACTION_MAX_ATTEMPTS = 3

# A full run does not become current if more than this share of its scope, and more than
# one paper, was given up on: that is a broken prompt or model, not a few odd abstracts.
EXTRACTION_MAX_GIVEN_UP_SHARE = 0.01

# The most papers the daily job sends in one run. A normal day is some dozens; far more means
# the job was down for long or a full run was just switched to, and sending is a decision
# (the job stops, and the run is repeated with --max-extract-papers).
EXTRACTION_DAILY_MAX_PAPERS = 500

# The agent (docs/adr/0006; its ceiling is CLAUDE.md's $5). Moving it to a stronger model is
# the developer's decision.
AGENT_MODEL = "claude-haiku-5-5"

# USD per million tokens (input, output) for prompts up to AGENT_LONG_PROMPT_TOKENS; above that
# the price is AGENT_LONG_PROMPT_FACTOR times higher.
# Source: https://platform.claude.com/docs/en/models/haiku-5-5/overview
AGENT_PRICES_USD_PER_MTOK = {"claude-haiku-5-5": (Decimal("0.10"), Decimal("0.50"))}
AGENT_LONG_PROMPT_TOKENS = 100_000
AGENT_LONG_PROMPT_FACTOR = 5
# Haiku 5.5's default, stated so that a change of the default does not change the agent.
AGENT_EFFORT = "medium"
# Thinking counts toward it.
AGENT_MAX_OUTPUT_TOKENS = 8000
# Turns in which the model's tool calls are run; then it answers with what it has.
AGENT_MAX_TOOL_ROUNDS = 6
AGENT_MAX_QUESTION_CHARS = 1000
# Calls run for one question, over all turns: a turn may ask for any number at once.
AGENT_MAX_TOOL_CALLS = 12
# Of one tool result shown to the model. A default rising_entities answer (10 entities with 5
# papers each, titles of 100 characters) is about 14,000 characters and fits. 12 results of
# this size are 192,000 characters, about 77,000 tokens at 2.5 characters a token: under the
# 100,000 above which Haiku 5.5 costs five times more, with room for the prompt. An
# estimate, not a count.
AGENT_MAX_RESULT_CHARS = 16_000
# No retries: a repeated attempt would be paid for and missing from `usage`.
AGENT_MODEL_MAX_RETRIES = 0
# Without streaming nothing arrives until the answer is whole, so this covers all of it:
# AGENT_MAX_OUTPUT_TOKENS at 50 tokens a second is 160 seconds.
AGENT_MODEL_TIMEOUT_SECONDS = 180
# Of one request to the MCP server.
AGENT_MCP_TIMEOUT_SECONDS = 60
# For the whole service, counted in the memory of its single instance. One question is up to
# eight model calls (six tool rounds, the answer and its fix).
AGENT_REQUESTS_PER_MINUTE = 5
# The whole of one question; past it the graph is cancelled and the answer is 504. Below
# radar-agent's --timeout in deploy.yml (300): Cloud Run cuts a request there but leaves the
# code running, and it would go on calling the model. The margin covers a cold start. Above
# AGENT_MODEL_TIMEOUT_SECONDS, so that one slow call fails by its own timeout first.
AGENT_QUESTION_TIMEOUT_SECONDS = 270
