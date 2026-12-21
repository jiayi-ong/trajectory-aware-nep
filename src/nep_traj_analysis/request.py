"""One Claude API call: parameters, streaming, status, usage and cost (design 6.8).

This is the only module that imports anthropic, which is the optional `llm` extra.

Deliberate choices:
- No `thinking` field: Opus 5.5 always thinks adaptively and `effort` is the control.
- No sampling parameters.
- No server-side refusal `fallbacks`: they would silently relabel some
  trajectories with a different model and confound the label set.
- Streaming, because max_tokens is large; get_final_message() returns the whole answer.
- Every answer is checked locally against its prompt's full schema. The API
  can enforce a schema itself (output_config.format), but only when the
  schema compiles to a small enough grammar; trajectory_v1's does not (see
  build_params). The local check makes "ok" mean the same thing either way.
"""
import json
import time
from datetime import datetime, timezone

import anthropic
import httpx2  # anthropic's HTTP transport; its errors can escape the SDK mid-stream
import jsonschema

from nep_traj_analysis.config import LlmConfig, Prices
from nep_traj_analysis.prompts import PromptSpec

STATUSES = ("ok", "invalid_output", "max_tokens", "refusal", "api_error")
RECORD_KEYS = (
    "status", "request_id", "started_utc", "finished_utc", "latency_s", "stop_reason", "stop_details",
    "usage", "cost_usd", "raw_text", "parsed", "error_type", "error_message",
)
USAGE_FIELDS = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")

# Status codes worth another attempt in a later session: timeouts, conflicts,
# rate limits and server errors. Everything else (400, 401, 403, 404, ...) is a
# defect in the config or code and stops the run.
_RETRYABLE_STATUS = frozenset({408, 409, 429})


def build_params(spec: PromptSpec, user_text: str, llm: LlmConfig, *, api_schema: bool) -> dict:
    """Builds the request parameters for one call.

    With api_schema=True the API enforces the schema while the model writes
    (output_config.format). The API refuses a schema whose compiled grammar
    is too large, with a 400 "The compiled grammar is too large". Real-API
    probes on 2026-12-02 showed trajectory_v1's schema is too large even with
    every pattern and enum removed, while synthesis_v1's compiles. With
    api_schema=False no format is sent; the schema is appended to the system
    prompt inside <output_schema> tags, and call_model checks the answer.

    Args:
        spec: The loaded prompt.
        user_text: The rendered user message.
        llm: The model settings.
        api_schema: Whether the API enforces the schema.

    Returns:
        Exactly model, max_tokens, system, messages and output_config.
    """
    output_config: dict = {"effort": llm.effort}
    system = spec.system
    if api_schema:
        output_config["format"] = {"type": "json_schema", "schema": spec.schema}
    else:
        schema_text = json.dumps(spec.schema, indent=2, ensure_ascii=False)
        system = f"{spec.system}\n\n<output_schema>\n{schema_text}\n</output_schema>\n"
    return {
        "model": llm.model,
        "max_tokens": llm.max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user_text}],
        "output_config": output_config,
    }


def schema_errors(answer: dict, schema: dict) -> list[str]:
    """Lists every place where an answer breaks the schema, as "path: problem", sorted by path.

    Enum values are compared exactly, so a label that differs only in
    capitalization is an error, not silently accepted.
    """
    errors = jsonschema.Draft202012Validator(schema).iter_errors(answer)
    found = [("/".join(str(part) for part in error.absolute_path) or "(top level)", error.message) for error in errors]
    return [f"{path}: {message}" for path, message in sorted(found)]


class MissingCredentialsError(RuntimeError):
    """No API key, auth token or saved profile was found."""


def make_client(llm: LlmConfig) -> anthropic.Anthropic:
    """Creates the client; the SDK itself retries 429, 5xx and connection errors sdk_max_retries times.

    The SDK only reports missing credentials when the first request is built,
    which would happen once per call inside the worker threads. Checking here
    stops the stage before any call starts.

    Raises:
        MissingCredentialsError: If the SDK found no API key, auth token or profile.
    """
    client = anthropic.Anthropic(max_retries=llm.sdk_max_retries, timeout=llm.timeout_s)
    if client.api_key is None and client.auth_token is None and client.credentials is None:
        raise MissingCredentialsError(
            "no Anthropic API credentials found: set ANTHROPIC_API_KEY in the environment or in the .env "
            "file at the repository root (see llm-trajectory-analysis/README.md)")
    return client


def cost_usd(usage: dict, prices: Prices) -> float:
    """Cost = (input x input price + output x output price + cache writes x write price
    + cache reads x read price) / 1e6. Missing counts are 0.

    Thinking tokens are billed as output and are already inside output_tokens.
    """
    def tokens(field: str) -> int:
        return usage.get(field) or 0

    return (
        tokens("input_tokens") * prices.input
        + tokens("output_tokens") * prices.output
        + tokens("cache_creation_input_tokens") * prices.cache_write
        + tokens("cache_read_input_tokens") * prices.cache_read
    ) / 1e6


def is_retryable(exc: Exception) -> bool:
    """True for transient failures that should become api_error records instead of stopping the run.

    - Connection errors and timeouts, from the SDK or from the transport. A
      connection that drops or stalls mid-stream raises httpx2.TransportError,
      which the SDK does not wrap.
    - Status 408, 409, 429 or >= 500.
    - An error event inside a stream (for example overloaded_error). The SDK
      raises it with the stream's own HTTP status, which is below 400 because
      the request itself had succeeded.
    """
    if isinstance(exc, (anthropic.APIConnectionError, httpx2.TransportError)):
        return True
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code < 400 or exc.status_code in _RETRYABLE_STATUS or exc.status_code >= 500
    return False


def _now() -> str:
    """The current UTC time in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def call_model(client: object, params: dict, prices: Prices, schema: dict) -> dict:
    """Makes one streamed call and returns its record.

    Status rules: refusal and max_tokens follow the stop reason; end_turn is
    ok when the text parses as a JSON object that matches the schema, and
    invalid_output otherwise; any other stop reason is invalid_output; a
    retryable API error is api_error. Reference checks happen later, in the
    annotate stage.

    Args:
        client: An anthropic.Anthropic client, or a test fake with the same messages.stream.
        params: Parameters from build_params.
        prices: Prices per million tokens.
        schema: The prompt's JSON schema; every ok answer matches it.

    Returns:
        A record with exactly RECORD_KEYS.

    Raises:
        anthropic.APIError: For non-retryable API errors, which stop the run.
    """
    record = dict.fromkeys(RECORD_KEYS)
    record["started_utc"] = _now()
    start = time.monotonic()
    try:
        with client.messages.stream(**params) as stream:
            message = stream.get_final_message()
            # The final message of a stream has no _request_id; the stream carries the request-id header.
            request_id = getattr(stream, "request_id", None)
    except (anthropic.APIError, httpx2.TransportError) as exc:
        if not is_retryable(exc):
            raise
        record.update(
            status="api_error", request_id=getattr(exc, "request_id", None),
            usage=dict.fromkeys(USAGE_FIELDS, 0), cost_usd=0.0,
            error_type=type(exc).__name__, error_message=str(exc),
        )
    else:
        usage = {field: getattr(message.usage, field, None) for field in USAGE_FIELDS}
        text = "".join(block.text for block in message.content if block.type == "text")
        record.update(
            request_id=request_id, stop_reason=message.stop_reason,
            usage=usage, cost_usd=cost_usd(usage, prices), raw_text=text,
        )
        if message.stop_reason == "refusal":
            details = message.stop_details
            record.update(status="refusal", stop_details=details.model_dump() if details is not None else None)
        elif message.stop_reason == "max_tokens":
            record["status"] = "max_tokens"
        elif message.stop_reason == "end_turn":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                record.update(status="invalid_output", error_message=f"JSON does not parse: {exc}")
            else:
                if not isinstance(parsed, dict):
                    record.update(status="invalid_output", error_message="top-level JSON is not an object")
                elif errors := schema_errors(parsed, schema):
                    record.update(status="invalid_output",
                                  error_message="answer does not match the schema: " + "; ".join(errors))
                else:
                    record.update(status="ok", parsed=parsed)
        else:
            record.update(status="invalid_output", error_message=f"unexpected stop_reason {message.stop_reason}")
    record["finished_utc"] = _now()
    record["latency_s"] = round(time.monotonic() - start, 3)
    return record
