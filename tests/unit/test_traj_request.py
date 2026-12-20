"""Tests for request parameters, statuses, errors and cost (design 6.8)."""
import json
from pathlib import Path

import anthropic
import httpx2
import pytest

from nep_eval.provenance import REPO_DIR
from nep_traj_analysis.config import Prices, load_analysis_config
from nep_traj_analysis.prompts import load_prompt
from nep_traj_analysis.request import (
    RECORD_KEYS, MissingCredentialsError, build_params, call_model, cost_usd, is_retryable, make_client,
)
from traj_helpers import FakeClient, fake_trajectory_response, final

EXAMPLE = REPO_DIR / "llm-trajectory-analysis" / "configs" / "example.yaml"

PRICES = Prices(input=4.0, output=20.0, cache_write=5.0, cache_read=0.2)
ANY_OBJECT = {"type": "object"}   # a schema every JSON object matches
REQUEST = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls: type, status: int) -> Exception:
    """Builds an SDK status error as the client would raise it."""
    return cls("e", response=httpx2.Response(status, request=REQUEST), body=None)


def test_build_params_has_no_forbidden_keys() -> None:
    """Only model, max_tokens, system, messages and output_config are sent: no thinking, sampling or fallbacks."""
    llm = load_analysis_config(EXAMPLE).llm
    spec = load_prompt("trajectory_v1")
    p = build_params(spec, "hi", llm, api_schema=True)
    assert set(p) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert p["output_config"] == {"effort": "high", "format": {"type": "json_schema", "schema": spec.schema}}
    assert p["messages"] == [{"role": "user", "content": "hi"}] and p["system"] == spec.system
    assert (p["model"], p["max_tokens"]) == ("claude-opus-5-5", 32000)


def test_build_params_without_api_schema() -> None:
    """With api_schema=False no output format is sent, and the schema is appended to the system prompt instead.

    The trajectory_v1 schema compiles to a grammar larger than the API allows, even with every
    pattern and enum removed (real-API probes, 2026-12-02), so that call cannot use output_config.format.
    """
    llm = load_analysis_config(EXAMPLE).llm
    spec = load_prompt("trajectory_v1")
    p = build_params(spec, "hi", llm, api_schema=False)
    assert set(p) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert p["output_config"] == {"effort": "high"}
    assert p["system"].startswith(spec.system)
    appended = p["system"][len(spec.system):]
    head, tail = "\n\n<output_schema>\n", "\n</output_schema>\n"
    assert appended.startswith(head) and appended.endswith(tail)
    assert json.loads(appended.removeprefix(head).removesuffix(tail)) == spec.schema


def test_cost_formula() -> None:
    """Cost = sum of tokens x price / 1e6 over the four usage fields; None counts as 0."""
    usage = {"input_tokens": 1_000_000, "output_tokens": 500_000,
             "cache_creation_input_tokens": None, "cache_read_input_tokens": 0}
    assert cost_usd(usage, PRICES) == 4.0 + 10.0
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 2_000_000,
             "cache_read_input_tokens": 1_000_000}
    assert cost_usd(usage, PRICES) == pytest.approx(10.0 + 0.2)


@pytest.mark.parametrize("stop, text, status", [
    ("end_turn", '{"a": 1}', "ok"),
    ("end_turn", "{bad", "invalid_output"),
    ("end_turn", "[1, 2]", "invalid_output"),
    ("max_tokens", '{"a"', "max_tokens"),
    ("refusal", "", "refusal"),
    ("pause_turn", "", "invalid_output"),
])
def test_status_mapping(stop: str, text: str, status: str) -> None:
    """The stop reason and the JSON decide the status; every record has the same keys."""
    rec = call_model(FakeClient(lambda p: final(stop, text)), {"model": "m"}, PRICES, ANY_OBJECT)
    assert rec["status"] == status and set(rec) == set(RECORD_KEYS)
    assert rec["raw_text"] == text and rec["stop_reason"] == stop


def test_ok_record_has_usage_cost_and_parsed() -> None:
    """A good answer carries its parsed JSON, token usage and cost."""
    rec = call_model(FakeClient(lambda p: final("end_turn", '{"a": 1}', 1_000_000, 100_000)), {}, PRICES, ANY_OBJECT)
    assert rec["parsed"] == {"a": 1}
    assert rec["usage"]["input_tokens"] == 1_000_000 and rec["cost_usd"] == pytest.approx(4.0 + 2.0)
    assert rec["latency_s"] >= 0 and rec["error_type"] is None


@pytest.mark.parametrize("exc", [
    status_error(anthropic.RateLimitError, 429),
    status_error(anthropic.InternalServerError, 500),
    status_error(anthropic.InternalServerError, 529),
    status_error(anthropic.ConflictError, 409),
    anthropic.APITimeoutError(request=REQUEST),
    anthropic.APIConnectionError(request=REQUEST),
    # An error event inside a stream (for example overloaded_error) arrives with the stream's HTTP 200 status.
    status_error(anthropic.APIStatusError, 200),
    # A connection that drops or stalls mid-stream raises the transport's own error, not an anthropic.APIError.
    httpx2.RemoteProtocolError("peer closed connection without sending complete message body"),
    httpx2.ReadTimeout("stream stalled"),
])
def test_retryable_errors_become_api_error(exc: Exception) -> None:
    """Errors that persist after the SDK's own retries are recorded, not raised."""
    assert is_retryable(exc)
    rec = call_model(FakeClient(raises=exc), {}, PRICES, ANY_OBJECT)
    assert rec["status"] == "api_error" and rec["error_type"] == type(exc).__name__
    assert rec["cost_usd"] == 0.0 and set(rec) == set(RECORD_KEYS)


@pytest.mark.parametrize("cls, status", [
    (anthropic.BadRequestError, 400), (anthropic.AuthenticationError, 401),
    (anthropic.PermissionDeniedError, 403), (anthropic.NotFoundError, 404),
])
def test_config_errors_stop_the_run(cls: type, status: int) -> None:
    """400, 401, 403 and 404 are defects in the config or code, so they are raised."""
    exc = status_error(cls, status)
    assert not is_retryable(exc)
    with pytest.raises(cls):
        call_model(FakeClient(raises=exc), {}, PRICES, ANY_OBJECT)


CREDENTIAL_VARIABLES = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_CONFIG_DIR",
                        "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE", "ANTHROPIC_FEDERATION_RULE_ID",
                        "ANTHROPIC_ORGANIZATION_ID")


def isolate_credentials(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    """Removes every credential source the SDK reads, including the on-disk profile folder."""
    for name in CREDENTIAL_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    for name in ("APPDATA", "HOME", "USERPROFILE"):   # where the SDK looks for a saved profile
        monkeypatch.setenv(name, str(home))


def test_make_client_without_credentials_fails_fast(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """With no key, token or profile, the client is refused before any call, with a message saying what to set."""
    isolate_credentials(monkeypatch, tmp_path)
    with pytest.raises(MissingCredentialsError, match=r"ANTHROPIC_API_KEY.*\.env"):
        make_client(load_analysis_config(EXAMPLE).llm)


def test_make_client_uses_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """An API key in the environment is picked up."""
    isolate_credentials(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    assert make_client(load_analysis_config(EXAMPLE).llm).api_key == "sk-ant-test"


def test_answer_must_match_the_schema() -> None:
    """An answer that parses but breaks the schema is invalid_output, with every failing field named."""
    schema = load_prompt("trajectory_v1").schema
    good = fake_trajectory_response(3, ["O1"])
    rec = call_model(FakeClient(lambda p: final("end_turn", json.dumps(good))), {}, PRICES, schema)
    assert rec["status"] == "ok" and rec["parsed"] == good and rec["error_message"] is None

    bad = fake_trajectory_response(3, ["O1"])
    bad["transitions"][0]["tags"] = ["Refactor"]          # enum values are case-sensitive
    bad["contexts"][0]["context_id"] = "ctx1"             # breaks the ^C[0-9]+$ pattern
    del bad["uncertainties"]                              # a required field is missing
    bad["notes"] = "extra"                                # additionalProperties is false
    rec = call_model(FakeClient(lambda p: final("end_turn", json.dumps(bad))), {}, PRICES, schema)
    assert rec["status"] == "invalid_output" and rec["parsed"] is None
    message = rec["error_message"]
    assert message.startswith("answer does not match the schema: ")
    for where in ("transitions/0/tags/0", "contexts/0/context_id", "uncertainties", "notes"):
        assert where in message, where
