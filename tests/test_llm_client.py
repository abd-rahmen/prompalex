"""Tests for MultiProviderLLMClient: 429 semaphore shrink, retries, truncation, Groq repair."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

from google.genai import errors as genai_errors
import groq
import httpx
import pytest

from src.llm import (
    AdaptiveConcurrencyGate,
    LLMClientError,
    MultiProviderLLMClient,
    StructuredOutputError,
    _extract_retry_after_seconds,
    _supports_zero_thinking_budget,
    is_truncated_finish_reason,
)
from src.schemas import ArchitectPayload
from tests.conftest import make_test_config


def _httpx_response(status: int) -> httpx.Response:
    req = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx.Response(status_code=status, request=req)


def _fake_groq_completion(
    content: str,
    finish_reason: str = "stop",
    model: str = "llama-3.1-8b-instant",
):
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )


async def test_adaptive_gate_shrinks_on_429():
    gate = AdaptiveConcurrencyGate(initial_limit=6, min_limit=1)
    assert gate.current_limit == 6
    await gate.shrink_on_429()
    assert gate.current_limit == 3
    await gate.shrink_on_429()
    assert gate.current_limit == 1
    await gate.shrink_on_429()
    assert gate.current_limit == 1
    assert gate.shrink_events == 2


async def test_provider_gates_shrink_independently(tmp_path):
    client = MultiProviderLLMClient(make_test_config(tmp_path))

    await client._gate_for_model("gemini-2.5-flash").shrink_on_429()

    assert client.gate.current_limit == 6
    assert client._gate_for_model("gemini-2.5-flash").current_limit == 3


async def test_client_aclose_closes_instantiated_providers(tmp_path):
    closed = []

    class FakeClient:
        async def aclose(self):
            closed.append(True)

    client = MultiProviderLLMClient(
        make_test_config(tmp_path),
        groq_client=FakeClient(),
    )
    await client.aclose()

    assert closed == [True]


def test_truncation_detection():
    assert is_truncated_finish_reason("length") is True
    assert is_truncated_finish_reason("MAX_TOKENS") is True
    assert is_truncated_finish_reason("FinishReason.MAX_TOKENS") is True
    assert is_truncated_finish_reason("stop") is False


def test_retry_after_extraction():
    err_hdr = groq.RateLimitError(
        "rate limit",
        response=httpx.Response(
            429,
            headers={"retry-after": "12.5"},
            request=httpx.Request("POST", "https://api.example.com"),
        ),
        body=None,
    )
    assert _extract_retry_after_seconds(err_hdr) == 12.5

    err_msg = RuntimeError("Rate limit reached. Please try again in 9.25s.")
    assert _extract_retry_after_seconds(err_msg) == 9.25


def test_gemini_thinking_budget_capability_detection():
    assert _supports_zero_thinking_budget("gemini-2.5-flash")
    assert _supports_zero_thinking_budget("models/gemini-3.1-flash-lite")
    assert not _supports_zero_thinking_budget("gemini-2.0-flash")
    assert not _supports_zero_thinking_budget("llama-3.1-8b-instant")


async def test_groq_retries_on_429_and_shrinks_concurrency_but_not_on_400(tmp_path):
    cfg = make_test_config(tmp_path)
    attempts = 0

    class FakeCompletions:
        async def create(self, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise groq.RateLimitError(
                    "rate limited",
                    response=_httpx_response(429),
                    body=None,
                )
            return _fake_groq_completion("OK", finish_reason="length")

    fake_groq = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    client = MultiProviderLLMClient(cfg, groq_client=fake_groq)

    resp = await client.generate_text(
        role="executor",
        model="llama-3.1-8b-instant",
        system_prompt="sys",
        user_prompt="hi",
        temperature=0.0,
    )
    assert attempts == 2
    assert client.gate.current_limit == 3
    assert resp.is_truncated is True
    assert resp.latency_ms >= 0.0

    # Non-retryable 400 BadRequestError must fail immediately without retries
    bad_attempts = 0

    class BadCompletions:
        async def create(self, **kwargs):
            nonlocal bad_attempts
            bad_attempts += 1
            raise groq.BadRequestError(
                "bad request",
                response=_httpx_response(400),
                body=None,
            )

    client2 = MultiProviderLLMClient(
        cfg,
        groq_client=SimpleNamespace(chat=SimpleNamespace(completions=BadCompletions())),
    )
    with pytest.raises(LLMClientError):
        await client2.generate_text(
            role="executor",
            model="llama-3.1-8b-instant",
            system_prompt="sys",
            user_prompt="hi",
            temperature=0.0,
        )
    assert bad_attempts == 1


async def test_timeout_triggers_retry_and_succeeds(tmp_path):
    cfg = make_test_config(tmp_path)
    calls = 0

    class SlowThenFastCompletions:
        async def create(self, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                await asyncio.sleep(0.15)
            return _fake_groq_completion("done")

    client = MultiProviderLLMClient(
        cfg,
        groq_client=SimpleNamespace(chat=SimpleNamespace(completions=SlowThenFastCompletions())),
    )
    resp = await client.generate_text(
        role="executor",
        model="llama-3.1-8b-instant",
        system_prompt="sys",
        user_prompt="hi",
        temperature=0.0,
        timeout_s=0.03,
    )
    assert calls == 2
    assert resp.content == "done"


async def test_httpx_timeout_retries_then_uses_fallback_model(tmp_path):
    cfg = make_test_config(tmp_path)
    cfg = replace(
        cfg,
        llm_max_retries=0,
        executor_fallback_models=("qwen/qwen3.8-27b",),
    )
    seen_models = []

    class TimeoutThenFallbackCompletions:
        async def create(self, **kwargs):
            seen_models.append(kwargs["model"])
            if kwargs["model"] == "llama-3.1-8b-instant":
                raise httpx.ReadTimeout("read timed out")
            return _fake_groq_completion("fallback", model=kwargs["model"])

    client = MultiProviderLLMClient(
        cfg,
        groq_client=SimpleNamespace(
            chat=SimpleNamespace(completions=TimeoutThenFallbackCompletions())
        ),
    )

    resp = await client.generate_text(
        role="executor",
        model="llama-3.1-8b-instant",
        system_prompt="sys",
        user_prompt="hi",
        temperature=0.0,
    )

    assert seen_models == ["llama-3.1-8b-instant", "qwen/qwen3.8-27b"]
    assert resp.model_used == "qwen/qwen3.8-27b"


async def test_groq_json_repair_retry(tmp_path):
    cfg = make_test_config(tmp_path)
    calls = 0

    class RepairCompletions:
        async def create(self, **kwargs):
            nonlocal calls
            calls += 1
            assert kwargs["response_format"] == {"type": "json_object"}
            if calls == 1:
                # Missing required 'targeted_failure' field
                return _fake_groq_completion(
                    '{"refined_prompt": "New prompt", "changes_made": ["x"]}'
                )
            return _fake_groq_completion(
                '{"refined_prompt": "New prompt", "changes_made": ["x"], "targeted_failure": "Missing keys"}'
            )

    client = MultiProviderLLMClient(
        cfg,
        groq_client=SimpleNamespace(chat=SimpleNamespace(completions=RepairCompletions())),
    )
    parsed, resp = await client.generate_structured(
        role="architect",
        model="llama-3.3-70b-versatile",
        system_prompt="sys",
        user_prompt="fix",
        schema=ArchitectPayload,
        temperature=0.2,
    )
    assert calls == 2
    assert parsed.refined_prompt == "New prompt"
    assert resp.usage.total_tokens == 30


async def test_groq_json_repair_fails_after_second_bad_output(tmp_path):
    cfg = make_test_config(tmp_path)

    class AlwaysBadCompletions:
        async def create(self, **kwargs):
            return _fake_groq_completion("{not valid json")

    client = MultiProviderLLMClient(
        cfg,
        groq_client=SimpleNamespace(chat=SimpleNamespace(completions=AlwaysBadCompletions())),
    )
    with pytest.raises(StructuredOutputError):
        await client.generate_structured(
            role="architect",
            model="llama-3.3-70b-versatile",
            system_prompt="sys",
            user_prompt="fix",
            schema=ArchitectPayload,
            temperature=0.2,
        )


async def test_gemini_sets_thinking_budget_zero_and_falls_back_if_unsupported(tmp_path):
    cfg = make_test_config(tmp_path)
    seen_configs = []

    class FakeModels:
        async def generate_content(self, *, model, contents, config):
            seen_configs.append(config)
            if len(seen_configs) == 1 and config.thinking_config is not None:
                raise genai_errors.ClientError(
                    400,
                    {"error": {"message": "thinking_budget is not supported for this model"}},
                )
            return SimpleNamespace(
                text='{"refined_prompt": "OK", "changes_made": ["a"], "targeted_failure": "b"}',
                model_version=model,
                candidates=[SimpleNamespace(finish_reason="STOP")],
                usage_metadata=SimpleNamespace(
                    prompt_token_count=20,
                    candidates_token_count=10,
                    total_token_count=30,
                ),
            )

    fake_gemini = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
    client = MultiProviderLLMClient(cfg, gemini_client=fake_gemini)

    parsed, resp = await client.generate_structured(
        role="judge",
        model="gemini-2.5-flash",
        system_prompt="sys",
        user_prompt="u",
        schema=ArchitectPayload,
        temperature=0.0,
        disable_thinking=True,
    )
    assert len(seen_configs) == 2
    assert seen_configs[0].thinking_config.thinking_budget == 0
    assert seen_configs[1].thinking_config is None
    assert parsed.refined_prompt == "OK"
    assert resp.usage.total_tokens == 30


async def test_groq_raw_response_tracks_remaining_requests_and_reset(tmp_path):
    cfg = make_test_config(tmp_path)

    class RawWrapper:
        def __init__(self, parsed, headers):
            self._parsed = parsed
            self.headers = headers

        async def parse(self):
            return self._parsed

    class RawCompletions:
        async def create(self, **kwargs):
            return RawWrapper(
                _fake_groq_completion("hello", model=kwargs["model"]),
                {
                    "x-ratelimit-limit-requests": "1000",
                    "x-ratelimit-remaining-requests": "48",
                    "x-ratelimit-reset-requests": "1m12s",
                    "x-ratelimit-remaining-tokens": "7500",
                },
            )

    fake_groq = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=RawCompletions()))
    )
    client = MultiProviderLLMClient(cfg, groq_client=fake_groq)
    resp = await client.generate_text(
        role="executor",
        model="qwen/qwen3.8-27b",
        system_prompt="sys",
        user_prompt="hi",
        temperature=0.0,
    )
    assert resp.content == "hello"
    rem, model, reset = client.min_groq_remaining_requests()
    assert rem == 48
    assert model == "qwen/qwen3.8-27b"
    assert reset == "1m12s"
