"""Async multi-provider LLM client with dynamic concurrency, timeouts, retries, and schema enforcement."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import inspect
import json
import random
import re
import time
from typing import Any, Protocol, TypeVar, runtime_checkable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import groq
import httpx
from pydantic import BaseModel, ValidationError

from src.config import AppConfig
from src.schemas import LLMResponse, LLMUsage

TModel = TypeVar("TModel", bound=BaseModel)


class LLMClientError(Exception):
    """Base error for unrecoverable LLM client failures."""


class MissingAPIKeyError(LLMClientError):
    """Raised when a required provider API key is missing."""


class AuthenticationFailedError(LLMClientError):
    """Raised when an API key is rejected as invalid or unauthorized."""


class NetworkError(LLMClientError):
    """Raised when the provider endpoint cannot be reached due to network failure."""


class ModelUnavailableError(LLMClientError):
    """Raised when the requested model and all fallbacks are unavailable."""


class StructuredOutputError(LLMClientError):
    """Raised when structured output fails validation after repair."""


class QuotaLimitZeroError(LLMClientError):
    """Raised when an API quota metric explicitly has limit: 0 on the current tier."""


class ImageGenerationBlockedError(LLMClientError):
    """Raised when image generation is blocked by safety filters or returns no image."""


@dataclass
class ImageGenerationResponse:
    """Generated image payload and telemetry returned by an image model."""

    image_bytes: bytes
    mime_type: str
    model_used: str
    latency_ms: float
    usage: LLMUsage = field(default_factory=LLMUsage)


@runtime_checkable
class LLMClient(Protocol):
    """Abstract interface implemented by live and mock LLM clients."""

    async def generate_text(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        """Generate an unstructured text completion."""
        ...

    async def generate_structured(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
        temperature: float,
        disable_thinking: bool = False,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> tuple[TModel, LLMResponse]:
        """Generate a JSON response validated against schema."""
        ...

    async def generate_image(
        self,
        *,
        model: str,
        prompt: str,
        aspect_ratio: str | None = None,
        timeout_s: float | None = None,
    ) -> ImageGenerationResponse:
        """Generate a single image from prompt and optional aspect ratio."""
        ...

    async def generate_structured_with_image(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str,
        schema: type[TModel],
        temperature: float,
        disable_thinking: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[TModel, LLMResponse]:
        """Evaluate an image with structured multimodal output."""
        ...


class AdaptiveConcurrencyGate:
    """Async semaphore-like gate whose concurrency limit shrinks automatically on 429s."""

    def __init__(self, initial_limit: int, min_limit: int = 1) -> None:
        self._limit = max(min_limit, initial_limit)
        self._min_limit = max(1, min_limit)
        self._active = 0
        self._condition = asyncio.Condition()
        self.shrink_events: int = 0

    @property
    def current_limit(self) -> int:
        """Return the current dynamic concurrency ceiling."""
        return self._limit

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[None]:
        """Acquire a concurrency slot bounded by the current adaptive ceiling."""
        async with self._condition:
            while self._active >= self._limit:
                await self._condition.wait()
            self._active += 1
        try:
            yield
        finally:
            async with self._condition:
                self._active -= 1
                self._condition.notify_all()

    async def shrink_on_429(self) -> int:
        """Halve concurrency limit (to floor) after a 429 rate-limit response."""
        async with self._condition:
            new_limit = max(self._min_limit, self._limit // 2)
            if new_limit < self._limit:
                self._limit = new_limit
                self.shrink_events += 1
            self._condition.notify_all()
            return self._limit


def is_truncated_finish_reason(finish_reason: str) -> bool:
    """Return True when finish_reason indicates output stopped at token limit."""
    normalized = finish_reason.strip().upper()
    return normalized in {"LENGTH", "MAX_TOKENS"} or "MAX_TOKENS" in normalized


def _infer_provider(model: str) -> str:
    lowered = model.lower().strip()
    if lowered.startswith("gemini") or lowered.startswith("models/gemini"):
        return "gemini"
    return "groq"


def _supports_zero_thinking_budget(model: str) -> bool:
    """Recognize Gemini model generations with explicit thinking-budget controls."""
    normalized = model.lower().strip()
    if normalized.startswith("models/"):
        normalized = normalized[len("models/") :]
    match = re.match(r"^gemini-(\d+)\.(\d+)(?:-|$)", normalized)
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (2, 5)


def _extract_status_code(exc: Exception) -> int | None:
    if isinstance(exc, genai_errors.APIError):
        return exc.code
    if isinstance(exc, groq.APIStatusError):
        return exc.status_code
    return None


def _is_retryable_error(exc: Exception) -> tuple[bool, bool]:
    """Return (should_retry, is_rate_limit_429)."""
    if isinstance(
        exc,
        (
            asyncio.TimeoutError,
            TimeoutError,
            groq.APITimeoutError,
            httpx.TimeoutException,
            groq.APIConnectionError,
            httpx.NetworkError,
            ConnectionError,
        ),
    ):
        return True, False
    if isinstance(exc, groq.RateLimitError):
        return True, True
    if isinstance(exc, groq.InternalServerError):
        return True, False
    if isinstance(exc, genai_errors.ServerError):
        return True, False
    status = _extract_status_code(exc)
    if status == 429:
        return True, True
    if status is not None and 500 <= status < 600:
        return True, False
    return False, False


def _is_model_unavailable_error(exc: Exception) -> bool:
    status = _extract_status_code(exc)
    if status == 404:
        return True
    msg = str(exc).lower()
    if status == 400 and any(
        hint in msg
        for hint in (
            "model_decommissioned",
            "decommissioned",
            "model not found",
            "does not exist",
            "no longer available",
            "not supported for generatecontent",
        )
    ):
        return True
    if isinstance(exc, groq.NotFoundError):
        return True
    return False


def _is_thinking_unsupported_error(exc: Exception) -> bool:
    status = _extract_status_code(exc)
    return status == 400 and not _is_model_unavailable_error(exc) and not _is_auth_error(exc)


def _is_auth_error(exc: Exception) -> bool:
    if isinstance(exc, (MissingAPIKeyError, groq.AuthenticationError, groq.PermissionDeniedError)):
        return True
    status = _extract_status_code(exc)
    if status in (401, 403):
        return True
    msg = str(exc).lower()
    if status == 400 and any(
        hint in msg
        for hint in ("api_key_invalid", "api key not valid", "invalid api key", "unauthorized")
    ):
        return True
    return False


def _is_network_error(exc: Exception) -> bool:
    if isinstance(
        exc, (groq.APIConnectionError, httpx.ConnectError, httpx.NetworkError, ConnectionError)
    ):
        return True
    msg = str(exc).lower()
    return any(
        hint in msg
        for hint in (
            "connection error",
            "name or service not known",
            "getaddrinfo failed",
            "nodename nor servname",
        )
    )


def _is_quota_zero_error(exc: Exception) -> bool:
    status = _extract_status_code(exc)
    if status != 429:
        return False
    msg = str(exc).lower()
    return "limit: 0" in msg or "limit:0" in msg


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    """Parse HTTP Retry-After header or Groq 'Please try again in X.Xs' hint."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_ra = headers.get("retry-after") or headers.get("Retry-After")
        if raw_ra is not None:
            try:
                val = float(raw_ra)
                if val > 0:
                    return val
            except ValueError:
                pass
    match = re.search(r"try again in ([0-9]+(?:\.[0-9]+)?)s", str(exc), re.IGNORECASE)
    if match:
        try:
            val = float(match.group(1))
            if val > 0:
                return val
        except ValueError:
            pass
    return None


class MultiProviderLLMClient:
    """Production async client wrapping google-genai and AsyncGroq."""

    def __init__(
        self,
        config: AppConfig,
        *,
        groq_client: groq.AsyncGroq | None = None,
        gemini_client: genai.Client | None = None,
    ) -> None:
        self.config = config
        self._provider_gates = {
            provider: AdaptiveConcurrencyGate(
                initial_limit=config.default_max_concurrency,
                min_limit=config.min_concurrency,
            )
            for provider in ("groq", "gemini")
        }
        self.gate = self._provider_gates["groq"]
        self._groq_client = groq_client
        self._gemini_client = gemini_client
        self._thinking_unsupported_models: set[str] = set()
        self.groq_rate_limits: dict[str, dict[str, str | int]] = {}

    async def aclose(self) -> None:
        """Close instantiated provider clients, awaiting asynchronous close methods."""
        for client in (self._groq_client, self._gemini_client):
            if client is None:
                continue
            closer = getattr(client, "aclose", None) or getattr(client, "close", None)
            if closer is None:
                continue
            result = closer()
            if inspect.isawaitable(result):
                await result

    def _gate_for_model(self, model: str) -> AdaptiveConcurrencyGate:
        return self._provider_gates[_infer_provider(model)]

    def _record_groq_headers(self, model: str, headers: Any) -> None:
        if headers is None:
            return
        entry: dict[str, str | int] = dict(self.groq_rate_limits.get(model, {}))
        for hdr_key, out_key, as_int in (
            ("x-ratelimit-limit-requests", "limit_requests", True),
            ("x-ratelimit-remaining-requests", "remaining_requests", True),
            ("x-ratelimit-reset-requests", "reset_requests", False),
            ("x-ratelimit-limit-tokens", "limit_tokens", True),
            ("x-ratelimit-remaining-tokens", "remaining_tokens", True),
            ("x-ratelimit-reset-tokens", "reset_tokens", False),
        ):
            val = headers.get(hdr_key)
            if val is None:
                continue
            if as_int:
                try:
                    entry[out_key] = int(val)
                except (TypeError, ValueError):
                    pass
            else:
                entry[out_key] = str(val)
        if entry:
            self.groq_rate_limits[model] = entry

    def min_groq_remaining_requests(self) -> tuple[int | None, str | None, str | None]:
        """Return (min_remaining_requests, model, reset_str) seen across Groq responses."""
        best: tuple[int | None, str | None, str | None] = (None, None, None)
        for model, info in self.groq_rate_limits.items():
            rem = info.get("remaining_requests")
            if isinstance(rem, int) and (best[0] is None or rem < best[0]):
                reset = info.get("reset_requests")
                best = (rem, model, str(reset) if reset is not None else None)
        return best

    def _get_groq(self) -> groq.AsyncGroq:
        if self._groq_client is not None:
            return self._groq_client
        if not self.config.groq_api_key:
            raise MissingAPIKeyError("GROQ_API_KEY is missing. Set it in .env.")
        self._groq_client = groq.AsyncGroq(
            api_key=self.config.groq_api_key,
            max_retries=0,
        )
        return self._groq_client

    def _get_gemini(self) -> genai.Client:
        if self._gemini_client is not None:
            return self._gemini_client
        if not self.config.gemini_api_key:
            raise MissingAPIKeyError("GEMINI_API_KEY is missing. Set it in .env.")
        self._gemini_client = genai.Client(api_key=self.config.gemini_api_key)
        return self._gemini_client

    def _candidate_models(self, role: str, primary: str) -> list[str]:
        provider = _infer_provider(primary)
        if role == "image":
            fallbacks = self.config.image_fallback_models
        elif provider == "gemini":
            fallbacks = self.config.gemini_fallback_models
        elif role == "architect":
            fallbacks = self.config.architect_fallback_models
        else:
            fallbacks = self.config.executor_fallback_models
        candidates = [primary]
        for fb in fallbacks:
            if fb not in candidates:
                candidates.append(fb)
        return candidates

    def _backoff_delay(self, attempt: int, exc: Exception | None = None) -> float:
        base = self.config.llm_backoff_base_seconds * (2**attempt)
        capped = min(base, self.config.llm_backoff_max_seconds)
        jitter = random.uniform(0.0, capped * 0.35)
        delay = capped + jitter
        if exc is not None:
            retry_after = _extract_retry_after_seconds(exc)
            if retry_after is not None:
                # Honor server cooldown up to a full minute bucket reset (unless test config uses tiny backoff)
                if self.config.llm_backoff_max_seconds >= 1.0:
                    progressive = retry_after + 0.5 * (attempt + 1) + random.uniform(0.1, 1.0)
                    delay = max(delay, min(progressive, 65.0))
        return delay

    async def _call_groq_once(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None,
        json_mode: bool,
        timeout_s: float,
    ) -> LLMResponse:
        client = self._get_groq()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        async with self._provider_gates["groq"].acquire():
            start = time.perf_counter()
            if hasattr(client.chat.completions, "with_raw_response"):
                raw_http = await asyncio.wait_for(
                    client.chat.completions.with_raw_response.create(**kwargs),
                    timeout=timeout_s,
                )
                self._record_groq_headers(model, getattr(raw_http, "headers", None))
                raw = await raw_http.parse()
            else:
                raw = await asyncio.wait_for(
                    client.chat.completions.create(**kwargs),
                    timeout=timeout_s,
                )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        choice = raw.choices[0] if raw.choices else None
        content = (choice.message.content or "") if choice and choice.message else ""
        finish_reason = str(choice.finish_reason or "stop") if choice else "unknown"
        usage_obj = raw.usage
        prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        total_tokens = int(
            getattr(usage_obj, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        )

        return LLMResponse(
            content=content,
            finish_reason=finish_reason,
            is_truncated=is_truncated_finish_reason(finish_reason),
            model_used=str(getattr(raw, "model", None) or model),
            latency_ms=latency_ms,
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )

    async def _call_gemini_once(
        self,
        *,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None,
        schema: type[BaseModel] | None,
        disable_thinking: bool,
        timeout_s: float,
        contents: Any = None,
    ) -> LLMResponse:
        client = self._get_gemini()

        async def _invoke(use_thinking_budget_zero: bool) -> Any:
            cfg_kwargs: dict[str, Any] = {
                "system_instruction": system_prompt,
                "temperature": temperature,
            }
            if max_tokens is not None:
                cfg_kwargs["max_output_tokens"] = max_tokens
            if schema is not None:
                cfg_kwargs["response_mime_type"] = "application/json"
                cfg_kwargs["response_schema"] = schema
            if use_thinking_budget_zero:
                cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=0)

            gen_config = genai_types.GenerateContentConfig(**cfg_kwargs)
            return await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=contents if contents is not None else user_prompt,
                    config=gen_config,
                ),
                timeout=timeout_s,
            )

        use_thinking = (
            disable_thinking
            and _supports_zero_thinking_budget(model)
            and model not in self._thinking_unsupported_models
        )

        async with self._provider_gates["gemini"].acquire():
            start = time.perf_counter()
            try:
                raw = await _invoke(use_thinking)
            except genai_errors.ClientError as exc:
                if use_thinking and _is_thinking_unsupported_error(exc):
                    self._thinking_unsupported_models.add(model)
                    raw = await _invoke(False)
                else:
                    raise
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        content = getattr(raw, "text", None) or ""
        finish_reason = "STOP"
        candidates = getattr(raw, "candidates", None) or []
        if candidates:
            fr = getattr(candidates[0], "finish_reason", None)
            if fr is not None:
                finish_reason = getattr(fr, "name", str(fr))
            if not content:
                parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
                content = "".join(getattr(p, "text", "") or "" for p in parts)

        usage_meta = getattr(raw, "usage_metadata", None)
        prompt_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage_meta, "total_token_count", 0) or (prompt_tokens + completion_tokens)
        )

        return LLMResponse(
            content=content,
            finish_reason=finish_reason,
            is_truncated=is_truncated_finish_reason(finish_reason),
            model_used=str(getattr(raw, "model_version", None) or model),
            latency_ms=latency_ms,
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )

    async def _call_with_retry_and_fallback(
        self,
        *,
        role: str,
        primary_model: str,
        call_fn_factory: Any,
    ) -> LLMResponse:
        candidates = self._candidate_models(role, primary_model)
        last_error: Exception | None = None

        for candidate_model in candidates:
            for attempt in range(self.config.llm_max_retries + 1):
                try:
                    return await call_fn_factory(candidate_model)
                except Exception as exc:  # noqa: BLE001 - classified explicitly below
                    last_error = exc
                    if isinstance(exc, groq.APIStatusError):
                        resp = getattr(exc, "response", None)
                        self._record_groq_headers(candidate_model, getattr(resp, "headers", None))
                    if _is_auth_error(exc):
                        raise AuthenticationFailedError(
                            f"Authentication failed: check GROQ_API_KEY / GEMINI_API_KEY in .env ({exc})"
                        ) from exc
                    if isinstance(exc, ImageGenerationBlockedError):
                        raise
                    if _is_model_unavailable_error(exc) or _is_quota_zero_error(exc):
                        break  # Try next fallback model immediately
                    should_retry, is_429 = _is_retryable_error(exc)
                    if is_429:
                        await self._gate_for_model(candidate_model).shrink_on_429()
                    if should_retry and attempt < self.config.llm_max_retries:
                        await asyncio.sleep(self._backoff_delay(attempt, exc))
                        continue
                    if _is_network_error(exc):
                        raise NetworkError(
                            f"Network connection failed while calling '{candidate_model}'. "
                            "Check internet connectivity or use 'Load saved example'."
                        ) from exc
                    if not should_retry:
                        raise LLMClientError(
                            f"Non-retryable LLM error on model '{candidate_model}': {exc}"
                        ) from exc
        if last_error is not None and _is_quota_zero_error(last_error):
            raise QuotaLimitZeroError(
                f"Quota exhausted (limit: 0) across models for '{primary_model}': {last_error}"
            ) from last_error
        if last_error is not None and _is_network_error(last_error):
            raise NetworkError(
                f"Network connection failed while calling '{primary_model}'. "
                "Check internet connectivity or use 'Load saved example'."
            ) from last_error
        if last_error is not None and not _is_model_unavailable_error(last_error):
            raise LLMClientError(
                f"LLM call failed after retries across fallback models for '{primary_model}': "
                f"{last_error}"
            ) from last_error
        raise ModelUnavailableError(
            f"All candidate models failed for '{primary_model}': {last_error}"
        )

    async def generate_text(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> LLMResponse:
        """Generate a plain-text completion with retries and model fallback."""
        effective_timeout = timeout_s or self.config.llm_call_timeout_seconds
        provider = _infer_provider(model)

        if provider == "gemini":
            return await self._call_with_retry_and_fallback(
                role=role,
                primary_model=model,
                call_fn_factory=lambda m: self._call_gemini_once(
                    model=m,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    schema=None,
                    disable_thinking=True,
                    timeout_s=effective_timeout,
                ),
            )

        return await self._call_with_retry_and_fallback(
            role=role,
            primary_model=model,
            call_fn_factory=lambda m: self._call_groq_once(
                model=m,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
                timeout_s=effective_timeout,
            ),
        )

    async def generate_structured(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        schema: type[TModel],
        temperature: float,
        disable_thinking: bool = False,
        max_tokens: int | None = None,
        timeout_s: float | None = None,
    ) -> tuple[TModel, LLMResponse]:
        """Generate structured output parsed and validated into schema."""
        effective_timeout = timeout_s or self.config.llm_call_timeout_seconds
        provider = _infer_provider(model)

        if provider == "gemini":
            resp = await self._call_with_retry_and_fallback(
                role=role,
                primary_model=model,
                call_fn_factory=lambda m: self._call_gemini_once(
                    model=m,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    schema=schema,
                    disable_thinking=disable_thinking,
                    timeout_s=effective_timeout,
                ),
            )
            try:
                parsed = schema.model_validate_json(resp.content)
            except (ValidationError, json.JSONDecodeError) as exc:
                raise StructuredOutputError(
                    f"Gemini structured response failed schema validation: {exc}"
                ) from exc
            resp.parsed = parsed.model_dump()
            return parsed, resp

        # Groq: json_object + Pydantic validation + ONE repair retry
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        groq_system = (
            f"{system_prompt}\n\n"
            "Return strictly valid JSON matching this JSON Schema:\n"
            f"{schema_json}"
        )

        resp1 = await self._call_with_retry_and_fallback(
            role=role,
            primary_model=model,
            call_fn_factory=lambda m: self._call_groq_once(
                model=m,
                system_prompt=groq_system,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=True,
                timeout_s=effective_timeout,
            ),
        )
        try:
            parsed = schema.model_validate_json(resp1.content)
            resp1.parsed = parsed.model_dump()
            return parsed, resp1
        except (ValidationError, json.JSONDecodeError) as first_err:
            repair_prompt = (
                "Your previous JSON response failed Pydantic validation.\n"
                f"Validation error:\n{first_err}\n\n"
                f"Previous output:\n{resp1.content}\n\n"
                "Return ONLY a corrected valid JSON object satisfying the schema."
            )
            resp2 = await self._call_with_retry_and_fallback(
                role=role,
                primary_model=resp1.model_used,
                call_fn_factory=lambda m: self._call_groq_once(
                    model=m,
                    system_prompt=groq_system,
                    user_prompt=repair_prompt,
                    temperature=0.0,
                    max_tokens=max_tokens,
                    json_mode=True,
                    timeout_s=effective_timeout,
                ),
            )
            combined_usage = resp1.usage + resp2.usage
            combined_resp = LLMResponse(
                content=resp2.content,
                finish_reason=resp2.finish_reason,
                is_truncated=resp2.is_truncated,
                model_used=resp2.model_used,
                latency_ms=round(resp1.latency_ms + resp2.latency_ms, 2),
                usage=combined_usage,
            )
            try:
                parsed = schema.model_validate_json(resp2.content)
            except (ValidationError, json.JSONDecodeError) as second_err:
                raise StructuredOutputError(
                    f"Groq JSON repair failed schema validation: {second_err}"
                ) from second_err
            combined_resp.parsed = parsed.model_dump()
            return parsed, combined_resp

    async def _call_gemini_image_once(
        self,
        *,
        model: str,
        prompt: str,
        aspect_ratio: str | None,
        timeout_s: float,
    ) -> ImageGenerationResponse:
        client = self._get_gemini()
        full_prompt = (
            f"{prompt}\n\nTarget aspect ratio: {aspect_ratio}."
            if aspect_ratio and aspect_ratio not in prompt
            else prompt
        )
        gen_config = genai_types.GenerateContentConfig(
            response_modalities=["IMAGE"],
        )

        async with self._gate_for_model(model).acquire():
            start = time.perf_counter()
            raw = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=full_prompt,
                    config=gen_config,
                ),
                timeout=timeout_s,
            )
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        candidates = getattr(raw, "candidates", None) or []
        finish_reason = "STOP"
        image_bytes = b""
        mime_type = "image/png"
        if candidates:
            fr = getattr(candidates[0], "finish_reason", None)
            if fr is not None:
                finish_reason = getattr(fr, "name", str(fr))
            parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline and getattr(inline, "data", None):
                    image_bytes = bytes(inline.data)
                    mime_type = str(getattr(inline, "mime_type", None) or "image/png")
                    break

        blocked_reasons = {
            "SAFETY",
            "IMAGE_SAFETY",
            "PROHIBITED_CONTENT",
            "IMAGE_PROHIBITED_CONTENT",
            "BLOCKLIST",
            "NO_IMAGE",
        }
        if any(tag in finish_reason.upper() for tag in blocked_reasons) or not image_bytes:
            raise ImageGenerationBlockedError(
                f"Image generation blocked or produced no image (finish_reason={finish_reason})"
            )

        usage_meta = getattr(raw, "usage_metadata", None)
        prompt_tokens = int(getattr(usage_meta, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage_meta, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage_meta, "total_token_count", 0) or (prompt_tokens + completion_tokens)
        )

        return ImageGenerationResponse(
            image_bytes=image_bytes,
            mime_type=mime_type,
            model_used=str(getattr(raw, "model_version", None) or model),
            latency_ms=latency_ms,
            usage=LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            ),
        )

    async def generate_image(
        self,
        *,
        model: str,
        prompt: str,
        aspect_ratio: str | None = None,
        timeout_s: float | None = None,
    ) -> ImageGenerationResponse:
        """Generate an image via Gemini with fallback handling."""
        effective_timeout = timeout_s or max(30.0, self.config.llm_call_timeout_seconds)
        return await self._call_with_retry_and_fallback(
            role="image",
            primary_model=model,
            call_fn_factory=lambda m: self._call_gemini_image_once(
                model=m,
                prompt=prompt,
                aspect_ratio=aspect_ratio,
                timeout_s=effective_timeout,
            ),
        )

    async def generate_structured_with_image(
        self,
        *,
        role: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        image_bytes: bytes,
        mime_type: str,
        schema: type[TModel],
        temperature: float,
        disable_thinking: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[TModel, LLMResponse]:
        """Inspect an image with Gemini Vision and validate into schema."""
        effective_timeout = timeout_s or self.config.llm_call_timeout_seconds
        image_part = genai_types.Part.from_bytes(data=image_bytes, mime_type=mime_type)
        resp = await self._call_with_retry_and_fallback(
            role=role,
            primary_model=model,
            call_fn_factory=lambda m: self._call_gemini_once(
                model=m,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=None,
                schema=schema,
                disable_thinking=disable_thinking,
                timeout_s=effective_timeout,
                contents=[image_part, user_prompt],
            ),
        )
        try:
            parsed = schema.model_validate_json(resp.content)
        except (ValidationError, json.JSONDecodeError) as exc:
            raise StructuredOutputError(
                f"Gemini vision structured response failed schema validation: {exc}"
            ) from exc
        resp.parsed = parsed.model_dump()
        return parsed, resp

    async def smoke_test_models(self) -> dict[str, dict[str, Any]]:
        """Smoke-test all configured role models and report resolved model IDs."""
        roles = [
            ("executor", self.config.executor_model),
            ("architect", self.config.architect_model),
            ("analyzer", self.config.analyzer_model),
            ("judge", self.config.judge_model),
        ]
        results: dict[str, dict[str, Any]] = {}
        for role, model in roles:
            resp = await self.generate_text(
                role=role,
                model=model,
                system_prompt="Reply with the single word OK.",
                user_prompt="Ping",
                temperature=0.0,
                max_tokens=128,
            )
            results[role] = {
                "configured_model": model,
                "model_used": resp.model_used,
                "fallback_used": resp.model_used != model,
                "latency_ms": resp.latency_ms,
                "tokens": resp.usage.total_tokens,
                "status": "ok",
            }
        try:
            img_resp = await self.generate_image(
                model=self.config.image_model,
                prompt="Minimal studio photograph of a blue ceramic mug on a wooden table",
            )
            results["image"] = {
                "configured_model": self.config.image_model,
                "model_used": img_resp.model_used,
                "fallback_used": img_resp.model_used != self.config.image_model,
                "latency_ms": img_resp.latency_ms,
                "tokens": img_resp.usage.total_tokens,
                "status": "ok",
            }
        except QuotaLimitZeroError as exc:
            results["image"] = {
                "configured_model": self.config.image_model,
                "model_used": self.config.image_model,
                "fallback_used": False,
                "latency_ms": 0.0,
                "tokens": 0,
                "status": f"quota_limit_0 ({exc})",
            }
        except LLMClientError as exc:
            results["image"] = {
                "configured_model": self.config.image_model,
                "model_used": self.config.image_model,
                "fallback_used": False,
                "latency_ms": 0.0,
                "tokens": 0,
                "status": f"error ({exc})",
            }
        return results
