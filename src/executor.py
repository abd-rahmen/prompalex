"""Parallel prompt executor running test cases on the target Executor model."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from src.config import AppConfig
from src.llm import LLMClient
from src.schemas import LLMUsage, TestCase


@dataclass
class CaseExecution:
    """Raw output and telemetry produced by running a prompt on a single TestCase."""

    case: TestCase
    output_text: str
    finish_reason: str
    is_truncated: bool
    model_used: str
    latency_ms: float
    usage: LLMUsage


class PromptExecutor:
    """Executes a candidate prompt across all test cases in parallel."""

    def __init__(self, llm: LLMClient, config: AppConfig) -> None:
        self.llm = llm
        self.config = config

    async def execute_case(self, prompt_text: str, case: TestCase) -> CaseExecution:
        """Execute a candidate prompt on one test case using the Executor model."""
        response = await self.llm.generate_text(
            role="executor",
            model=self.config.executor_model,
            system_prompt=prompt_text,
            user_prompt=case.input_text,
            temperature=self.config.executor_temperature,
            max_tokens=self.config.executor_max_tokens,
        )
        return CaseExecution(
            case=case,
            output_text=response.content,
            finish_reason=response.finish_reason,
            is_truncated=response.is_truncated,
            model_used=response.model_used,
            latency_ms=response.latency_ms,
            usage=response.usage,
        )

    async def execute_batch(
        self, prompt_text: str, cases: list[TestCase]
    ) -> dict[str, CaseExecution]:
        """Run all cases concurrently with asyncio.gather and key results by case_id."""
        tasks = [self.execute_case(prompt_text, case) for case in cases]
        executions = await asyncio.gather(*tasks)
        return {item.case.case_id: item for item in executions}
