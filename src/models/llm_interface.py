"""
LLM Interface Module
====================

Unified interface for cloud LLMs (Gemini 2.5 family).

Provides:
- Automatic model selection based on operating mode
- Cost tracking
- Rate limiting
- Fallback handling
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import structlog

from src.config import OperatingMode, get_settings

logger = structlog.get_logger(__name__)


@dataclass
class LLMResponse:
    """Response from an LLM call."""
    content: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cost_usd: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelPricing:
    """Pricing information for a model."""
    input_per_million: float  # USD per million input tokens
    output_per_million: float  # USD per million output tokens


# Gemini 2.5 pricing (approximate)
GEMINI_PRICING = {
    "gemini-2.5-pro-preview-05-06": ModelPricing(11.25, 45.0),
    "gemini-2.5-flash-preview-05-20": ModelPricing(0.75, 3.0),
    "gemini-2.5-flash-lite-preview-06-17": ModelPricing(0.30, 1.20),
}


class LLMInterface:
    """
    Unified interface for cloud LLM calls.
    
    Handles:
    - Model selection based on task complexity
    - Cost tracking
    - Automatic retries
    """
    
    def __init__(
        self,
        default_model: str | None = None,
        max_retries: int = 3,
    ):
        self.settings = get_settings()
        self.default_model = default_model or self._get_default_model()
        self.max_retries = max_retries
        
        self._client = None
        self._total_cost = 0.0
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        
        self.logger = structlog.get_logger(self.__class__.__name__)
    
    def _get_default_model(self) -> str:
        """Get default model based on operating mode."""
        mode = self.settings.operating_mode
        
        if mode == OperatingMode.HIGH_FIDELITY:
            return self.settings.cloud.planner_model
        elif mode == OperatingMode.ECO:
            return self.settings.cloud.eco_model
        else:
            raise ValueError(f"Cloud LLM not available in {mode} mode")
    
    def _get_client(self):
        """Get or create the LangChain client."""
        if self._client is None:
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            self._client = ChatGoogleGenerativeAI(
                model=self.default_model,
                google_api_key=self.settings.cloud.api_key,
                temperature=self.settings.cloud.temperature,
                max_output_tokens=self.settings.cloud.max_tokens,
            )
            
            self.logger.info("llm_client_initialized", model=self.default_model)
        
        return self._client
    
    def _calculate_cost(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate cost for a request."""
        pricing = GEMINI_PRICING.get(model)
        if not pricing:
            return 0.0
        
        input_cost = (input_tokens / 1_000_000) * pricing.input_per_million
        output_cost = (output_tokens / 1_000_000) * pricing.output_per_million
        
        return input_cost + output_cost
    
    async def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: User prompt
            system_prompt: Optional system prompt
            model: Override model selection
            temperature: Override temperature
            max_tokens: Override max tokens
            
        Returns:
            LLMResponse with content and metadata
        """
        from langchain_core.messages import HumanMessage, SystemMessage
        
        model = model or self.default_model
        
        # Create custom client if parameters differ
        if model != self.default_model or temperature or max_tokens:
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            client = ChatGoogleGenerativeAI(
                model=model,
                google_api_key=self.settings.cloud.api_key,
                temperature=temperature or self.settings.cloud.temperature,
                max_output_tokens=max_tokens or self.settings.cloud.max_tokens,
            )
        else:
            client = self._get_client()
        
        # Build messages
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))
        
        # Call LLM with retry
        start_time = datetime.now()
        last_error = None
        
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await client.ainvoke(messages)
                break
            except Exception as e:
                last_error = e
                self.logger.warning(
                    "llm_retry",
                    attempt=attempt,
                    error=str(e),
                )
                if attempt < self.max_retries:
                    await asyncio.sleep(1.0 * attempt)
        else:
            raise last_error or Exception("LLM call failed")
        
        latency = (datetime.now() - start_time).total_seconds()
        
        # Extract token counts (approximate if not available)
        input_tokens = len(prompt) // 4  # Rough estimate
        output_tokens = len(response.content) // 4
        
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            input_tokens = response.usage_metadata.get("input_tokens", input_tokens)
            output_tokens = response.usage_metadata.get("output_tokens", output_tokens)
        
        cost = self._calculate_cost(model, input_tokens, output_tokens)
        
        # Track totals
        self._total_cost += cost
        self._total_input_tokens += input_tokens
        self._total_output_tokens += output_tokens
        
        self.logger.info(
            "llm_response",
            model=model,
            latency=latency,
            tokens=input_tokens + output_tokens,
            cost=cost,
        )
        
        return LLMResponse(
            content=response.content,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_seconds=latency,
            cost_usd=cost,
        )
    
    @property
    def total_cost(self) -> float:
        """Get total cost so far."""
        return self._total_cost
    
    @property
    def usage_summary(self) -> dict[str, Any]:
        """Get usage summary."""
        return {
            "total_cost_usd": self._total_cost,
            "total_input_tokens": self._total_input_tokens,
            "total_output_tokens": self._total_output_tokens,
        }
    
    def reset_usage(self) -> None:
        """Reset usage tracking."""
        self._total_cost = 0.0
        self._total_input_tokens = 0
        self._total_output_tokens = 0


# Convenience function for quick generation
async def generate_text(
    prompt: str,
    system_prompt: str | None = None,
    model: str | None = None,
) -> str:
    """
    Quick function to generate text from an LLM.
    
    Example:
        response = await generate_text("Explain how gears work")
    """
    llm = LLMInterface()
    response = await llm.generate(prompt, system_prompt, model)
    return response.content
