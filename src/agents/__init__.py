"""
Base Agent Module
=================

Provides abstract base classes for all agents in the fabrication system.

Implements agent architecture from Source Document, Section 2.
"""

from __future__ import annotations

import abc
import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Generic, TypeVar

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)


class AgentRole(str, Enum):
    """Defined agent roles from the source document."""
    PLANNER = "planner"       # Task decomposition (Section 2.1)
    CODER = "coder"           # Code generation (Section 2.2)
    CRITIC = "critic"         # Visual feedback (Section 2.3)
    SLICER = "slicer"         # Slicer management (Section 3)
    EXECUTOR = "executor"     # G-code execution (Section 4)
    INSPECTOR = "inspector"   # Defect detection (Section 4)


class AgentStatus(str, Enum):
    """Agent execution status."""
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"       # Waiting for input/approval
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"


InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")


@dataclass
class AgentMessage:
    """
    Standard message format for inter-agent communication.
    
    Implements the structured communication pattern from Section 2.
    """
    sender: AgentRole
    receiver: AgentRole | None  # None = broadcast
    content: Any
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "sender": self.sender.value,
            "receiver": self.receiver.value if self.receiver else None,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


@dataclass
class AgentResult(Generic[OutputT]):
    """
    Standard result format for agent operations.
    
    Contains:
    - output: The primary result of the operation
    - status: Success/failure indicator
    - feedback: Optional feedback for iterative refinement
    - metrics: Performance metrics (latency, tokens, etc.)
    """
    output: OutputT | None
    status: AgentStatus
    feedback: str | None = None
    error: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    
    @property
    def is_success(self) -> bool:
        return self.status == AgentStatus.SUCCESS
    
    @property
    def needs_refinement(self) -> bool:
        """Check if feedback suggests refinement is needed."""
        return self.feedback is not None and "error" in self.feedback.lower()


class BaseAgent(abc.ABC, Generic[InputT, OutputT]):
    """
    Abstract base class for all agents in the system.
    
    Implements common functionality:
    - Lifecycle management (start, stop, reset)
    - Logging and metrics
    - Error handling
    - Message passing
    
    Subclasses must implement:
    - process(): Core agent logic
    - validate_input(): Input validation
    """
    
    def __init__(
        self,
        role: AgentRole,
        name: str | None = None,
        max_retries: int = 3,
    ):
        self.role = role
        self.name = name or f"{role.value}_agent"
        self.max_retries = max_retries
        self.status = AgentStatus.IDLE
        self._metrics: dict[str, Any] = {}
        self._message_history: list[AgentMessage] = []
        
        self.settings = get_settings()
        self.logger = structlog.get_logger(self.name)
    
    @abc.abstractmethod
    async def process(self, input_data: InputT) -> AgentResult[OutputT]:
        """
        Core processing logic for the agent.
        
        Must be implemented by subclasses.
        
        Args:
            input_data: The input to process
            
        Returns:
            AgentResult containing the output and status
        """
        pass
    
    @abc.abstractmethod
    def validate_input(self, input_data: InputT) -> tuple[bool, str | None]:
        """
        Validate input data before processing.
        
        Args:
            input_data: The input to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        pass
    
    async def run(self, input_data: InputT) -> AgentResult[OutputT]:
        """
        Execute the agent with retry logic and error handling.
        
        This is the main entry point for agent execution.
        """
        # Validate input
        is_valid, error_msg = self.validate_input(input_data)
        if not is_valid:
            return AgentResult(
                output=None,
                status=AgentStatus.FAILED,
                error=f"Input validation failed: {error_msg}",
            )
        
        self.status = AgentStatus.RUNNING
        start_time = datetime.now()
        
        # Retry loop
        last_error: str | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                self.logger.info(
                    "agent_execution_start",
                    attempt=attempt,
                    max_retries=self.max_retries,
                )
                
                result = await self.process(input_data)
                
                # Update metrics
                elapsed = (datetime.now() - start_time).total_seconds()
                result.metrics["latency_seconds"] = elapsed
                result.metrics["attempts"] = attempt
                
                self.status = result.status
                self.logger.info(
                    "agent_execution_complete",
                    status=result.status.value,
                    latency=elapsed,
                )
                
                return result
                
            except Exception as e:
                last_error = str(e)
                self.logger.warning(
                    "agent_execution_retry",
                    attempt=attempt,
                    error=last_error,
                )
                
                if attempt < self.max_retries:
                    await asyncio.sleep(1.0 * attempt)  # Exponential backoff
        
        # All retries exhausted
        self.status = AgentStatus.FAILED
        return AgentResult(
            output=None,
            status=AgentStatus.FAILED,
            error=f"All {self.max_retries} attempts failed. Last error: {last_error}",
        )
    
    def send_message(
        self,
        receiver: AgentRole | None,
        content: Any,
        **metadata: Any,
    ) -> AgentMessage:
        """Send a message to another agent or broadcast."""
        message = AgentMessage(
            sender=self.role,
            receiver=receiver,
            content=content,
            metadata=metadata,
        )
        self._message_history.append(message)
        return message
    
    def receive_message(self, message: AgentMessage) -> None:
        """Receive and process a message from another agent."""
        self._message_history.append(message)
        self.logger.debug(
            "message_received",
            sender=message.sender.value,
            content_type=type(message.content).__name__,
        )
    
    def reset(self) -> None:
        """Reset agent to initial state."""
        self.status = AgentStatus.IDLE
        self._metrics = {}
        self._message_history = []
    
    @property
    def metrics(self) -> dict[str, Any]:
        """Get current metrics."""
        return self._metrics.copy()
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(role={self.role.value}, status={self.status.value})"
