"""
Tests for Base Agent Implementation
===================================
"""

import pytest
from unittest.mock import AsyncMock, patch

from src.agents import AgentResult, AgentRole, AgentStatus, BaseAgent


class MockAgent(BaseAgent[str, str]):
    """Concrete implementation of BaseAgent for testing."""

    def __init__(self, should_fail: bool = False, fail_count: int = 0):
        super().__init__(role=AgentRole.PLANNER, name="mock_agent")
        self.should_fail = should_fail
        self.fail_count = fail_count
        self._attempts = 0

    def validate_input(self, input_data: str) -> tuple[bool, str | None]:
        if not input_data:
            return False, "Input cannot be empty"
        if input_data == "invalid":
            return False, "Invalid input provided"
        return True, None

    async def process(self, input_data: str) -> AgentResult[str]:
        self._attempts += 1

        # Simulate transient failures
        if self.fail_count > 0 and self._attempts <= self.fail_count:
            raise RuntimeError(f"Simulated failure {self._attempts}")

        if self.should_fail:
            return AgentResult(
                output=None,
                status=AgentStatus.FAILED,
                error="Processing failed",
            )

        return AgentResult(
            output=f"Processed: {input_data}",
            status=AgentStatus.SUCCESS,
        )


class TestBaseAgent:
    """Tests for BaseAgent base class."""

    def test_agent_initialization(self):
        """Test agent initializes with correct defaults."""
        agent = MockAgent()

        assert agent.role == AgentRole.PLANNER
        assert agent.name == "mock_agent"
        assert agent.max_retries == 3
        assert agent.status == AgentStatus.IDLE

    def test_agent_custom_name(self):
        """Test agent with custom name."""
        agent = MockAgent()
        agent.name = "custom_agent"

        assert agent.name == "custom_agent"

    @pytest.mark.asyncio
    async def test_successful_processing(self):
        """Test successful agent processing."""
        agent = MockAgent()

        result = await agent.run("test input")

        assert result.is_success
        assert result.output == "Processed: test input"
        assert result.status == AgentStatus.SUCCESS
        assert "latency_seconds" in result.metrics
        assert result.metrics["attempts"] == 1

    @pytest.mark.asyncio
    async def test_input_validation_failure(self):
        """Test that invalid input is rejected."""
        agent = MockAgent()

        result = await agent.run("")

        assert not result.is_success
        assert result.status == AgentStatus.FAILED
        assert "Input cannot be empty" in result.error

    @pytest.mark.asyncio
    async def test_input_validation_invalid(self):
        """Test specific invalid input."""
        agent = MockAgent()

        result = await agent.run("invalid")

        assert not result.is_success
        assert "Invalid input provided" in result.error

    @pytest.mark.asyncio
    async def test_processing_failure(self):
        """Test handling of processing failure."""
        agent = MockAgent(should_fail=True)

        result = await agent.run("test input")

        assert not result.is_success
        assert result.status == AgentStatus.FAILED
        assert result.error == "Processing failed"

    @pytest.mark.asyncio
    async def test_retry_logic(self):
        """Test that agent retries on transient failures."""
        agent = MockAgent(fail_count=2)  # Fail first 2 attempts
        agent.max_retries = 3

        result = await agent.run("test input")

        # Should succeed on 3rd attempt
        assert result.is_success
        assert agent._attempts == 3
        assert result.metrics["attempts"] == 3

    @pytest.mark.asyncio
    async def test_retry_exhaustion(self):
        """Test that agent fails after max retries."""
        agent = MockAgent(fail_count=5)  # Fail more than max retries
        agent.max_retries = 3

        result = await agent.run("test input")

        assert not result.is_success
        assert agent._attempts == 3
        assert "All 3 attempts failed" in result.error

    def test_message_sending(self):
        """Test inter-agent message sending."""
        agent = MockAgent()

        message = agent.send_message(
            receiver=AgentRole.CODER,
            content="Test message",
            extra="metadata",
        )

        assert message.sender == AgentRole.PLANNER
        assert message.receiver == AgentRole.CODER
        assert message.content == "Test message"
        assert message.metadata["extra"] == "metadata"

    def test_message_broadcast(self):
        """Test broadcasting message to all agents."""
        agent = MockAgent()

        message = agent.send_message(
            receiver=None,  # Broadcast
            content="Broadcast message",
        )

        assert message.receiver is None

    def test_agent_reset(self):
        """Test agent reset clears state."""
        agent = MockAgent()
        agent.status = AgentStatus.SUCCESS
        agent._metrics = {"test": 123}
        agent.send_message(AgentRole.CODER, "test")

        agent.reset()

        assert agent.status == AgentStatus.IDLE
        assert agent._metrics == {}
        assert len(agent._message_history) == 0

    def test_agent_repr(self):
        """Test agent string representation."""
        agent = MockAgent()

        repr_str = repr(agent)

        assert "MockAgent" in repr_str
        assert "planner" in repr_str
        assert "idle" in repr_str


class TestAgentResult:
    """Tests for AgentResult dataclass."""

    def test_success_result(self):
        """Test successful result properties."""
        result = AgentResult(
            output="test output",
            status=AgentStatus.SUCCESS,
        )

        assert result.is_success
        assert not result.needs_refinement

    def test_failure_result(self):
        """Test failed result properties."""
        result = AgentResult(
            output=None,
            status=AgentStatus.FAILED,
            error="Something went wrong",
        )

        assert not result.is_success

    def test_needs_refinement(self):
        """Test needs_refinement detection."""
        result = AgentResult(
            output="partial",
            status=AgentStatus.SUCCESS,
            feedback="Error in geometry, needs fix",
        )

        assert result.needs_refinement

    def test_no_refinement_needed(self):
        """Test when no refinement is needed."""
        result = AgentResult(
            output="complete",
            status=AgentStatus.SUCCESS,
            feedback="Looks good!",
        )

        assert not result.needs_refinement
