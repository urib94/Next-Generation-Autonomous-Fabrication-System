"""
Tests for Coder Agent Implementation
====================================

Tests the code generation and self-repair functionality.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents import AgentStatus
from src.agents.coder_agent import (
    CoderAgent,
    CoderInput,
    CoderOutput,
    CADQUERY_IMPORTS,
)
from src.agents.planner_agent import PlannerOutput, SubTask, GeometryFeature


class TestCoderInput:
    """Tests for CoderInput dataclass."""

    def test_default_values(self):
        """Test default values are set correctly."""
        input_data = CoderInput()

        assert input_data.plan is None
        assert input_data.raw_prompt is None
        assert input_data.feedback is None
        assert input_data.previous_code is None
        assert input_data.iteration == 0
        assert input_data.execution_error is None
        assert input_data.max_self_repair_attempts == 3

    def test_with_plan(self):
        """Test input with a plan."""
        plan = PlannerOutput(
            original_prompt="Create a box",
            intent_summary="Simple box",
            sub_tasks=[],
            global_constraints=[],
        )
        input_data = CoderInput(plan=plan)

        assert input_data.plan == plan

    def test_with_error_feedback(self):
        """Test input with execution error for self-repair."""
        input_data = CoderInput(
            raw_prompt="Create a box",
            execution_error="No workplane specified",
            previous_code="import cadquery as cq\nbox = cq.box(10, 10, 10)",
        )

        assert input_data.execution_error is not None
        assert input_data.previous_code is not None


class TestCoderOutput:
    """Tests for CoderOutput dataclass."""

    def test_get_full_script(self):
        """Test full script generation."""
        output = CoderOutput(
            code="result = cq.Workplane('XY').box(10, 10, 10)",
            description="Simple box",
            imports=CADQUERY_IMPORTS,
        )

        script = output.get_full_script()

        assert "import cadquery as cq" in script
        assert "Simple box" in script
        assert "result = cq.Workplane" in script

    def test_default_export_format(self):
        """Test default export format is STL."""
        output = CoderOutput(
            code="result = cq.Workplane('XY').box(10, 10, 10)",
            description="Test",
            imports=[],
        )

        assert output.export_format == "stl"

    def test_self_repair_tracking(self):
        """Test self-repair attempt tracking."""
        output = CoderOutput(
            code="result = cq.Workplane('XY').box(10, 10, 10)",
            description="Test",
            imports=[],
            self_repair_attempts=2,
            final_execution_success=True,
        )

        assert output.self_repair_attempts == 2
        assert output.final_execution_success


class TestCoderAgent:
    """Tests for CoderAgent class."""

    @pytest.fixture
    def coder_agent(self):
        """Create a coder agent for testing."""
        return CoderAgent(
            max_retries=1,
            enable_self_repair=False,
            enable_few_shot=False,
        )

    def test_agent_initialization(self, coder_agent):
        """Test agent initializes correctly."""
        assert coder_agent.enable_self_repair is False
        assert coder_agent.enable_few_shot is False

    def test_input_validation_no_input(self, coder_agent):
        """Test validation fails without plan or prompt."""
        input_data = CoderInput()

        is_valid, error = coder_agent.validate_input(input_data)

        assert not is_valid
        assert "must be provided" in error

    def test_input_validation_with_prompt(self, coder_agent):
        """Test validation passes with raw prompt."""
        input_data = CoderInput(raw_prompt="Create a box")

        is_valid, error = coder_agent.validate_input(input_data)

        assert is_valid
        assert error is None

    def test_input_validation_with_plan(self, coder_agent):
        """Test validation passes with plan."""
        plan = PlannerOutput(
            original_prompt="Create a box",
            intent_summary="Simple box",
            sub_tasks=[],
            global_constraints=[],
        )
        input_data = CoderInput(plan=plan)

        is_valid, error = coder_agent.validate_input(input_data)

        assert is_valid

    def test_code_extraction_from_markdown(self, coder_agent):
        """Test extracting code from markdown blocks."""
        response = '''Here's the code:
```python
import cadquery as cq

result = cq.Workplane("XY").box(10, 10, 10)
```
'''
        extracted = coder_agent._extract_code(response)

        assert "import cadquery as cq" in extracted
        assert "result = cq.Workplane" in extracted
        assert "```" not in extracted

    def test_code_extraction_plain(self, coder_agent):
        """Test extracting plain code without markdown."""
        response = '''import cadquery as cq

result = cq.Workplane("XY").box(10, 10, 10)
'''
        extracted = coder_agent._extract_code(response)

        assert "import cadquery as cq" in extracted
        assert "result = cq.Workplane" in extracted

    def test_code_validation_valid(self, coder_agent):
        """Test validation of valid code."""
        code = '''import cadquery as cq

result = cq.Workplane("XY").box(10, 10, 10)
'''
        is_valid, warnings = coder_agent._validate_code(code)

        assert is_valid
        assert len(warnings) == 0

    def test_code_validation_missing_result(self, coder_agent):
        """Test validation catches missing result variable."""
        code = '''import cadquery as cq

box = cq.Workplane("XY").box(10, 10, 10)
'''
        is_valid, warnings = coder_agent._validate_code(code)

        assert is_valid  # Still valid, just has warnings
        assert any("result" in w for w in warnings)

    def test_code_validation_dangerous_import(self, coder_agent):
        """Test validation catches dangerous imports."""
        code = '''import os
import cadquery as cq

result = cq.Workplane("XY").box(10, 10, 10)
'''
        is_valid, warnings = coder_agent._validate_code(code)

        assert not is_valid
        assert any("os" in w for w in warnings)

    def test_code_validation_exec_usage(self, coder_agent):
        """Test validation catches exec() usage."""
        code = '''import cadquery as cq

exec("result = 1")
result = cq.Workplane("XY").box(10, 10, 10)
'''
        is_valid, warnings = coder_agent._validate_code(code)

        assert any("exec" in w for w in warnings)

    def test_build_prompt_with_raw_prompt(self, coder_agent):
        """Test prompt building with raw prompt."""
        input_data = CoderInput(raw_prompt="Create a 30x20x10mm box")

        prompt = coder_agent._build_prompt(input_data)

        assert "30x20x10mm box" in prompt
        assert "Generate CadQuery Python code" in prompt

    def test_build_prompt_with_feedback(self, coder_agent):
        """Test prompt building includes feedback."""
        input_data = CoderInput(
            raw_prompt="Create a box",
            feedback="Box is too small, make it larger",
        )

        prompt = coder_agent._build_prompt(input_data)

        assert "too small" in prompt
        assert "Visual Inspection" in prompt

    def test_build_prompt_with_error(self, coder_agent):
        """Test prompt building includes error for self-repair."""
        input_data = CoderInput(
            raw_prompt="Create a box",
            execution_error="No workplane specified",
            previous_code="box = cq.box(10, 10, 10)",
        )

        prompt = coder_agent._build_prompt(input_data)

        assert "ERROR CORRECTION MODE" in prompt
        assert "No workplane specified" in prompt
        assert "cq.box(10, 10, 10)" in prompt

    @pytest.mark.asyncio
    async def test_process_with_mock_llm(self, coder_agent, mock_gemini_client):
        """Test processing with mocked LLM."""
        with patch.object(coder_agent, '_get_llm_client', return_value=mock_gemini_client):
            input_data = CoderInput(raw_prompt="Create a box")

            result = await coder_agent.process(input_data)

            assert result.status == AgentStatus.SUCCESS
            assert result.output is not None
            assert "box" in result.output.code.lower()


class TestCoderAgentSelfRepair:
    """Tests for the self-repair functionality."""

    @pytest.fixture
    def coder_agent_with_repair(self):
        """Create a coder agent with self-repair enabled."""
        return CoderAgent(
            max_retries=1,
            enable_self_repair=True,
            enable_few_shot=False,
        )

    @pytest.mark.asyncio
    async def test_self_repair_success_first_try(self, coder_agent_with_repair):
        """Test self-repair succeeds on first try."""
        # Mock the LLM client
        mock_client = AsyncMock()
        mock_response = MagicMock()
        mock_response.content = '''```python
import cadquery as cq
result = cq.Workplane("XY").box(10, 10, 10)
```'''
        mock_client.ainvoke = AsyncMock(return_value=mock_response)

        # Mock the geometry engine to return success
        mock_geometry_result = MagicMock()
        mock_geometry_result.success = True
        mock_geometry_result.stl_path = "/tmp/test.stl"

        with patch.object(coder_agent_with_repair, '_get_llm_client', return_value=mock_client):
            with patch('src.agents.coder_agent.CadQueryEngine') as MockEngine:
                mock_engine_instance = MagicMock()
                mock_engine_instance.execute_async = AsyncMock(return_value=mock_geometry_result)
                MockEngine.return_value = mock_engine_instance

                input_data = CoderInput(raw_prompt="Create a box")
                result = await coder_agent_with_repair.generate_with_self_repair(input_data)

                assert result.status == AgentStatus.SUCCESS
                assert result.output.final_execution_success

    @pytest.mark.asyncio
    async def test_self_repair_after_failure(self, coder_agent_with_repair):
        """Test self-repair fixes code after initial failure."""
        mock_client = AsyncMock()

        # First response has an error (missing workplane)
        mock_response_1 = MagicMock()
        mock_response_1.content = '''```python
import cadquery as cq
result = cq.box(10, 10, 10)  # Wrong - no workplane
```'''

        # Second response is correct
        mock_response_2 = MagicMock()
        mock_response_2.content = '''```python
import cadquery as cq
result = cq.Workplane("XY").box(10, 10, 10)
```'''

        mock_client.ainvoke = AsyncMock(side_effect=[mock_response_1, mock_response_2])

        # Mock geometry engine - first fails, second succeeds
        mock_fail_result = MagicMock()
        mock_fail_result.success = False
        mock_fail_result.error = "No workplane specified"

        mock_success_result = MagicMock()
        mock_success_result.success = True
        mock_success_result.stl_path = "/tmp/test.stl"

        with patch.object(coder_agent_with_repair, '_get_llm_client', return_value=mock_client):
            with patch('src.agents.coder_agent.CadQueryEngine') as MockEngine:
                mock_engine_instance = MagicMock()
                mock_engine_instance.execute_async = AsyncMock(
                    side_effect=[mock_fail_result, mock_success_result]
                )
                MockEngine.return_value = mock_engine_instance

                input_data = CoderInput(raw_prompt="Create a box")
                result = await coder_agent_with_repair.generate_with_self_repair(input_data)

                assert result.status == AgentStatus.SUCCESS
                assert result.output.self_repair_attempts == 1


class TestCoderExamples:
    """Tests for the few-shot example system."""

    def test_get_examples_for_gear(self):
        """Test that gear examples are returned for gear prompts."""
        from src.agents.coder_examples import get_examples_for_prompt

        examples = get_examples_for_prompt("Create a spur gear with 20 teeth")

        assert len(examples) > 0
        assert any("gear" in ex.description.lower() for ex in examples)

    def test_get_examples_for_box(self):
        """Test that box examples are returned for box prompts."""
        from src.agents.coder_examples import get_examples_for_prompt

        examples = get_examples_for_prompt("Create a simple box")

        assert len(examples) > 0
        assert any("box" in ex.features for ex in examples)

    def test_get_repair_hint_for_workplane_error(self):
        """Test repair hint for workplane error."""
        from src.agents.coder_examples import get_repair_hint_for_error

        hint = get_repair_hint_for_error("No workplane specified")

        assert hint is not None
        assert "Workplane" in hint

    def test_get_repair_hint_for_fillet_error(self):
        """Test repair hint for fillet error."""
        from src.agents.coder_examples import get_repair_hint_for_error

        hint = get_repair_hint_for_error("Cannot fillet edge")

        assert hint is not None
        assert "fillet" in hint.lower()

    def test_format_examples_for_prompt(self):
        """Test example formatting for prompts."""
        from src.agents.coder_examples import (
            format_examples_for_prompt,
            get_examples_for_prompt,
        )

        examples = get_examples_for_prompt("Create a box with holes")
        formatted = format_examples_for_prompt(examples)

        assert "Reference Examples" in formatted
        assert "```python" in formatted
        assert "Common pitfalls" in formatted
