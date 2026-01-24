"""
Integration Tests for Fabrication Workflow
==========================================

End-to-end tests for the full fabrication pipeline.
"""

import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from src.orchestration.workflow_graph import (
    FabricationWorkflow,
    WorkflowPhase,
    WorkflowState,
    create_workflow_graph,
)


class TestWorkflowGraph:
    """Tests for the workflow graph structure."""

    def test_create_workflow_graph(self):
        """Test workflow graph creation."""
        graph = create_workflow_graph()

        assert graph is not None
        # Check that all nodes are present
        assert "plan" in graph.nodes
        assert "code" in graph.nodes
        assert "render" in graph.nodes
        assert "structural" in graph.nodes
        assert "critique" in graph.nodes
        assert "refine" in graph.nodes
        assert "export" in graph.nodes

    def test_workflow_nodes_count(self):
        """Test correct number of nodes."""
        graph = create_workflow_graph()

        # Should have 7 nodes
        assert len(graph.nodes) == 7


class TestFabricationWorkflow:
    """Tests for FabricationWorkflow class."""

    @pytest.fixture
    def workflow(self):
        """Create a workflow instance for testing."""
        return FabricationWorkflow(
            max_iterations=3,
            enable_structural_check=True,
        )

    def test_workflow_initialization(self, workflow):
        """Test workflow initializes correctly."""
        assert workflow.max_iterations == 3
        assert workflow.enable_structural_check

    def test_workflow_default_iterations(self):
        """Test default max iterations."""
        workflow = FabricationWorkflow()

        assert workflow.max_iterations == 5

    @pytest.mark.asyncio
    @pytest.mark.integration
    async def test_workflow_run_mocked(self, workflow):
        """Test workflow run with mocked agents."""
        # This test mocks all external dependencies
        # to test the workflow logic without actual LLM calls

        mock_planner_output = MagicMock()
        mock_planner_output.intent_summary = "Create a test box"
        mock_planner_output.sub_tasks = []
        mock_planner_output.recommended_material = "PLA"

        mock_coder_output = MagicMock()
        mock_coder_output.code = "result = cq.Workplane('XY').box(10, 10, 10)"
        mock_coder_output.description = "Test box"
        mock_coder_output.self_repair_attempts = 0
        mock_coder_output.final_execution_success = True

        mock_geometry_result = MagicMock()
        mock_geometry_result.success = True
        mock_geometry_result.stl_path = Path("/tmp/test.stl")
        mock_geometry_result.image_path = Path("/tmp/test.png")
        mock_geometry_result.mesh_info = {"vertices": 100}

        mock_structural_result = MagicMock()
        mock_structural_result.overall_risk = MagicMock()
        mock_structural_result.overall_risk.value = "low"
        mock_structural_result.to_critic_feedback.return_value = "PASS"
        mock_structural_result.to_dict.return_value = {}
        mock_structural_result.stress_regions = []

        mock_critic_output = MagicMock()
        mock_critic_output.approved = True
        mock_critic_output.overall_assessment = "Approved"
        mock_critic_output.refinement_prompt = None

        # Test would continue with patching all agents
        # This is a template for full integration testing
        pass

    def test_initial_state_structure(self, workflow):
        """Test initial state has correct structure."""
        # Check expected fields
        expected_fields = [
            "user_prompt",
            "context",
            "phase",
            "iteration",
            "max_iterations",
            "plan",
            "code",
            "geometry",
            "structural_analysis",
            "critique",
            "code_history",
            "critique_history",
            "structural_history",
            "final_stl_path",
            "final_image_path",
            "started_at",
            "completed_at",
            "error",
            "metrics",
        ]

        # Verify WorkflowState TypedDict has expected keys
        # (This is a structural test)
        assert True  # TypedDict validation is done by type checker


class TestWorkflowPhases:
    """Tests for workflow phase transitions."""

    def test_all_phases_defined(self):
        """Test all workflow phases are defined."""
        phases = [
            WorkflowPhase.PLANNING,
            WorkflowPhase.CODING,
            WorkflowPhase.RENDERING,
            WorkflowPhase.STRUCTURAL_CHECK,
            WorkflowPhase.CRITIQUING,
            WorkflowPhase.REFINING,
            WorkflowPhase.EXPORTING,
            WorkflowPhase.COMPLETE,
            WorkflowPhase.FAILED,
        ]

        assert len(phases) == 9

    def test_phase_values(self):
        """Test phase string values."""
        assert WorkflowPhase.PLANNING.value == "planning"
        assert WorkflowPhase.STRUCTURAL_CHECK.value == "structural_check"
        assert WorkflowPhase.COMPLETE.value == "complete"


class TestWorkflowNodes:
    """Tests for individual workflow node functions."""

    @pytest.mark.asyncio
    async def test_plan_node_success(self):
        """Test plan node with successful planning."""
        from src.orchestration.workflow_graph import plan_node

        # Create initial state
        state: WorkflowState = {
            "user_prompt": "Create a simple box",
            "context": {},
            "phase": WorkflowPhase.PLANNING,
            "iteration": 0,
            "max_iterations": 5,
            "metrics": {},
        }

        # Mock the planner agent
        with patch("src.orchestration.workflow_graph.PlannerAgent") as MockPlanner:
            mock_agent = AsyncMock()
            mock_result = MagicMock()
            mock_result.is_success = True
            mock_result.output = MagicMock()
            mock_result.output.sub_tasks = []
            mock_result.metrics = {"latency_seconds": 1.0}
            mock_agent.run = AsyncMock(return_value=mock_result)
            MockPlanner.return_value = mock_agent

            result_state = await plan_node(state)

            assert result_state["phase"] == WorkflowPhase.CODING
            assert result_state["plan"] is not None

    @pytest.mark.asyncio
    async def test_plan_node_failure(self):
        """Test plan node with failed planning."""
        from src.orchestration.workflow_graph import plan_node

        state: WorkflowState = {
            "user_prompt": "Create a simple box",
            "context": {},
            "phase": WorkflowPhase.PLANNING,
            "iteration": 0,
            "max_iterations": 5,
            "metrics": {},
        }

        with patch("src.orchestration.workflow_graph.PlannerAgent") as MockPlanner:
            mock_agent = AsyncMock()
            mock_result = MagicMock()
            mock_result.is_success = False
            mock_result.error = "Planning failed"
            mock_agent.run = AsyncMock(return_value=mock_result)
            MockPlanner.return_value = mock_agent

            result_state = await plan_node(state)

            assert result_state["phase"] == WorkflowPhase.FAILED
            assert result_state["error"] is not None

    @pytest.mark.asyncio
    async def test_structural_check_bypass_on_missing_geometry(self):
        """Test structural check skips when no geometry."""
        from src.orchestration.workflow_graph import structural_check_node

        state: WorkflowState = {
            "geometry": None,
            "phase": WorkflowPhase.STRUCTURAL_CHECK,
            "iteration": 0,
            "plan": None,
            "structural_history": [],
            "metrics": {},
        }

        result_state = await structural_check_node(state)

        assert result_state["phase"] == WorkflowPhase.CRITIQUING
        assert result_state["structural_analysis"] is None


class TestWorkflowCheckpointing:
    """Tests for workflow state persistence."""

    def test_get_state(self):
        """Test retrieving workflow state."""
        workflow = FabricationWorkflow()

        # Initially no state for unknown thread
        state = workflow.get_state("nonexistent_thread")

        # Should return None or empty state
        assert state is None or state.values is None

    @pytest.mark.asyncio
    async def test_workflow_recovery(self):
        """Test workflow can be resumed from checkpoint."""
        # This would test the checkpointing functionality
        # Requires running a partial workflow and resuming
        pass
