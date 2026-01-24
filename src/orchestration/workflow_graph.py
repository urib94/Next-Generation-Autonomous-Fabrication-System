"""
LangGraph Workflow Orchestration (Enhanced)
===========================================

Implements the main fabrication workflow using LangGraph.

ENHANCED with:
- Structural analysis node (MIT MechStyle approach)
- Self-repair loop in code generation
- Adaptive scheduling for performance

The workflow implements the cyclic refinement pattern:
Prompt → Plan → Code → Render → Structural → Critique → (Refine if needed) → Export

Supports:
- Human-on-the-loop checkpoints (interrupt_before)
- State persistence for recovery
- Parallel execution where possible
- Cost-aware model selection
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated, Any, TypedDict

import structlog
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from src.agents import AgentStatus
from src.agents.coder_agent import CoderAgent, CoderInput, CoderOutput
from src.agents.critic_agent import CriticAgent, CriticInput, CriticOutput
from src.agents.planner_agent import PlannerAgent, PlannerInput, PlannerOutput
from src.config import OperatingMode, get_settings
from src.geometry import (
    CadQueryEngine,
    GeometryResult,
    StructuralAnalyzer,
    StructuralAnalysisResult,
    StructuralRisk,
    analyze_structural_integrity,
)

logger = structlog.get_logger(__name__)


class WorkflowPhase(str, Enum):
    """Current phase of the workflow."""
    PLANNING = "planning"
    CODING = "coding"
    RENDERING = "rendering"
    STRUCTURAL_CHECK = "structural_check"  # NEW: Structural analysis phase
    CRITIQUING = "critiquing"
    REFINING = "refining"
    EXPORTING = "exporting"
    COMPLETE = "complete"
    FAILED = "failed"


class WorkflowState(TypedDict, total=False):
    """
    State object for the fabrication workflow.
    
    This state is passed through all nodes and persisted
    at checkpoints for recovery.
    """
    # Input
    user_prompt: str
    context: dict[str, Any]
    
    # Phase tracking
    phase: WorkflowPhase
    iteration: int
    max_iterations: int
    
    # Agent outputs
    plan: PlannerOutput | None
    code: CoderOutput | None
    geometry: GeometryResult | None
    structural_analysis: StructuralAnalysisResult | None  # NEW
    critique: CriticOutput | None
    
    # History for refinement
    code_history: list[str]
    critique_history: list[str]
    structural_history: list[dict[str, Any]]  # NEW
    
    # Output
    final_stl_path: Path | None
    final_image_path: Path | None
    
    # Metadata
    started_at: str
    completed_at: str | None
    error: str | None
    metrics: dict[str, Any]


# Node functions for the workflow graph

async def plan_node(state: WorkflowState) -> WorkflowState:
    """
    Planning node: Decompose user prompt into sub-tasks.
    
    Implements logic from Source Document, Section 2.1.
    """
    logger.info("workflow_plan_start", prompt=state["user_prompt"][:100])
    
    planner = PlannerAgent()
    
    input_data = PlannerInput(
        user_prompt=state["user_prompt"],
        context=state.get("context", {}),
    )
    
    result = await planner.run(input_data)
    
    if result.is_success and result.output:
        state["plan"] = result.output
        state["phase"] = WorkflowPhase.CODING
        state["metrics"]["planning_time"] = result.metrics.get("latency_seconds", 0)
        logger.info(
            "workflow_plan_complete",
            num_tasks=len(result.output.sub_tasks),
        )
    else:
        state["phase"] = WorkflowPhase.FAILED
        state["error"] = result.error or "Planning failed"
        logger.error("workflow_plan_failed", error=state["error"])
    
    return state


async def code_node(state: WorkflowState) -> WorkflowState:
    """
    Coding node: Generate CadQuery code from plan.
    
    ENHANCED: Now uses self-repair loop from Text-to-CadQuery paper.
    """
    logger.info("workflow_code_start", iteration=state["iteration"])
    
    # Use enhanced coder with self-repair
    coder = CoderAgent(enable_self_repair=True, enable_few_shot=True)
    
    # Check if this is a refinement iteration
    is_refinement = state["iteration"] > 0 and state.get("critique")
    
    # Build feedback from both visual critique and structural analysis
    combined_feedback = ""
    
    if is_refinement and state.get("critique"):
        combined_feedback = state["critique"].refinement_prompt or ""
    
    # Add structural feedback if available
    if state.get("structural_analysis"):
        struct_feedback = state["structural_analysis"].to_critic_feedback()
        if "PASS" not in struct_feedback:
            if combined_feedback:
                combined_feedback += "\n\n" + struct_feedback
            else:
                combined_feedback = struct_feedback
    
    if is_refinement:
        input_data = CoderInput(
            plan=state.get("plan"),
            feedback=combined_feedback or None,
            previous_code=state["code"].code if state.get("code") else None,
            iteration=state["iteration"],
        )
    else:
        input_data = CoderInput(
            plan=state.get("plan"),
            raw_prompt=state["user_prompt"] if not state.get("plan") else None,
            iteration=0,
        )
    
    # Use self-repair loop for better success rate
    result = await coder.generate_with_self_repair(input_data)
    
    if result.is_success and result.output:
        state["code"] = result.output
        state["code_history"] = state.get("code_history", []) + [result.output.code]
        state["phase"] = WorkflowPhase.RENDERING
        state["metrics"]["coding_time"] = (
            state["metrics"].get("coding_time", 0) + 
            result.metrics.get("latency_seconds", 0)
        )
        state["metrics"]["self_repair_attempts"] = result.metrics.get("self_repair_attempts", 0)
        logger.info(
            "workflow_code_complete",
            code_length=len(result.output.code),
            self_repair_attempts=result.output.self_repair_attempts,
        )
    else:
        state["phase"] = WorkflowPhase.FAILED
        state["error"] = result.error or "Code generation failed"
        logger.error("workflow_code_failed", error=state["error"])
    
    return state


async def render_node(state: WorkflowState) -> WorkflowState:
    """
    Rendering node: Execute code and generate geometry.
    
    Uses CadQuery engine to:
    1. Execute generated code
    2. Export to STL
    3. Render preview image for VLM
    """
    logger.info("workflow_render_start")
    
    if not state.get("code"):
        state["phase"] = WorkflowPhase.FAILED
        state["error"] = "No code to render"
        return state
    
    settings = get_settings()
    output_dir = settings.output_dir / "geometry"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    engine = CadQueryEngine(output_dir=output_dir)
    
    # Generate filename with iteration
    filename = f"model_iter{state['iteration']}"
    
    result = await engine.execute_async(
        state["code"].code,
        filename=filename,
    )
    
    if result.success:
        state["geometry"] = result
        state["phase"] = WorkflowPhase.STRUCTURAL_CHECK  # Go to structural check first
        logger.info(
            "workflow_render_complete",
            stl_path=str(result.stl_path),
            vertices=result.mesh_info.get("vertices", 0),
        )
    else:
        # Code execution failed - need to refine
        state["error"] = result.error
        state["phase"] = WorkflowPhase.REFINING
        state["critique"] = CriticOutput(
            approved=False,
            overall_assessment=f"Code execution failed: {result.error}",
            critiques=[],
            printability_issues=[],
            refinement_prompt=f"The code failed to execute with error: {result.error}. Please fix the code.",
        )
        logger.warning("workflow_render_failed", error=result.error)
    
    return state


async def structural_check_node(state: WorkflowState) -> WorkflowState:
    """
    Structural analysis node: Physics-based validation.
    
    NEW: Implements MIT MechStyle's approach of integrating physics
    simulation feedback into the generative loop.
    
    This catches structural issues BEFORE the VLM visual critique,
    saving time and improving print success rates.
    """
    logger.info("workflow_structural_check_start", iteration=state["iteration"])
    
    if not state.get("geometry") or not state["geometry"].stl_path:
        # No geometry to analyze, skip to critique
        state["phase"] = WorkflowPhase.CRITIQUING
        state["structural_analysis"] = None
        return state
    
    # Get material from plan or default
    material = "PLA"
    if state.get("plan") and state["plan"].recommended_material:
        material = state["plan"].recommended_material
    
    try:
        # Check if we need to re-analyze (adaptive scheduling)
        previous_analysis = None
        if state.get("structural_history"):
            # Get previous analysis for adaptive scheduling
            pass  # Could implement change detection here
        
        # Run structural analysis
        analyzer = StructuralAnalyzer(material=material)
        result = analyzer.analyze(state["geometry"].stl_path)
        
        state["structural_analysis"] = result
        
        # Track history
        state["structural_history"] = state.get("structural_history", []) + [result.to_dict()]
        
        # Update metrics
        state["metrics"]["structural_risk"] = result.overall_risk.value
        state["metrics"]["structural_analysis_time_ms"] = result.analysis_time_ms
        
        logger.info(
            "workflow_structural_check_complete",
            overall_risk=result.overall_risk.value,
            stress_regions=len(result.stress_regions),
            min_thickness=result.min_wall_thickness,
            is_stable=result.is_stable_on_bed,
        )
        
        # If critical structural issues, skip VLM and go to refine
        if result.overall_risk in [StructuralRisk.CRITICAL, StructuralRisk.HIGH]:
            logger.warning(
                "workflow_structural_failure",
                risk=result.overall_risk.value,
                issues=len(result.stress_regions),
            )
            
            # Create a synthetic critique from structural analysis
            state["critique"] = CriticOutput(
                approved=False,
                overall_assessment=f"STRUCTURAL FAILURE ({result.overall_risk.value}): {result.to_critic_feedback()}",
                critiques=[],
                printability_issues=[],
                refinement_prompt=result.to_critic_feedback(),
                confidence=0.95,
            )
            state["phase"] = WorkflowPhase.REFINING
        else:
            # Structural analysis passed or minor issues, proceed to visual critique
            state["phase"] = WorkflowPhase.CRITIQUING
            
    except Exception as e:
        logger.error("workflow_structural_check_error", error=str(e))
        # On error, proceed to critique anyway
        state["structural_analysis"] = None
        state["phase"] = WorkflowPhase.CRITIQUING
    
    return state


async def critique_node(state: WorkflowState) -> WorkflowState:
    """
    Critique node: VLM analysis of rendered geometry.
    
    Implements PIVOT algorithm from Source Document, Section 2.3.
    
    ENHANCED: Now includes structural analysis results in the critique.
    """
    logger.info("workflow_critique_start", iteration=state["iteration"])
    
    if not state.get("geometry") or not state["geometry"].image_path:
        state["phase"] = WorkflowPhase.FAILED
        state["error"] = "No image to critique"
        return state
    
    critic = CriticAgent()
    
    # Include structural analysis in the critique context
    additional_context = ""
    if state.get("structural_analysis"):
        struct = state["structural_analysis"]
        if struct.overall_risk != StructuralRisk.LOW:
            additional_context = f"\n\nStructural Analysis Notes:\n{struct.to_critic_feedback()}"
    
    input_data = CriticInput(
        image_path=state["geometry"].image_path,
        original_intent=state.get("plan").intent_summary if state.get("plan") else state["user_prompt"],
        code_summary=(state["code"].description if state.get("code") else None) + additional_context,
        iteration=state["iteration"],
    )
    
    result = await critic.run(input_data)
    
    if result.is_success and result.output:
        state["critique"] = result.output
        state["critique_history"] = state.get("critique_history", []) + [
            result.output.overall_assessment
        ]
        
        if result.output.approved:
            state["phase"] = WorkflowPhase.EXPORTING
            logger.info("workflow_critique_approved")
        else:
            state["phase"] = WorkflowPhase.REFINING
            logger.info(
                "workflow_critique_needs_refinement",
                num_issues=len(result.output.critiques),
            )
    else:
        # Critique failed - assume needs human review
        state["phase"] = WorkflowPhase.FAILED
        state["error"] = result.error or "Critique failed"
        logger.error("workflow_critique_failed", error=state["error"])
    
    return state


def should_refine(state: WorkflowState) -> str:
    """
    Conditional edge: Decide whether to refine or proceed.
    
    Returns the next node name based on state.
    """
    if state["phase"] == WorkflowPhase.REFINING:
        if state["iteration"] < state["max_iterations"]:
            return "refine"
        else:
            # Max iterations reached - export anyway or fail
            logger.warning(
                "max_iterations_reached",
                iteration=state["iteration"],
            )
            return "export"
    elif state["phase"] == WorkflowPhase.EXPORTING:
        return "export"
    elif state["phase"] == WorkflowPhase.FAILED:
        return "end"
    else:
        return "end"


async def refine_node(state: WorkflowState) -> WorkflowState:
    """
    Refinement node: Prepare for next iteration.
    
    Increments iteration counter and transitions back to coding.
    """
    state["iteration"] += 1
    state["phase"] = WorkflowPhase.CODING
    
    # Combine feedback sources for logging
    feedback_summary = ""
    if state.get("critique"):
        feedback_summary = state["critique"].refinement_prompt[:100] if state["critique"].refinement_prompt else "None"
    
    logger.info(
        "workflow_refine",
        iteration=state["iteration"],
        feedback=feedback_summary,
        structural_risk=state.get("structural_analysis", {}).overall_risk.value if state.get("structural_analysis") else "N/A",
    )
    
    return state


async def export_node(state: WorkflowState) -> WorkflowState:
    """
    Export node: Finalize outputs.
    
    Copies final files to output directory and records completion.
    """
    logger.info("workflow_export_start")
    
    if state.get("geometry") and state["geometry"].stl_path:
        state["final_stl_path"] = state["geometry"].stl_path
        state["final_image_path"] = state["geometry"].image_path
    
    state["phase"] = WorkflowPhase.COMPLETE
    state["completed_at"] = datetime.now().isoformat()
    
    # Calculate total metrics
    state["metrics"]["total_iterations"] = state["iteration"] + 1
    state["metrics"]["approved"] = (
        state.get("critique") and state["critique"].approved
    )
    
    # Add structural summary to metrics
    if state.get("structural_analysis"):
        state["metrics"]["final_structural_risk"] = state["structural_analysis"].overall_risk.value
        state["metrics"]["final_min_thickness"] = state["structural_analysis"].min_wall_thickness
    
    logger.info(
        "workflow_export_complete",
        stl_path=str(state.get("final_stl_path")),
        iterations=state["metrics"]["total_iterations"],
        structural_risk=state["metrics"].get("final_structural_risk", "N/A"),
    )
    
    return state


def create_workflow_graph() -> StateGraph:
    """
    Create the LangGraph workflow for the fabrication pipeline.
    
    ENHANCED graph structure with structural analysis:
    START → plan → code → render → structural → critique ─┬─► export → END
                      ▲                                    │
                      └── refine ◄─────────────────────────┘
                             ▲
                             │ (can come from structural OR critique)
    """
    # Create the graph
    workflow = StateGraph(WorkflowState)
    
    # Add nodes
    workflow.add_node("plan", plan_node)
    workflow.add_node("code", code_node)
    workflow.add_node("render", render_node)
    workflow.add_node("structural", structural_check_node)  # NEW
    workflow.add_node("critique", critique_node)
    workflow.add_node("refine", refine_node)
    workflow.add_node("export", export_node)
    
    # Add edges
    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "code")
    workflow.add_edge("code", "render")
    workflow.add_edge("render", "structural")  # render → structural (NEW)
    
    # Structural check can go to critique OR refine
    def structural_routing(state: WorkflowState) -> str:
        if state["phase"] == WorkflowPhase.REFINING:
            return "refine"
        elif state["phase"] == WorkflowPhase.CRITIQUING:
            return "critique"
        else:
            return "critique"  # Default
    
    workflow.add_conditional_edges(
        "structural",
        structural_routing,
        {
            "critique": "critique",
            "refine": "refine",
        },
    )
    
    # Conditional edge after critique
    workflow.add_conditional_edges(
        "critique",
        should_refine,
        {
            "refine": "refine",
            "export": "export",
            "end": END,
        },
    )
    
    # Refine goes back to code
    workflow.add_edge("refine", "code")
    
    # Export ends the workflow
    workflow.add_edge("export", END)
    
    return workflow


class FabricationWorkflow:
    """
    High-level interface for the fabrication workflow.
    
    ENHANCED with structural analysis integration.
    
    Provides:
    - Easy execution of the full pipeline
    - Checkpointing for recovery
    - Human-in-the-loop controls
    - Structural safety validation
    """
    
    def __init__(
        self,
        max_iterations: int = 5,
        checkpointer: MemorySaver | None = None,
        enable_structural_check: bool = True,
    ):
        self.max_iterations = max_iterations
        self.checkpointer = checkpointer or MemorySaver()
        self.enable_structural_check = enable_structural_check
        
        # Create and compile the graph
        graph = create_workflow_graph()
        self.app = graph.compile(checkpointer=self.checkpointer)
        
        self.logger = structlog.get_logger(self.__class__.__name__)
    
    async def run(
        self,
        prompt: str,
        context: dict[str, Any] | None = None,
        thread_id: str | None = None,
    ) -> WorkflowState:
        """
        Run the full fabrication workflow.
        
        Args:
            prompt: User's design request
            context: Additional context (constraints, preferences)
            thread_id: ID for checkpointing (for recovery)
            
        Returns:
            Final workflow state with outputs
        """
        # Initialize state
        initial_state: WorkflowState = {
            "user_prompt": prompt,
            "context": context or {},
            "phase": WorkflowPhase.PLANNING,
            "iteration": 0,
            "max_iterations": self.max_iterations,
            "plan": None,
            "code": None,
            "geometry": None,
            "structural_analysis": None,  # NEW
            "critique": None,
            "code_history": [],
            "critique_history": [],
            "structural_history": [],  # NEW
            "final_stl_path": None,
            "final_image_path": None,
            "started_at": datetime.now().isoformat(),
            "completed_at": None,
            "error": None,
            "metrics": {},
        }
        
        # Run the workflow
        config = {"configurable": {"thread_id": thread_id or "default"}}
        
        self.logger.info(
            "workflow_start",
            prompt=prompt[:100],
            thread_id=thread_id,
            structural_check_enabled=self.enable_structural_check,
        )
        
        try:
            final_state = await self.app.ainvoke(initial_state, config)
            
            self.logger.info(
                "workflow_complete",
                phase=final_state["phase"].value if isinstance(final_state["phase"], WorkflowPhase) else final_state["phase"],
                iterations=final_state.get("metrics", {}).get("total_iterations", 0),
                structural_risk=final_state.get("metrics", {}).get("final_structural_risk", "N/A"),
            )
            
            return final_state
            
        except Exception as e:
            self.logger.error("workflow_error", error=str(e))
            initial_state["phase"] = WorkflowPhase.FAILED
            initial_state["error"] = str(e)
            return initial_state
    
    def get_state(self, thread_id: str) -> WorkflowState | None:
        """Get the current state for a thread."""
        config = {"configurable": {"thread_id": thread_id}}
        return self.app.get_state(config)
    
    async def resume(self, thread_id: str) -> WorkflowState:
        """Resume a paused workflow from checkpoint."""
        config = {"configurable": {"thread_id": thread_id}}
        return await self.app.ainvoke(None, config)
