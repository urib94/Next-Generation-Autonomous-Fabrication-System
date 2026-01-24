"""
Planner Agent
=============

Implements logic from Source Document, Section 2.1 - Task Decomposition

The Planner Agent is responsible for:
1. Understanding user intent from natural language prompts
2. Decomposing complex requests into ordered sub-tasks
3. Identifying required geometry features and constraints
4. Generating structured task specifications for the Coder Agent

Uses Gemini 2.5 Pro for complex reasoning in high-fidelity mode,
or Gemini 2.5 Flash-Lite for simple tasks in eco-mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import structlog

from src.agents import AgentResult, AgentRole, AgentStatus, BaseAgent
from src.config import OperatingMode, get_settings

logger = structlog.get_logger(__name__)


class GeometryFeature(str, Enum):
    """Standard geometry features that can be requested."""
    BOX = "box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    CONE = "cone"
    TORUS = "torus"
    GEAR = "gear"
    THREAD = "thread"
    FILLET = "fillet"
    CHAMFER = "chamfer"
    HOLE = "hole"
    SLOT = "slot"
    SHELL = "shell"
    CUSTOM = "custom"


class ConstraintType(str, Enum):
    """Types of constraints for geometry."""
    DIMENSION = "dimension"      # Specific size requirements
    STRENGTH = "strength"        # Mechanical strength
    TOLERANCE = "tolerance"      # Precision requirements
    MATERIAL = "material"        # Material-specific constraints
    PRINTABILITY = "printability"  # 3D printing constraints


@dataclass
class GeometryConstraint:
    """A constraint on the geometry design."""
    type: ConstraintType
    description: str
    value: Any = None
    priority: int = 1  # 1 = highest priority


@dataclass
class SubTask:
    """
    A decomposed sub-task for the Coder Agent.
    
    Each sub-task represents a single geometry operation
    that can be translated to CadQuery code.
    """
    id: int
    description: str
    feature: GeometryFeature
    parameters: dict[str, Any]
    depends_on: list[int] = field(default_factory=list)
    constraints: list[GeometryConstraint] = field(default_factory=list)
    
    def to_prompt(self) -> str:
        """Convert to a prompt string for the Coder Agent."""
        params_str = ", ".join(f"{k}={v}" for k, v in self.parameters.items())
        deps_str = f" (depends on: {self.depends_on})" if self.depends_on else ""
        return f"Task {self.id}: Create {self.feature.value} with {params_str}{deps_str}"


@dataclass
class PlannerInput:
    """Input to the Planner Agent."""
    user_prompt: str
    context: dict[str, Any] = field(default_factory=dict)
    constraints: list[str] = field(default_factory=list)


@dataclass
class PlannerOutput:
    """Output from the Planner Agent."""
    original_prompt: str
    intent_summary: str
    sub_tasks: list[SubTask]
    global_constraints: list[GeometryConstraint]
    recommended_material: str | None = None
    estimated_complexity: int = 1  # 1-10 scale
    
    def to_coder_prompt(self) -> str:
        """Generate a structured prompt for the Coder Agent."""
        lines = [
            f"# Design Intent: {self.intent_summary}",
            f"# Complexity: {self.estimated_complexity}/10",
            "",
            "## Sub-Tasks:",
        ]
        
        for task in self.sub_tasks:
            lines.append(task.to_prompt())
        
        if self.global_constraints:
            lines.append("")
            lines.append("## Constraints:")
            for c in self.global_constraints:
                lines.append(f"- [{c.type.value}] {c.description}")
        
        return "\n".join(lines)


# System prompt for the Planner Agent
PLANNER_SYSTEM_PROMPT = """You are a Planner Agent for an autonomous 3D printing fabrication system.

Your role is to:
1. Understand the user's design intent from natural language
2. Decompose complex requests into ordered, atomic sub-tasks
3. Identify geometry features, dimensions, and constraints
4. Generate a structured plan for the Coder Agent

Output Format:
Return a JSON object with the following structure:
{
    "intent_summary": "Brief summary of what the user wants",
    "sub_tasks": [
        {
            "id": 1,
            "description": "What this step creates",
            "feature": "box|cylinder|sphere|cone|gear|thread|fillet|chamfer|hole|slot|shell|custom",
            "parameters": {"width": 10, "height": 20, ...},
            "depends_on": []
        },
        ...
    ],
    "global_constraints": [
        {
            "type": "dimension|strength|tolerance|material|printability",
            "description": "Constraint description",
            "value": optional_value
        }
    ],
    "recommended_material": "PLA|PETG|ABS|TPU|null",
    "estimated_complexity": 1-10
}

Guidelines:
- Break complex shapes into primitive operations (box, cylinder, boolean ops)
- Use depends_on to show which tasks must complete first
- Include printability constraints (overhangs, bridges, supports needed)
- For mechanical parts, note strength and tolerance requirements
- Estimate complexity based on number of features and precision needed
"""


class PlannerAgent(BaseAgent[PlannerInput, PlannerOutput]):
    """
    Planner Agent implementation.
    
    Implements logic from Source Document, Section 2.1:
    "The Planner Agent decomposes user prompts (e.g., 'Design a sturdy gear')
    into sub-tasks."
    """
    
    def __init__(
        self,
        max_retries: int = 3,
    ):
        super().__init__(
            role=AgentRole.PLANNER,
            name="planner_agent",
            max_retries=max_retries,
        )
        self._llm_client = None  # Lazy initialization
    
    def _get_llm_client(self):
        """Get or create the LLM client."""
        if self._llm_client is None:
            # Import here to avoid circular dependencies
            from langchain_google_genai import ChatGoogleGenerativeAI
            
            settings = get_settings()
            
            # Select model based on operating mode
            if settings.operating_mode == OperatingMode.HIGH_FIDELITY:
                model = settings.cloud.planner_model
            else:
                model = settings.cloud.eco_model
            
            self._llm_client = ChatGoogleGenerativeAI(
                model=model,
                google_api_key=settings.cloud.api_key,
                temperature=settings.cloud.temperature,
                max_output_tokens=settings.cloud.max_tokens,
            )
            
            self.logger.info("llm_client_initialized", model=model)
        
        return self._llm_client
    
    def validate_input(self, input_data: PlannerInput) -> tuple[bool, str | None]:
        """Validate the input prompt."""
        if not input_data.user_prompt:
            return False, "User prompt cannot be empty"
        
        if len(input_data.user_prompt) > 10000:
            return False, "User prompt exceeds maximum length (10000 chars)"
        
        return True, None
    
    async def process(self, input_data: PlannerInput) -> AgentResult[PlannerOutput]:
        """
        Process the user prompt and generate a decomposed plan.
        
        Implements the task decomposition logic from Section 2.1.
        """
        import json
        
        self.logger.info(
            "planner_processing_start",
            prompt_length=len(input_data.user_prompt),
        )
        
        try:
            llm = self._get_llm_client()
            
            # Build the prompt
            user_message = f"""User Request: {input_data.user_prompt}

Additional Context:
{json.dumps(input_data.context, indent=2) if input_data.context else "None"}

User-Specified Constraints:
{chr(10).join(f"- {c}" for c in input_data.constraints) if input_data.constraints else "None"}

Please analyze this request and output a structured plan in JSON format."""
            
            # Call the LLM
            from langchain_core.messages import HumanMessage, SystemMessage
            
            messages = [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ]
            
            response = await llm.ainvoke(messages)
            response_text = response.content
            
            # Parse the JSON response
            # Handle markdown code blocks if present
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            plan_data = json.loads(response_text.strip())
            
            # Convert to structured output
            sub_tasks = []
            for task_data in plan_data.get("sub_tasks", []):
                sub_task = SubTask(
                    id=task_data["id"],
                    description=task_data["description"],
                    feature=GeometryFeature(task_data.get("feature", "custom")),
                    parameters=task_data.get("parameters", {}),
                    depends_on=task_data.get("depends_on", []),
                    constraints=[
                        GeometryConstraint(
                            type=ConstraintType(c["type"]),
                            description=c["description"],
                            value=c.get("value"),
                        )
                        for c in task_data.get("constraints", [])
                    ],
                )
                sub_tasks.append(sub_task)
            
            global_constraints = [
                GeometryConstraint(
                    type=ConstraintType(c["type"]),
                    description=c["description"],
                    value=c.get("value"),
                )
                for c in plan_data.get("global_constraints", [])
            ]
            
            output = PlannerOutput(
                original_prompt=input_data.user_prompt,
                intent_summary=plan_data.get("intent_summary", ""),
                sub_tasks=sub_tasks,
                global_constraints=global_constraints,
                recommended_material=plan_data.get("recommended_material"),
                estimated_complexity=plan_data.get("estimated_complexity", 5),
            )
            
            self.logger.info(
                "planner_processing_complete",
                num_tasks=len(sub_tasks),
                complexity=output.estimated_complexity,
            )
            
            return AgentResult(
                output=output,
                status=AgentStatus.SUCCESS,
                metrics={
                    "num_sub_tasks": len(sub_tasks),
                    "complexity": output.estimated_complexity,
                },
            )
            
        except json.JSONDecodeError as e:
            self.logger.error("planner_json_parse_error", error=str(e))
            return AgentResult(
                output=None,
                status=AgentStatus.FAILED,
                error=f"Failed to parse LLM response as JSON: {e}",
            )
        except Exception as e:
            self.logger.error("planner_processing_error", error=str(e))
            return AgentResult(
                output=None,
                status=AgentStatus.FAILED,
                error=str(e),
            )
    
    async def quick_decompose(self, prompt: str) -> list[str]:
        """
        Quick decomposition for simple prompts.
        
        Returns a list of simple task descriptions without full planning.
        Useful for eco-mode operations.
        """
        input_data = PlannerInput(user_prompt=prompt)
        result = await self.run(input_data)
        
        if result.is_success and result.output:
            return [task.description for task in result.output.sub_tasks]
        return [prompt]  # Return original prompt if decomposition fails
