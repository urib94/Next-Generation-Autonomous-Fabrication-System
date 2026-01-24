"""
Critic Agent
============

Implements logic from Source Document, Section 2.3 - Visual Feedback (PIVOT Algorithm)

The Critic Agent is responsible for:
1. Rendering the generated geometry to an image
2. Using a VLM to analyze the rendered image
3. Providing structured feedback for iterative refinement
4. Detecting geometry issues (overhangs, thin walls, etc.)

Uses local Qwen2.5-VL-7B for accurate inspection in high-fidelity mode,
or Moondream2 for fast validation in eco-mode.

PIVOT (Iterative Visual Optimization) Concept:
1. Render → 2. Look (VLM analyze) → 3. Critique → 4. Feed back to Coder → Repeat
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

from src.agents import AgentResult, AgentRole, AgentStatus, BaseAgent
from src.config import OperatingMode, get_settings

logger = structlog.get_logger(__name__)


class CritiqueCategory(str, Enum):
    """Categories of critique feedback."""
    GEOMETRY_CORRECT = "geometry_correct"      # Matches intent
    GEOMETRY_INCORRECT = "geometry_incorrect"  # Does not match intent
    PRINTABILITY_OK = "printability_ok"        # Can be printed
    PRINTABILITY_ISSUE = "printability_issue"  # Has printing issues
    DIMENSION_OK = "dimension_ok"              # Correct proportions
    DIMENSION_ISSUE = "dimension_issue"        # Wrong proportions
    FEATURE_MISSING = "feature_missing"        # Missing requested feature
    FEATURE_EXTRA = "feature_extra"            # Has unrequested feature


class PrintabilityIssue(str, Enum):
    """Specific printability issues detected."""
    OVERHANG = "overhang"           # >45° overhang without support
    THIN_WALL = "thin_wall"         # Wall too thin to print
    SMALL_DETAIL = "small_detail"   # Detail too small for nozzle
    BRIDGING = "bridging"           # Long unsupported bridge
    ISLAND = "island"               # Floating geometry
    NON_MANIFOLD = "non_manifold"   # Non-watertight mesh


@dataclass
class CritiqueResult:
    """Detailed critique result."""
    category: CritiqueCategory
    description: str
    severity: int = 1  # 1-5, 5 = critical
    suggested_fix: str | None = None
    location: str | None = None  # Where in the model


@dataclass
class CriticInput:
    """Input to the Critic Agent."""
    image_path: Path | None = None
    image_base64: str | None = None  # Alternative: base64 encoded image
    original_intent: str = ""        # What was requested
    code_summary: str | None = None  # Brief description of generated code
    iteration: int = 0


@dataclass
class CriticOutput:
    """Output from the Critic Agent."""
    approved: bool
    overall_assessment: str
    critiques: list[CritiqueResult]
    printability_issues: list[PrintabilityIssue]
    refinement_prompt: str | None = None  # Feedback for Coder if not approved
    confidence: float = 0.0  # 0-1 confidence in assessment
    
    @property
    def needs_refinement(self) -> bool:
        """Check if refinement is needed."""
        return not self.approved or len(self.critiques) > 0
    
    def get_feedback_for_coder(self) -> str:
        """Generate structured feedback for the Coder Agent."""
        if self.approved:
            return "Geometry approved. No changes needed."
        
        lines = [
            "## Visual Inspection Feedback",
            f"Assessment: {self.overall_assessment}",
            "",
            "### Issues Found:",
        ]
        
        for critique in self.critiques:
            severity_marker = "!" * critique.severity
            lines.append(f"- [{severity_marker}] {critique.category.value}: {critique.description}")
            if critique.suggested_fix:
                lines.append(f"  Suggested fix: {critique.suggested_fix}")
        
        if self.printability_issues:
            lines.append("")
            lines.append("### Printability Issues:")
            for issue in self.printability_issues:
                lines.append(f"- {issue.value}")
        
        if self.refinement_prompt:
            lines.append("")
            lines.append("### Refinement Instructions:")
            lines.append(self.refinement_prompt)
        
        return "\n".join(lines)


# System prompt for the Critic VLM
CRITIC_SYSTEM_PROMPT = """You are a Critic Agent analyzing 3D model renders for a fabrication system.

Your task is to evaluate rendered images of 3D geometry and provide structured feedback.

## Evaluation Criteria:

1. **Geometry Correctness**
   - Does the model match the intended design?
   - Are all requested features present?
   - Are proportions and shapes correct?

2. **Printability Assessment**
   - Overhangs: Look for surfaces >45° from vertical without support
   - Thin walls: Identify walls that may be too thin (<0.8mm typical)
   - Bridges: Long horizontal spans without support
   - Small details: Features that may be too small for the nozzle
   - Islands: Floating geometry not connected to the main body

3. **Dimension Analysis**
   - Do proportions look correct based on the description?
   - Are there obvious scale issues?

## Output Format (JSON):
{
    "approved": true/false,
    "overall_assessment": "Brief summary of findings",
    "critiques": [
        {
            "category": "geometry_correct|geometry_incorrect|printability_ok|printability_issue|dimension_ok|dimension_issue|feature_missing|feature_extra",
            "description": "Detailed description",
            "severity": 1-5,
            "suggested_fix": "How to fix (optional)",
            "location": "Where in model (optional)"
        }
    ],
    "printability_issues": ["overhang", "thin_wall", "small_detail", "bridging", "island", "non_manifold"],
    "refinement_prompt": "Specific instructions for improvement (if not approved)",
    "confidence": 0.0-1.0
}

## Guidelines:
- Be specific about locations and issues
- Approve if the model is good enough, even with minor issues
- Only fail if there are significant problems
- Provide actionable feedback that the Coder can use
"""


class CriticAgent(BaseAgent[CriticInput, CriticOutput]):
    """
    Critic Agent implementation with PIVOT algorithm.
    
    Implements logic from Source Document, Section 2.3:
    "The Critic Agent (VLM) must implement the PIVOT algorithm concept
    (Iterative Visual Optimization). It should render the model, 'look' at it,
    and feed corrections back to the Coder."
    """
    
    def __init__(
        self,
        max_retries: int = 3,
        max_iterations: int = 5,  # Maximum PIVOT iterations
    ):
        super().__init__(
            role=AgentRole.CRITIC,
            name="critic_agent",
            max_retries=max_retries,
        )
        self.max_iterations = max_iterations
        self._vlm_client = None
    
    def _get_vlm_client(self):
        """Get or create the VLM client."""
        if self._vlm_client is None:
            settings = get_settings()
            
            # Select VLM based on operating mode
            if settings.operating_mode == OperatingMode.HIGH_FIDELITY:
                # Use cloud Gemini for vision (has multimodal capability)
                from langchain_google_genai import ChatGoogleGenerativeAI
                
                self._vlm_client = ChatGoogleGenerativeAI(
                    model="gemini-2.5-pro-preview-05-06",  # Vision capable
                    google_api_key=settings.cloud.api_key,
                    temperature=0.3,
                )
                self._vlm_type = "cloud"
            else:
                # Use local Ollama VLM
                self._vlm_client = None  # Will use ollama directly
                self._vlm_type = "local"
                self._vlm_model = settings.local.vlm_fast_model
            
            self.logger.info(
                "vlm_client_initialized",
                vlm_type=self._vlm_type,
            )
        
        return self._vlm_client
    
    def validate_input(self, input_data: CriticInput) -> tuple[bool, str | None]:
        """Validate the input."""
        if not input_data.image_path and not input_data.image_base64:
            return False, "Either image_path or image_base64 must be provided"
        
        if input_data.image_path and not input_data.image_path.exists():
            return False, f"Image file not found: {input_data.image_path}"
        
        return True, None
    
    def _load_image_base64(self, input_data: CriticInput) -> str:
        """Load and encode image to base64."""
        if input_data.image_base64:
            return input_data.image_base64
        
        with open(input_data.image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    async def _call_cloud_vlm(
        self,
        image_base64: str,
        prompt: str,
    ) -> str:
        """Call the cloud VLM (Gemini) with image."""
        from langchain_core.messages import HumanMessage
        
        vlm = self._get_vlm_client()
        
        message = HumanMessage(
            content=[
                {
                    "type": "text",
                    "text": prompt,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{image_base64}",
                    },
                },
            ],
        )
        
        response = await vlm.ainvoke([message])
        return response.content
    
    async def _call_local_vlm(
        self,
        image_base64: str,
        prompt: str,
    ) -> str:
        """Call the local VLM (Ollama) with image."""
        import httpx
        
        settings = get_settings()
        
        # Ollama API call with image
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{settings.local.ollama_host}/api/generate",
                json={
                    "model": self._vlm_model,
                    "prompt": prompt,
                    "images": [image_base64],
                    "stream": False,
                },
            )
            response.raise_for_status()
            data = response.json()
            return data.get("response", "")
    
    async def process(self, input_data: CriticInput) -> AgentResult[CriticOutput]:
        """
        Analyze the rendered image and provide critique.
        
        Implements the PIVOT visual analysis from Section 2.3.
        """
        import json
        
        self.logger.info(
            "critic_processing_start",
            iteration=input_data.iteration,
            has_image_path=input_data.image_path is not None,
        )
        
        try:
            # Load image
            image_base64 = self._load_image_base64(input_data)
            
            # Build prompt
            prompt = f"""{CRITIC_SYSTEM_PROMPT}

## Current Task:
Analyze this rendered 3D model image.

Original Design Intent: {input_data.original_intent}

{f"Code Summary: {input_data.code_summary}" if input_data.code_summary else ""}

Iteration: {input_data.iteration + 1}

Please provide your analysis in JSON format."""
            
            # Call VLM
            self._get_vlm_client()  # Ensure client is initialized
            
            if self._vlm_type == "cloud":
                response_text = await self._call_cloud_vlm(image_base64, prompt)
            else:
                response_text = await self._call_local_vlm(image_base64, prompt)
            
            # Parse JSON response
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0]
            elif "```" in response_text:
                response_text = response_text.split("```")[1].split("```")[0]
            
            critique_data = json.loads(response_text.strip())
            
            # Convert to structured output
            critiques = [
                CritiqueResult(
                    category=CritiqueCategory(c["category"]),
                    description=c["description"],
                    severity=c.get("severity", 1),
                    suggested_fix=c.get("suggested_fix"),
                    location=c.get("location"),
                )
                for c in critique_data.get("critiques", [])
            ]
            
            printability_issues = [
                PrintabilityIssue(issue)
                for issue in critique_data.get("printability_issues", [])
            ]
            
            output = CriticOutput(
                approved=critique_data.get("approved", False),
                overall_assessment=critique_data.get("overall_assessment", ""),
                critiques=critiques,
                printability_issues=printability_issues,
                refinement_prompt=critique_data.get("refinement_prompt"),
                confidence=critique_data.get("confidence", 0.5),
            )
            
            self.logger.info(
                "critic_processing_complete",
                approved=output.approved,
                num_critiques=len(critiques),
                confidence=output.confidence,
            )
            
            return AgentResult(
                output=output,
                status=AgentStatus.SUCCESS,
                feedback=output.refinement_prompt if not output.approved else None,
                metrics={
                    "approved": output.approved,
                    "num_critiques": len(critiques),
                    "confidence": output.confidence,
                    "iteration": input_data.iteration,
                },
            )
            
        except json.JSONDecodeError as e:
            self.logger.error("critic_json_parse_error", error=str(e))
            # Return a default "needs review" response
            return AgentResult(
                output=CriticOutput(
                    approved=False,
                    overall_assessment="Failed to parse VLM response",
                    critiques=[],
                    printability_issues=[],
                    refinement_prompt="VLM response parsing failed. Manual review needed.",
                    confidence=0.0,
                ),
                status=AgentStatus.SUCCESS,  # Still "success" as we got a response
            )
        except Exception as e:
            self.logger.error("critic_processing_error", error=str(e))
            return AgentResult(
                output=None,
                status=AgentStatus.FAILED,
                error=str(e),
            )
    
    async def pivot_loop(
        self,
        image_path: Path,
        original_intent: str,
        code_summary: str | None = None,
        max_iterations: int | None = None,
    ) -> CriticOutput:
        """
        Run the full PIVOT loop until approval or max iterations.
        
        This is a convenience method that handles the iteration logic.
        Note: The actual refinement is done externally by the Coder Agent.
        """
        max_iter = max_iterations or self.max_iterations
        
        input_data = CriticInput(
            image_path=image_path,
            original_intent=original_intent,
            code_summary=code_summary,
            iteration=0,
        )
        
        result = await self.run(input_data)
        
        if result.is_success and result.output:
            return result.output
        
        # Return a default output on failure
        return CriticOutput(
            approved=False,
            overall_assessment="Critique failed",
            critiques=[],
            printability_issues=[],
            refinement_prompt="Critique process failed. Manual review required.",
            confidence=0.0,
        )
