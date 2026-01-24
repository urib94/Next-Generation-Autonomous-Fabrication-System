"""
Next-Generation Autonomous Fabrication System
==============================================

A multi-agent AI system for autonomous 3D printing that combines:
- Cloud LLMs (Gemini 2.5) for reasoning and code generation
- Local VLMs (Qwen2.5-VL) for visual inspection
- Local SLMs (Qwen2.5) for G-code validation
- Deterministic algorithms for math, slicing, and hardware control

Architecture based on LangGraph orchestration with PIVOT-style
iterative visual refinement for geometry design.

Supports:
- Bambu Lab P2S (single camera)
- Creality K2 Plus (dual camera)
"""

__version__ = "0.1.0"
__author__ = "Autonomous Fabrication Team"

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.orchestration.workflow_graph import FabricationWorkflow
    from src.agents.planner_agent import PlannerAgent
    from src.agents.coder_agent import CoderAgent
    from src.agents.critic_agent import CriticAgent
