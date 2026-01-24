"""
Geometry Module
===============

Provides geometry generation and structural analysis.

Components:
- CadQueryEngine: Execute CadQuery code and export STL/images
- StructuralAnalyzer: Analyze mesh for structural weaknesses (MIT MechStyle approach)
"""

from src.geometry.cadquery_engine import (
    CadQueryEngine,
    GeometryResult,
    MeshInfo,
    generate_geometry,
)

from src.geometry.structural_analyzer import (
    StructuralAnalyzer,
    StructuralAnalysisResult,
    StructuralRisk,
    StressRegion,
    analyze_structural_integrity,
)

__all__ = [
    # CadQuery Engine
    "CadQueryEngine",
    "GeometryResult",
    "MeshInfo",
    "generate_geometry",
    # Structural Analysis
    "StructuralAnalyzer",
    "StructuralAnalysisResult",
    "StructuralRisk",
    "StressRegion",
    "analyze_structural_integrity",
]
