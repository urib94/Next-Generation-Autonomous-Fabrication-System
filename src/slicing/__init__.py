"""
Slicing Module
==============

Provides integration with OrcaSlicer for G-code generation.

Components:
- OrcaSlicerCLI: Command-line interface to OrcaSlicer
- SlicingProfile: Semantic slicing profiles (quality, strength, etc.)
"""

from src.slicing.orca_slicer_cli import (
    OrcaSlicerCLI,
    SlicingResult,
    SlicingProfile,
    SlicingError,
)

__all__ = [
    "OrcaSlicerCLI",
    "SlicingResult",
    "SlicingProfile",
    "SlicingError",
]
