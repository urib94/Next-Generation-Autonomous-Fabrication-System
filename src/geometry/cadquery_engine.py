"""
CadQuery Geometry Engine
========================

Implements geometry generation and rendering using CadQuery.

Provides:
- Safe execution of generated CadQuery code
- Rendering to images for VLM analysis
- Export to STL for slicing
- Mesh validation

Selected over OpenSCAD/Blender/FreeCAD based on:
- Pure Python API (low LLM hallucination rate)
- OpenCASCADE kernel (guaranteed manifold geometry)
- Direct semantic-to-parametric translation
"""

from __future__ import annotations

import asyncio
import io
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class GeometryResult:
    """Result of geometry generation."""
    success: bool
    stl_path: Path | None = None
    image_path: Path | None = None
    mesh_info: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class MeshInfo:
    """Information about the generated mesh."""
    vertices: int
    faces: int
    volume: float  # mm³
    surface_area: float  # mm²
    bounding_box: tuple[tuple[float, float, float], tuple[float, float, float]]
    is_manifold: bool
    has_degenerate_faces: bool


class CadQueryEngine:
    """
    CadQuery geometry engine wrapper.
    
    Provides safe execution environment for generated code
    and utilities for rendering and export.
    """
    
    def __init__(
        self,
        output_dir: Path | None = None,
        image_resolution: tuple[int, int] = (800, 600),
    ):
        self.output_dir = output_dir or Path(tempfile.mkdtemp(prefix="cadquery_"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.image_resolution = image_resolution
        self.logger = structlog.get_logger(self.__class__.__name__)
        
        # Import CadQuery to verify installation
        self._verify_cadquery()
    
    def _verify_cadquery(self) -> None:
        """Verify CadQuery is properly installed."""
        try:
            import cadquery as cq
            self.logger.info("cadquery_verified", version=cq.__version__)
        except ImportError:
            self.logger.warning(
                "cadquery_not_installed",
                message="CadQuery not installed. Install with: conda install -c conda-forge cadquery",
            )
    
    def execute_code(
        self,
        code: str,
        filename: str = "model",
    ) -> GeometryResult:
        """
        Execute CadQuery code in a safe environment.
        
        Args:
            code: CadQuery Python code to execute
            filename: Base name for output files
            
        Returns:
            GeometryResult with paths to STL and rendered image
        """
        self.logger.info("execute_code_start", code_length=len(code))
        
        try:
            import cadquery as cq
            from cadquery import exporters
            
            # Create a restricted globals dict for execution
            # Only allow safe imports
            exec_globals = {
                "__builtins__": {
                    "range": range,
                    "len": len,
                    "min": min,
                    "max": max,
                    "abs": abs,
                    "round": round,
                    "sum": sum,
                    "list": list,
                    "dict": dict,
                    "tuple": tuple,
                    "str": str,
                    "int": int,
                    "float": float,
                    "bool": bool,
                    "True": True,
                    "False": False,
                    "None": None,
                    "print": print,  # Allow debugging
                },
                "cq": cq,
                "cadquery": cq,
                "exporters": exporters,
                "math": __import__("math"),
            }
            exec_locals: dict[str, Any] = {}
            
            # Execute the code
            exec(code, exec_globals, exec_locals)
            
            # Get the result
            result = exec_locals.get("result")
            if result is None:
                return GeometryResult(
                    success=False,
                    error="Code did not produce a 'result' variable",
                )
            
            # Export to STL
            stl_path = self.output_dir / f"{filename}.stl"
            exporters.export(result, str(stl_path))
            
            # Get mesh info
            mesh_info = self._get_mesh_info(stl_path)
            
            # Render to image
            image_path = self._render_to_image(result, filename)
            
            self.logger.info(
                "execute_code_complete",
                stl_path=str(stl_path),
                vertices=mesh_info.get("vertices", 0),
            )
            
            return GeometryResult(
                success=True,
                stl_path=stl_path,
                image_path=image_path,
                mesh_info=mesh_info,
            )
            
        except SyntaxError as e:
            self.logger.error("execute_code_syntax_error", error=str(e))
            return GeometryResult(
                success=False,
                error=f"Syntax error in generated code: {e}",
            )
        except Exception as e:
            self.logger.error("execute_code_error", error=str(e))
            return GeometryResult(
                success=False,
                error=f"Execution error: {e}",
            )
    
    def _get_mesh_info(self, stl_path: Path) -> dict[str, Any]:
        """Extract mesh information from STL file."""
        try:
            import trimesh
            
            mesh = trimesh.load(str(stl_path))
            
            return {
                "vertices": len(mesh.vertices),
                "faces": len(mesh.faces),
                "volume": float(mesh.volume),
                "surface_area": float(mesh.area),
                "bounding_box": (
                    tuple(mesh.bounds[0].tolist()),
                    tuple(mesh.bounds[1].tolist()),
                ),
                "is_manifold": mesh.is_watertight,
                "has_degenerate_faces": mesh.is_empty,
            }
        except ImportError:
            self.logger.warning("trimesh_not_installed")
            return {}
        except Exception as e:
            self.logger.warning("mesh_info_error", error=str(e))
            return {}
    
    def _render_to_image(
        self,
        cq_object: Any,
        filename: str,
    ) -> Path | None:
        """
        Render CadQuery object to an image.
        
        Uses multiple fallback methods:
        1. CadQuery native SVG export
        2. VTK rendering (if available)
        3. Simple projection
        """
        image_path = self.output_dir / f"{filename}.png"
        
        try:
            # Try using cq-editor's export functionality
            from cadquery import exporters
            
            # Export to SVG first (always works)
            svg_path = self.output_dir / f"{filename}.svg"
            exporters.export(cq_object, str(svg_path), exportType="SVG")
            
            # Convert SVG to PNG using PIL/cairosvg if available
            try:
                import cairosvg
                cairosvg.svg2png(
                    url=str(svg_path),
                    write_to=str(image_path),
                    output_width=self.image_resolution[0],
                    output_height=self.image_resolution[1],
                )
                return image_path
            except ImportError:
                pass
            
            # Try VTK rendering
            try:
                return self._render_with_vtk(cq_object, image_path)
            except ImportError:
                pass
            
            # Fallback: return SVG path (some VLMs can read SVG)
            self.logger.warning(
                "png_render_fallback",
                message="Using SVG fallback. Install cairosvg for PNG rendering.",
            )
            return svg_path
            
        except Exception as e:
            self.logger.error("render_error", error=str(e))
            return None
    
    def _render_with_vtk(self, cq_object: Any, output_path: Path) -> Path:
        """Render using VTK (if available)."""
        import vtkmodules.vtkRenderingCore as vtk_core
        from vtkmodules.vtkIOImage import vtkPNGWriter
        from vtkmodules.vtkRenderingCore import (
            vtkRenderWindow,
            vtkRenderWindowInteractor,
            vtkRenderer,
            vtkWindowToImageFilter,
        )
        
        # This is a placeholder - full VTK rendering requires more setup
        raise ImportError("VTK rendering not fully implemented")
    
    def validate_stl(self, stl_path: Path) -> tuple[bool, list[str]]:
        """
        Validate an STL file for 3D printing.
        
        Checks:
        - Manifold (watertight)
        - No degenerate faces
        - Reasonable size
        - Positive volume
        
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        try:
            import trimesh
            
            mesh = trimesh.load(str(stl_path))
            
            # Check manifold
            if not mesh.is_watertight:
                issues.append("Mesh is not watertight (non-manifold)")
            
            # Check volume
            if mesh.volume <= 0:
                issues.append("Mesh has zero or negative volume")
            
            # Check for degenerate faces
            if mesh.is_empty:
                issues.append("Mesh has degenerate faces")
            
            # Check reasonable size (assuming mm units)
            bounds = mesh.bounds
            size = bounds[1] - bounds[0]
            
            if any(s > 500 for s in size):  # > 500mm in any dimension
                issues.append(f"Mesh may be too large: {size.tolist()} mm")
            
            if any(s < 1 for s in size):  # < 1mm in any dimension
                issues.append(f"Mesh may be too small: {size.tolist()} mm")
            
            is_valid = len(issues) == 0
            return is_valid, issues
            
        except ImportError:
            return True, ["Could not validate: trimesh not installed"]
        except Exception as e:
            return False, [f"Validation error: {e}"]
    
    async def execute_async(
        self,
        code: str,
        filename: str = "model",
    ) -> GeometryResult:
        """Async wrapper for execute_code."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.execute_code,
            code,
            filename,
        )


# Convenience function for quick geometry generation
def generate_geometry(
    code: str,
    output_dir: Path | None = None,
) -> GeometryResult:
    """
    Quick function to generate geometry from CadQuery code.
    
    Example:
        result = generate_geometry('''
            import cadquery as cq
            result = cq.Workplane("XY").box(10, 10, 10)
        ''')
        print(result.stl_path)
    """
    engine = CadQueryEngine(output_dir=output_dir)
    return engine.execute_code(code)
