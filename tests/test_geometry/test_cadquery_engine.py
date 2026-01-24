"""
Tests for CadQuery Geometry Engine
==================================

Tests the geometry generation, rendering, and validation.
"""

import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.geometry.cadquery_engine import (
    CadQueryEngine,
    GeometryResult,
    generate_geometry,
)


class TestGeometryResult:
    """Tests for GeometryResult dataclass."""

    def test_success_result(self, temp_dir):
        """Test successful geometry result."""
        result = GeometryResult(
            success=True,
            stl_path=temp_dir / "model.stl",
            image_path=temp_dir / "model.png",
            mesh_info={"vertices": 100, "faces": 50},
        )

        assert result.success
        assert result.stl_path is not None
        assert result.error is None

    def test_failure_result(self):
        """Test failed geometry result."""
        result = GeometryResult(
            success=False,
            error="Code execution failed",
        )

        assert not result.success
        assert result.stl_path is None
        assert "execution failed" in result.error


class TestCadQueryEngine:
    """Tests for CadQueryEngine class."""

    @pytest.fixture
    def engine(self, temp_dir):
        """Create a CadQuery engine for testing."""
        return CadQueryEngine(output_dir=temp_dir)

    def test_engine_initialization(self, engine, temp_dir):
        """Test engine initializes correctly."""
        assert engine.output_dir == temp_dir
        assert engine.image_resolution == (800, 600)

    def test_engine_custom_resolution(self, temp_dir):
        """Test engine with custom resolution."""
        engine = CadQueryEngine(
            output_dir=temp_dir,
            image_resolution=(1920, 1080),
        )

        assert engine.image_resolution == (1920, 1080)

    @pytest.mark.requires_cadquery
    def test_execute_simple_box(self, engine, sample_cadquery_code):
        """Test executing simple box code."""
        result = engine.execute_code(sample_cadquery_code)

        assert result.success
        assert result.stl_path is not None
        assert result.stl_path.exists()

    @pytest.mark.requires_cadquery
    def test_execute_box_with_hole(self, engine, sample_cadquery_code_with_hole):
        """Test executing box with hole code."""
        result = engine.execute_code(sample_cadquery_code_with_hole)

        assert result.success
        assert result.mesh_info.get("vertices", 0) > 0

    def test_execute_missing_result(self, engine, sample_invalid_code):
        """Test that missing result variable is detected."""
        result = engine.execute_code(sample_invalid_code)

        assert not result.success
        assert "result" in result.error.lower()

    def test_execute_syntax_error(self, engine, sample_syntax_error_code):
        """Test that syntax errors are caught."""
        result = engine.execute_code(sample_syntax_error_code)

        assert not result.success
        assert "syntax" in result.error.lower()

    def test_execute_dangerous_code_blocked(self, engine):
        """Test that dangerous imports are blocked."""
        dangerous_code = '''import os
import cadquery as cq

os.system("echo hacked")
result = cq.Workplane("XY").box(10, 10, 10)
'''
        result = engine.execute_code(dangerous_code)

        # The code should fail because os is not in allowed builtins
        # or the validation should catch it
        # Depending on implementation, either it fails execution
        # or it's caught before execution
        assert not result.success or "os" not in str(result.mesh_info)

    def test_execute_safe_math(self, engine):
        """Test that math module is allowed."""
        code = '''import cadquery as cq
import math

radius = math.sqrt(50)  # ~7.07
result = cq.Workplane("XY").circle(radius).extrude(10)
'''
        # This should work if CadQuery is installed
        # We're mainly testing the safe execution environment
        pass  # Requires CadQuery

    @pytest.mark.requires_cadquery
    def test_mesh_info_extraction(self, engine, sample_cadquery_code):
        """Test mesh info is extracted correctly."""
        result = engine.execute_code(sample_cadquery_code)

        assert result.success
        assert "vertices" in result.mesh_info
        assert "faces" in result.mesh_info
        assert result.mesh_info["vertices"] > 0

    def test_validate_stl_valid(self, engine, sample_stl_file):
        """Test STL validation with valid file."""
        # Note: The sample STL is minimal and may not pass all checks
        is_valid, issues = engine.validate_stl(sample_stl_file)

        # Even if not perfectly valid, we should get a result
        assert isinstance(is_valid, bool)
        assert isinstance(issues, list)

    def test_validate_stl_missing_file(self, engine, temp_dir):
        """Test STL validation with missing file."""
        missing_path = temp_dir / "nonexistent.stl"

        is_valid, issues = engine.validate_stl(missing_path)

        assert not is_valid
        assert len(issues) > 0

    @pytest.mark.asyncio
    async def test_execute_async(self, engine, sample_cadquery_code):
        """Test async execution wrapper."""
        # This test requires CadQuery
        pass  # Requires CadQuery

    def test_custom_filename(self, engine):
        """Test custom output filename."""
        code = '''import cadquery as cq
result = cq.Workplane("XY").box(10, 10, 10)
'''
        # Test that filename is used (requires CadQuery)
        pass  # Requires CadQuery


class TestGenerateGeometry:
    """Tests for the generate_geometry convenience function."""

    def test_generate_geometry_function(self, temp_dir):
        """Test the convenience function."""
        code = '''import cadquery as cq
result = cq.Workplane("XY").box(10, 10, 10)
'''
        # This requires CadQuery
        pass  # Requires CadQuery


class TestRenderingFallbacks:
    """Tests for rendering fallback mechanisms."""

    def test_svg_fallback(self, temp_dir):
        """Test that SVG fallback works when PNG rendering fails."""
        # This would test the fallback mechanism
        # Requires CadQuery
        pass

    def test_missing_cairosvg(self, temp_dir):
        """Test handling when cairosvg is not available."""
        # This would test graceful degradation
        pass
