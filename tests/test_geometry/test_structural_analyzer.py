"""
Tests for Structural Analyzer
=============================

Tests the lightweight FEA-inspired structural analysis.
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.geometry.structural_analyzer import (
    StructuralAnalyzer,
    StructuralAnalysisResult,
    StructuralRisk,
    StressRegion,
    analyze_structural_integrity,
)


class TestStructuralRisk:
    """Tests for StructuralRisk enum."""

    def test_risk_levels(self):
        """Test all risk levels are defined."""
        assert StructuralRisk.LOW.value == "low"
        assert StructuralRisk.MEDIUM.value == "medium"
        assert StructuralRisk.HIGH.value == "high"
        assert StructuralRisk.CRITICAL.value == "critical"


class TestStressRegion:
    """Tests for StressRegion dataclass."""

    def test_stress_region_creation(self):
        """Test creating a stress region."""
        region = StressRegion(
            location=(10.0, 20.0, 5.0),
            risk_level=StructuralRisk.MEDIUM,
            issue_type="thin_section",
            min_thickness=0.8,
            affected_volume_percent=5.0,
            recommendation="Increase wall thickness",
        )

        assert region.location == (10.0, 20.0, 5.0)
        assert region.risk_level == StructuralRisk.MEDIUM
        assert region.issue_type == "thin_section"


class TestStructuralAnalysisResult:
    """Tests for StructuralAnalysisResult dataclass."""

    def test_result_creation(self):
        """Test creating an analysis result."""
        result = StructuralAnalysisResult(
            overall_risk=StructuralRisk.LOW,
            min_wall_thickness=2.5,
            avg_wall_thickness=3.0,
            center_of_mass=(0.0, 0.0, 5.0),
            is_stable_on_bed=True,
        )

        assert result.overall_risk == StructuralRisk.LOW
        assert result.is_stable_on_bed

    def test_to_critic_feedback_pass(self):
        """Test feedback generation for passing result."""
        result = StructuralAnalysisResult(
            overall_risk=StructuralRisk.LOW,
        )

        feedback = result.to_critic_feedback()

        assert "PASS" in feedback

    def test_to_critic_feedback_fail(self):
        """Test feedback generation for failing result."""
        region = StressRegion(
            location=(10.0, 0.0, 5.0),
            risk_level=StructuralRisk.HIGH,
            issue_type="thin_section",
            recommendation="Increase wall thickness",
        )
        result = StructuralAnalysisResult(
            overall_risk=StructuralRisk.HIGH,
            min_wall_thickness=0.5,
            is_stable_on_bed=False,
            stress_regions=[region],
            recommendations=["Add wider base"],
        )

        feedback = result.to_critic_feedback()

        assert "HIGH RISK" in feedback
        assert "wall thickness" in feedback.lower()
        assert "tip over" in feedback.lower()

    def test_to_dict(self):
        """Test serialization to dictionary."""
        result = StructuralAnalysisResult(
            overall_risk=StructuralRisk.MEDIUM,
            min_wall_thickness=1.2,
            avg_wall_thickness=2.0,
            is_stable_on_bed=True,
            recommendations=["Add fillets"],
        )

        data = result.to_dict()

        assert data["overall_risk"] == "medium"
        assert data["min_wall_thickness"] == 1.2
        assert data["is_stable_on_bed"]
        assert "Add fillets" in data["recommendations"]


class TestStructuralAnalyzer:
    """Tests for StructuralAnalyzer class."""

    @pytest.fixture
    def analyzer(self):
        """Create a structural analyzer for testing."""
        return StructuralAnalyzer(material="PLA")

    def test_analyzer_initialization(self, analyzer):
        """Test analyzer initializes correctly."""
        assert analyzer.material == "PLA"
        assert analyzer.min_wall_thickness == 1.2  # PLA default
        assert analyzer.voxel_resolution == 0.5

    def test_analyzer_custom_settings(self):
        """Test analyzer with custom settings."""
        analyzer = StructuralAnalyzer(
            min_wall_thickness=2.0,
            voxel_resolution=0.25,
            material="TPU",
        )

        assert analyzer.min_wall_thickness == 2.0
        assert analyzer.voxel_resolution == 0.25
        assert analyzer.material == "TPU"

    def test_material_defaults(self):
        """Test material-specific defaults."""
        pla_analyzer = StructuralAnalyzer(material="PLA")
        tpu_analyzer = StructuralAnalyzer(material="TPU")
        abs_analyzer = StructuralAnalyzer(material="ABS")

        assert pla_analyzer.min_wall_thickness == 1.2
        assert tpu_analyzer.min_wall_thickness == 2.0
        assert abs_analyzer.min_wall_thickness == 1.5

    def test_unknown_material_uses_default(self):
        """Test unknown material falls back to default."""
        analyzer = StructuralAnalyzer(material="UNKNOWN_MATERIAL")

        assert analyzer.min_wall_thickness == 1.2  # DEFAULT

    @pytest.mark.requires_cadquery
    def test_analyze_simple_box(self, analyzer, temp_dir):
        """Test analyzing a simple box mesh."""
        # Create a simple box STL for testing
        # This requires trimesh to be installed
        try:
            import trimesh

            # Create a box mesh
            mesh = trimesh.creation.box(extents=[30, 20, 10])
            stl_path = temp_dir / "box.stl"
            mesh.export(str(stl_path))

            result = analyzer.analyze(stl_path)

            assert result.overall_risk in [StructuralRisk.LOW, StructuralRisk.MEDIUM]
            assert result.is_stable_on_bed
            assert result.center_of_mass is not None
        except ImportError:
            pytest.skip("trimesh not installed")

    def test_analyze_missing_file(self, analyzer, temp_dir):
        """Test analyzing non-existent file."""
        missing_path = temp_dir / "nonexistent.stl"

        result = analyzer.analyze(missing_path)

        assert result.overall_risk == StructuralRisk.HIGH
        assert len(result.recommendations) > 0

    def test_analyze_invalid_mesh(self, analyzer, temp_dir):
        """Test analyzing invalid mesh data."""
        # Create an invalid STL file
        invalid_stl = temp_dir / "invalid.stl"
        invalid_stl.write_text("not a valid stl file")

        result = analyzer.analyze(invalid_stl)

        assert result.overall_risk == StructuralRisk.HIGH

    def test_should_reanalyze_no_previous(self, analyzer):
        """Test should_reanalyze with no previous result."""
        should_analyze = analyzer.should_reanalyze(None)

        assert should_analyze

    def test_should_reanalyze_low_risk(self, analyzer):
        """Test should_reanalyze skips for low risk parts."""
        previous = StructuralAnalysisResult(
            overall_risk=StructuralRisk.LOW,
        )

        should_analyze = analyzer.should_reanalyze(
            previous,
            change_regions=[(5.0, 5.0, 5.0)],
        )

        assert not should_analyze

    def test_should_reanalyze_near_stress_region(self, analyzer):
        """Test should_reanalyze triggers near stress regions."""
        region = StressRegion(
            location=(10.0, 10.0, 5.0),
            risk_level=StructuralRisk.HIGH,
            issue_type="thin_section",
        )
        previous = StructuralAnalysisResult(
            overall_risk=StructuralRisk.HIGH,
            stress_regions=[region],
        )

        # Change near the stress region
        should_analyze = analyzer.should_reanalyze(
            previous,
            change_regions=[(11.0, 10.0, 5.0)],  # Within 5mm
        )

        assert should_analyze

    def test_should_reanalyze_far_from_stress(self, analyzer):
        """Test should_reanalyze skips when changes far from stress."""
        region = StressRegion(
            location=(10.0, 10.0, 5.0),
            risk_level=StructuralRisk.HIGH,
            issue_type="thin_section",
        )
        previous = StructuralAnalysisResult(
            overall_risk=StructuralRisk.HIGH,
            stress_regions=[region],
        )

        # Change far from the stress region
        should_analyze = analyzer.should_reanalyze(
            previous,
            change_regions=[(100.0, 100.0, 50.0)],  # Far away
        )

        assert not should_analyze

    def test_calculate_overall_risk_critical(self, analyzer):
        """Test overall risk calculation with critical regions."""
        critical_region = StressRegion(
            location=(0, 0, 0),
            risk_level=StructuralRisk.CRITICAL,
            issue_type="structural_failure",
        )

        risk = analyzer._calculate_overall_risk(
            stress_regions=[critical_region],
            min_thickness=1.0,
            is_stable=True,
            cantilever_ratio=0.1,
        )

        assert risk == StructuralRisk.CRITICAL

    def test_calculate_overall_risk_unstable(self, analyzer):
        """Test overall risk calculation with unstable part."""
        risk = analyzer._calculate_overall_risk(
            stress_regions=[],
            min_thickness=2.0,
            is_stable=False,
            cantilever_ratio=0.1,
        )

        assert risk == StructuralRisk.HIGH

    def test_calculate_overall_risk_thin_walls(self, analyzer):
        """Test overall risk calculation with thin walls."""
        analyzer.min_wall_thickness = 1.2

        risk = analyzer._calculate_overall_risk(
            stress_regions=[],
            min_thickness=0.5,  # Less than 50% of min
            is_stable=True,
            cantilever_ratio=0.1,
        )

        assert risk == StructuralRisk.HIGH

    def test_calculate_overall_risk_low(self, analyzer):
        """Test overall risk calculation for good parts."""
        risk = analyzer._calculate_overall_risk(
            stress_regions=[],
            min_thickness=2.0,
            is_stable=True,
            cantilever_ratio=0.1,
        )

        assert risk == StructuralRisk.LOW


class TestConvenienceFunction:
    """Tests for the analyze_structural_integrity convenience function."""

    def test_convenience_function(self, temp_dir):
        """Test the convenience function."""
        try:
            import trimesh

            # Create a test mesh
            mesh = trimesh.creation.box(extents=[30, 20, 10])
            stl_path = temp_dir / "test.stl"
            mesh.export(str(stl_path))

            result = analyze_structural_integrity(stl_path, material="PLA")

            assert isinstance(result, StructuralAnalysisResult)
            assert result.overall_risk is not None
        except ImportError:
            pytest.skip("trimesh not installed")

    def test_convenience_function_custom_material(self, temp_dir):
        """Test convenience function with custom material."""
        try:
            import trimesh

            mesh = trimesh.creation.box(extents=[30, 20, 10])
            stl_path = temp_dir / "test.stl"
            mesh.export(str(stl_path))

            result = analyze_structural_integrity(stl_path, material="ABS")

            assert isinstance(result, StructuralAnalysisResult)
        except ImportError:
            pytest.skip("trimesh not installed")
