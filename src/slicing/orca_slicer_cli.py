"""
OrcaSlicer CLI Integration
==========================

Implements logic from Source Document, Section 3 - Slicer Integration

OrcaSlicer is a fork of PrusaSlicer with advanced features:
- CLI interface for automation
- Profile management
- Multi-material support
- Tree supports

This module provides:
- CLI wrapper for OrcaSlicer
- Semantic slicing profiles (quality → parameters)
- G-code post-processing
- Estimated print time/material calculation
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import structlog

from src.config import PrinterType, get_settings

logger = structlog.get_logger(__name__)


class SlicingError(Exception):
    """Exception raised for slicing errors."""
    pass


class PrintQuality(str, Enum):
    """Print quality presets."""
    DRAFT = "draft"           # 0.28mm layer, fast
    STANDARD = "standard"     # 0.20mm layer, balanced
    QUALITY = "quality"       # 0.12mm layer, detailed
    ULTRA = "ultra"           # 0.08mm layer, maximum detail


class InfillPattern(str, Enum):
    """Infill pattern types."""
    GRID = "grid"
    HONEYCOMB = "honeycomb"
    GYROID = "gyroid"         # Best strength/weight ratio
    CUBIC = "cubic"
    LIGHTNING = "lightning"   # Minimal infill for supports
    RECTILINEAR = "rectilinear"


class SupportType(str, Enum):
    """Support generation types."""
    NONE = "none"
    NORMAL = "normal"
    TREE = "tree"             # OrcaSlicer tree supports
    ORGANIC = "organic"       # Organic tree supports


@dataclass
class SlicingProfile:
    """
    Semantic slicing profile that maps requirements to parameters.

    This implements the "Semantic → Concrete" translation from Section 3:
    "high_strength" → infill=60%, walls=4, pattern=gyroid
    """
    name: str
    description: str = ""

    # Layer settings
    layer_height: float = 0.2           # mm
    first_layer_height: float = 0.25    # mm

    # Shell settings
    wall_count: int = 3
    top_layers: int = 4
    bottom_layers: int = 4

    # Infill settings
    infill_density: float = 20.0        # percent
    infill_pattern: InfillPattern = InfillPattern.GYROID

    # Speed settings (mm/s)
    print_speed: float = 60.0
    first_layer_speed: float = 20.0
    travel_speed: float = 150.0

    # Temperature (°C)
    hotend_temp: int = 210
    bed_temp: int = 60

    # Support settings
    support_type: SupportType = SupportType.NONE
    support_density: float = 15.0

    # Retraction
    retraction_distance: float = 0.8     # mm
    retraction_speed: float = 30.0       # mm/s

    # Cooling
    fan_speed_min: int = 50              # percent
    fan_speed_max: int = 100

    def to_cli_args(self) -> list[str]:
        """Convert profile to OrcaSlicer CLI arguments."""
        args = [
            f"--layer-height={self.layer_height}",
            f"--first-layer-height={self.first_layer_height}",
            f"--perimeters={self.wall_count}",
            f"--top-solid-layers={self.top_layers}",
            f"--bottom-solid-layers={self.bottom_layers}",
            f"--fill-density={self.infill_density}%",
            f"--fill-pattern={self.infill_pattern.value}",
            f"--perimeter-speed={self.print_speed}",
            f"--first-layer-speed={self.first_layer_speed}",
            f"--travel-speed={self.travel_speed}",
            f"--temperature={self.hotend_temp}",
            f"--bed-temperature={self.bed_temp}",
            f"--retract-length={self.retraction_distance}",
            f"--retract-speed={self.retraction_speed}",
            f"--min-fan-speed={self.fan_speed_min}",
            f"--max-fan-speed={self.fan_speed_max}",
        ]

        if self.support_type != SupportType.NONE:
            args.append("--support-material")
            if self.support_type == SupportType.TREE:
                args.append("--support-material-style=tree")

        return args

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "name": self.name,
            "layer_height": self.layer_height,
            "wall_count": self.wall_count,
            "infill_density": self.infill_density,
            "infill_pattern": self.infill_pattern.value,
            "support_type": self.support_type.value,
            "hotend_temp": self.hotend_temp,
            "bed_temp": self.bed_temp,
        }


# Predefined semantic profiles
SEMANTIC_PROFILES: dict[str, SlicingProfile] = {
    "draft": SlicingProfile(
        name="Draft",
        description="Fast prints for prototyping",
        layer_height=0.28,
        wall_count=2,
        infill_density=10.0,
        print_speed=80.0,
    ),

    "standard": SlicingProfile(
        name="Standard",
        description="Balanced quality and speed",
        layer_height=0.20,
        wall_count=3,
        infill_density=20.0,
        print_speed=60.0,
    ),

    "quality": SlicingProfile(
        name="Quality",
        description="High detail prints",
        layer_height=0.12,
        wall_count=4,
        infill_density=25.0,
        print_speed=40.0,
    ),

    "high_strength": SlicingProfile(
        name="High Strength",
        description="Maximum mechanical strength",
        layer_height=0.16,
        wall_count=5,
        top_layers=6,
        bottom_layers=6,
        infill_density=60.0,
        infill_pattern=InfillPattern.GYROID,
        print_speed=45.0,
    ),

    "flexible": SlicingProfile(
        name="Flexible (TPU)",
        description="Settings for flexible filaments",
        layer_height=0.20,
        wall_count=3,
        infill_density=15.0,
        print_speed=25.0,
        retraction_distance=0.5,
        retraction_speed=20.0,
        hotend_temp=230,
        fan_speed_max=50,
    ),

    "aesthetic": SlicingProfile(
        name="Aesthetic",
        description="Best surface finish",
        layer_height=0.10,
        wall_count=4,
        infill_density=20.0,
        print_speed=35.0,
        first_layer_speed=15.0,
    ),
}


@dataclass
class SlicingResult:
    """Result of the slicing operation."""
    success: bool
    gcode_path: Path | None = None

    # Statistics
    estimated_time_seconds: float = 0.0
    estimated_filament_meters: float = 0.0
    estimated_filament_grams: float = 0.0
    layer_count: int = 0

    # Metadata
    profile_used: str = ""
    slicer_version: str = ""
    warnings: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def estimated_time_formatted(self) -> str:
        """Get formatted print time."""
        hours = int(self.estimated_time_seconds // 3600)
        minutes = int((self.estimated_time_seconds % 3600) // 60)
        return f"{hours}h {minutes}m"

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "success": self.success,
            "gcode_path": str(self.gcode_path) if self.gcode_path else None,
            "estimated_time": self.estimated_time_formatted,
            "estimated_filament_m": self.estimated_filament_meters,
            "estimated_filament_g": self.estimated_filament_grams,
            "layer_count": self.layer_count,
            "profile": self.profile_used,
            "error": self.error,
        }


class OrcaSlicerCLI:
    """
    OrcaSlicer command-line interface wrapper.

    Implements logic from Source Document, Section 3:
    "The Slicer Agent is deterministic (calling OrcaSlicer's CLI)"

    Supports:
    - Profile-based slicing
    - Semantic profile translation
    - Print time/material estimation
    - G-code post-processing
    """

    def __init__(
        self,
        executable_path: Path | str | None = None,
        output_dir: Path | None = None,
    ):
        """
        Initialize the OrcaSlicer CLI wrapper.

        Args:
            executable_path: Path to orca-slicer-console.exe
            output_dir: Directory for output G-code files
        """
        settings = get_settings()

        self.executable_path = Path(executable_path or settings.slicer.executable_path)
        self.output_dir = output_dir or settings.slicer.gcode_output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._printer_profile = self._get_printer_profile(settings.hardware.printer_type)

        self.logger = structlog.get_logger(self.__class__.__name__)

        # Verify installation
        self._verify_installation()

    def _verify_installation(self) -> None:
        """Verify OrcaSlicer is installed and accessible."""
        if not self.executable_path.exists():
            self.logger.warning(
                "orcaslicer_not_found",
                path=str(self.executable_path),
                message="OrcaSlicer not found. Slicing will use simulation mode.",
            )
            self._simulation_mode = True
        else:
            self._simulation_mode = False
            self.logger.info(
                "orcaslicer_found",
                path=str(self.executable_path),
            )

    def _get_printer_profile(self, printer_type: PrinterType) -> str:
        """Get the OrcaSlicer printer profile name."""
        profile_map = {
            PrinterType.BAMBU_P2S: "Bambu Lab P1S 0.4 nozzle",
            PrinterType.CREALITY_K2_PLUS: "Creality K1 0.4 nozzle",
            PrinterType.SIMULATOR: "Generic FFF Printer",
        }
        return profile_map.get(printer_type, "Generic FFF Printer")

    def get_profile(self, profile_name: str) -> SlicingProfile:
        """
        Get a slicing profile by name.

        Supports semantic names like "high_strength" and quality presets.

        Args:
            profile_name: Name of the profile or semantic descriptor

        Returns:
            SlicingProfile with appropriate settings
        """
        # Check predefined profiles
        if profile_name.lower() in SEMANTIC_PROFILES:
            return SEMANTIC_PROFILES[profile_name.lower()]

        # Check quality presets
        try:
            quality = PrintQuality(profile_name.lower())
            return SEMANTIC_PROFILES.get(quality.value, SEMANTIC_PROFILES["standard"])
        except ValueError:
            pass

        # Default to standard
        self.logger.warning("unknown_profile", profile=profile_name)
        return SEMANTIC_PROFILES["standard"]

    async def slice(
        self,
        stl_path: Path | str,
        profile: SlicingProfile | str = "standard",
        output_filename: str | None = None,
    ) -> SlicingResult:
        """
        Slice an STL file to G-code.

        Args:
            stl_path: Path to the STL file
            profile: Slicing profile or profile name
            output_filename: Optional output filename (without extension)

        Returns:
            SlicingResult with G-code path and statistics
        """
        stl_path = Path(stl_path)

        if not stl_path.exists():
            return SlicingResult(
                success=False,
                error=f"STL file not found: {stl_path}",
            )

        # Get profile
        if isinstance(profile, str):
            profile = self.get_profile(profile)

        # Determine output path
        if output_filename:
            gcode_path = self.output_dir / f"{output_filename}.gcode"
        else:
            gcode_path = self.output_dir / f"{stl_path.stem}.gcode"

        self.logger.info(
            "slicing_start",
            stl=str(stl_path),
            profile=profile.name,
            output=str(gcode_path),
        )

        if self._simulation_mode:
            return await self._simulate_slicing(stl_path, profile, gcode_path)

        return await self._run_slicer(stl_path, profile, gcode_path)

    async def _run_slicer(
        self,
        stl_path: Path,
        profile: SlicingProfile,
        gcode_path: Path,
    ) -> SlicingResult:
        """Run the actual slicer."""
        try:
            # Build command
            cmd = [
                str(self.executable_path),
                "--export-gcode",
                f"--output={gcode_path}",
                f"--load={self._printer_profile}",  # Printer profile
            ]

            # Add profile arguments
            cmd.extend(profile.to_cli_args())

            # Add input file
            cmd.append(str(stl_path))

            self.logger.debug("slicer_command", cmd=" ".join(cmd))

            # Run slicer
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            stdout, stderr = await process.communicate()

            if process.returncode != 0:
                error_msg = stderr.decode() if stderr else "Unknown error"
                self.logger.error("slicing_failed", error=error_msg)
                return SlicingResult(
                    success=False,
                    error=error_msg,
                    profile_used=profile.name,
                )

            # Parse output for statistics
            stats = self._parse_slicer_output(stdout.decode())

            # Parse G-code for additional info
            if gcode_path.exists():
                gcode_stats = self._parse_gcode_stats(gcode_path)
                stats.update(gcode_stats)

            self.logger.info(
                "slicing_complete",
                gcode=str(gcode_path),
                time=stats.get("time_seconds", 0),
            )

            return SlicingResult(
                success=True,
                gcode_path=gcode_path,
                estimated_time_seconds=stats.get("time_seconds", 0),
                estimated_filament_meters=stats.get("filament_m", 0),
                estimated_filament_grams=stats.get("filament_g", 0),
                layer_count=stats.get("layers", 0),
                profile_used=profile.name,
                slicer_version=stats.get("version", ""),
            )

        except FileNotFoundError:
            return SlicingResult(
                success=False,
                error="OrcaSlicer executable not found",
            )
        except Exception as e:
            self.logger.error("slicing_error", error=str(e))
            return SlicingResult(
                success=False,
                error=str(e),
            )

    async def _simulate_slicing(
        self,
        stl_path: Path,
        profile: SlicingProfile,
        gcode_path: Path,
    ) -> SlicingResult:
        """Simulate slicing when OrcaSlicer is not available."""
        self.logger.info("slicing_simulation", stl=str(stl_path))

        # Estimate based on file size and profile
        stl_size = stl_path.stat().st_size

        # Rough estimates
        base_time = stl_size / 1000 * 10  # 10 seconds per KB
        time_factor = profile.layer_height / 0.2  # Thinner layers = more time
        estimated_time = base_time / time_factor

        estimated_filament = stl_size / 10000  # Very rough estimate in meters

        # Generate placeholder G-code
        gcode_content = self._generate_placeholder_gcode(stl_path, profile)
        gcode_path.write_text(gcode_content)

        return SlicingResult(
            success=True,
            gcode_path=gcode_path,
            estimated_time_seconds=estimated_time,
            estimated_filament_meters=estimated_filament,
            estimated_filament_grams=estimated_filament * 3,  # ~3g/m for PLA
            layer_count=int(50 / profile.layer_height),  # Assume 50mm height
            profile_used=profile.name,
            slicer_version="simulation",
            warnings=["Generated in simulation mode - not actual G-code"],
        )

    def _generate_placeholder_gcode(
        self,
        stl_path: Path,
        profile: SlicingProfile,
    ) -> str:
        """Generate placeholder G-code for simulation."""
        return f"""; Generated by Autonomous Fabrication System (Simulation Mode)
; Model: {stl_path.name}
; Profile: {profile.name}
; Layer Height: {profile.layer_height}mm
; Infill: {profile.infill_density}%

; START GCODE
G28 ; Home all axes
M104 S{profile.hotend_temp} ; Set hotend temp
M140 S{profile.bed_temp} ; Set bed temp
M109 S{profile.hotend_temp} ; Wait for hotend
M190 S{profile.bed_temp} ; Wait for bed
G92 E0 ; Reset extruder

; LAYER 0 - First layer
G1 Z{profile.first_layer_height} F3000
; ... simulated print moves ...

; LAYER 1
G1 Z{profile.first_layer_height + profile.layer_height} F3000
; ... simulated print moves ...

; END GCODE
M104 S0 ; Turn off hotend
M140 S0 ; Turn off bed
G28 X Y ; Home X/Y
M84 ; Disable steppers

; END OF GCODE
"""

    def _parse_slicer_output(self, output: str) -> dict[str, Any]:
        """Parse OrcaSlicer stdout for statistics."""
        stats: dict[str, Any] = {}

        # Parse time estimate
        time_match = re.search(r"estimated printing time[:\s]+(\d+h\s*)?(\d+m\s*)?(\d+s)?", output, re.IGNORECASE)
        if time_match:
            hours = int(time_match.group(1).replace("h", "").strip()) if time_match.group(1) else 0
            mins = int(time_match.group(2).replace("m", "").strip()) if time_match.group(2) else 0
            secs = int(time_match.group(3).replace("s", "").strip()) if time_match.group(3) else 0
            stats["time_seconds"] = hours * 3600 + mins * 60 + secs

        # Parse filament usage
        filament_match = re.search(r"filament used[:\s]+(\d+\.?\d*)mm", output, re.IGNORECASE)
        if filament_match:
            stats["filament_m"] = float(filament_match.group(1)) / 1000

        return stats

    def _parse_gcode_stats(self, gcode_path: Path) -> dict[str, Any]:
        """Parse G-code file for statistics."""
        stats: dict[str, Any] = {}

        try:
            with open(gcode_path, "r") as f:
                content = f.read()

            # Count layers
            layer_count = content.count(";LAYER:") + content.count(";LAYER_CHANGE")
            stats["layers"] = layer_count

            # Find time estimate in comments
            time_match = re.search(r"; estimated printing time.*?(\d+)h\s*(\d+)m", content)
            if time_match:
                stats["time_seconds"] = int(time_match.group(1)) * 3600 + int(time_match.group(2)) * 60

            # Find filament usage
            filament_match = re.search(r"; filament used \[mm\] = (\d+\.?\d*)", content)
            if filament_match:
                stats["filament_m"] = float(filament_match.group(1)) / 1000

            # Find version
            version_match = re.search(r"; generated by (OrcaSlicer[^\n]+)", content)
            if version_match:
                stats["version"] = version_match.group(1)

        except Exception as e:
            self.logger.warning("gcode_parse_error", error=str(e))

        return stats

    def estimate_print_requirements(
        self,
        stl_path: Path,
        profile: SlicingProfile,
    ) -> dict[str, Any]:
        """
        Estimate print requirements without full slicing.

        Useful for quick feasibility checks.

        Args:
            stl_path: Path to STL file
            profile: Slicing profile

        Returns:
            Dictionary with estimates
        """
        try:
            import trimesh

            mesh = trimesh.load(str(stl_path))

            # Get bounding box
            bounds = mesh.bounds
            size = bounds[1] - bounds[0]

            # Estimate layers
            layers = int(size[2] / profile.layer_height)

            # Estimate time (very rough)
            volume = mesh.volume
            time_per_mm3 = 0.1 / profile.print_speed  # Rough estimate
            base_time = volume * time_per_mm3

            # Adjust for quality
            quality_factor = 0.2 / profile.layer_height
            estimated_time = base_time * quality_factor

            # Estimate filament (from volume + walls)
            shell_volume = mesh.area * profile.layer_height * profile.wall_count
            infill_volume = volume * (profile.infill_density / 100)
            total_volume = shell_volume + infill_volume

            # Convert to length (1.75mm filament = ~2.4 mm³ per mm length)
            filament_mm = total_volume / 2.4

            return {
                "size_mm": tuple(size.tolist()),
                "volume_mm3": float(volume),
                "estimated_layers": layers,
                "estimated_time_hours": estimated_time / 3600,
                "estimated_filament_m": filament_mm / 1000,
                "estimated_filament_g": (filament_mm / 1000) * 3,  # ~3g/m PLA
                "fits_build_volume": all(s <= 256 for s in size),  # Assume 256mm³
            }

        except ImportError:
            return {"error": "trimesh not installed"}
        except Exception as e:
            return {"error": str(e)}
