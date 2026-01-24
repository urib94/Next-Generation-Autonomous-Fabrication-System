"""
Printer Simulator
=================

Mock printer for testing the fabrication system without hardware.

Provides:
- G-code parsing and "execution"
- Simulated time passing
- Mock camera images (rendered or loaded)
- State tracking
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import structlog

from src.config import PrinterType, get_settings

logger = structlog.get_logger(__name__)


class PrinterState(str, Enum):
    """Simulated printer state."""
    IDLE = "idle"
    HEATING = "heating"
    PRINTING = "printing"
    PAUSED = "paused"
    COOLING = "cooling"
    ERROR = "error"
    COMPLETE = "complete"


@dataclass
class PrintProgress:
    """Progress information for a print job."""
    total_layers: int
    current_layer: int
    total_lines: int
    current_line: int
    elapsed_seconds: float
    estimated_remaining_seconds: float
    percent_complete: float
    
    @property
    def time_remaining_str(self) -> str:
        """Human-readable time remaining."""
        mins = int(self.estimated_remaining_seconds // 60)
        secs = int(self.estimated_remaining_seconds % 60)
        return f"{mins}m {secs}s"


@dataclass
class FilamentSlot:
    """Simulated filament slot."""
    slot_id: int
    material: str | None = None
    color: str | None = None
    remaining_grams: float = 0.0
    is_loaded: bool = False


@dataclass
class PrinterStatus:
    """Complete printer status."""
    state: PrinterState
    hotend_temp: float
    hotend_target: float
    bed_temp: float
    bed_target: float
    chamber_temp: float | None
    fan_speed: int  # 0-100%
    position: tuple[float, float, float]  # X, Y, Z
    progress: PrintProgress | None
    filament_slots: list[FilamentSlot]
    error_message: str | None = None


class PrinterSimulator:
    """
    Simulated 3D printer for testing.
    
    Supports both Bambu P2S and Creality K2 Plus configurations.
    """
    
    def __init__(
        self,
        printer_type: PrinterType = PrinterType.SIMULATOR,
        speed_multiplier: float = 100.0,  # 100x faster than real time
    ):
        self.printer_type = printer_type
        self.speed_multiplier = speed_multiplier
        
        self.state = PrinterState.IDLE
        self.hotend_temp = 25.0
        self.hotend_target = 0.0
        self.bed_temp = 25.0
        self.bed_target = 0.0
        self.chamber_temp = 25.0 if printer_type == PrinterType.CREALITY_K2_PLUS else None
        self.fan_speed = 0
        self.position = (0.0, 0.0, 0.0)
        
        # Print job tracking
        self._gcode_lines: list[str] = []
        self._current_line = 0
        self._total_layers = 0
        self._current_layer = 0
        self._print_start_time: float | None = None
        
        # Filament slots
        self._init_filament_slots()
        
        # Callbacks for state changes
        self._on_state_change: Callable[[PrinterState], None] | None = None
        self._on_layer_change: Callable[[int], None] | None = None
        
        self.logger = structlog.get_logger(self.__class__.__name__)
        self.logger.info(
            "simulator_initialized",
            printer_type=printer_type.value,
        )
    
    def _init_filament_slots(self) -> None:
        """Initialize filament slots based on printer type."""
        if self.printer_type == PrinterType.BAMBU_P2S:
            num_slots = 4  # AMS 2 Pro
        elif self.printer_type == PrinterType.CREALITY_K2_PLUS:
            num_slots = 4  # CFS base
        else:
            num_slots = 1  # Single filament
        
        self._filament_slots = [
            FilamentSlot(
                slot_id=i,
                material="PLA" if i == 0 else None,
                color="white" if i == 0 else None,
                remaining_grams=800.0 if i == 0 else 0.0,
                is_loaded=i == 0,
            )
            for i in range(num_slots)
        ]
    
    @property
    def status(self) -> PrinterStatus:
        """Get current printer status."""
        progress = None
        if self.state == PrinterState.PRINTING and self._gcode_lines:
            elapsed = time.time() - (self._print_start_time or time.time())
            total_lines = len(self._gcode_lines)
            percent = (self._current_line / total_lines * 100) if total_lines > 0 else 0
            
            # Estimate remaining time
            if self._current_line > 0:
                time_per_line = elapsed / self._current_line
                remaining_lines = total_lines - self._current_line
                estimated_remaining = remaining_lines * time_per_line
            else:
                estimated_remaining = 0
            
            progress = PrintProgress(
                total_layers=self._total_layers,
                current_layer=self._current_layer,
                total_lines=total_lines,
                current_line=self._current_line,
                elapsed_seconds=elapsed,
                estimated_remaining_seconds=estimated_remaining,
                percent_complete=percent,
            )
        
        return PrinterStatus(
            state=self.state,
            hotend_temp=self.hotend_temp,
            hotend_target=self.hotend_target,
            bed_temp=self.bed_temp,
            bed_target=self.bed_target,
            chamber_temp=self.chamber_temp,
            fan_speed=self.fan_speed,
            position=self.position,
            progress=progress,
            filament_slots=self._filament_slots,
        )
    
    async def load_gcode(self, gcode_path: Path) -> bool:
        """Load a G-code file for printing."""
        try:
            with open(gcode_path, "r") as f:
                self._gcode_lines = f.readlines()
            
            # Count layers
            self._total_layers = sum(
                1 for line in self._gcode_lines 
                if ";LAYER:" in line or ";LAYER_CHANGE" in line
            )
            
            self._current_line = 0
            self._current_layer = 0
            
            self.logger.info(
                "gcode_loaded",
                path=str(gcode_path),
                lines=len(self._gcode_lines),
                layers=self._total_layers,
            )
            
            return True
            
        except Exception as e:
            self.logger.error("gcode_load_error", error=str(e))
            return False
    
    async def start_print(self) -> bool:
        """Start the print job."""
        if not self._gcode_lines:
            self.logger.error("no_gcode_loaded")
            return False
        
        self.state = PrinterState.HEATING
        self._print_start_time = time.time()
        
        # Simulate heating
        await self._heat_to_target()
        
        self.state = PrinterState.PRINTING
        
        self.logger.info("print_started")
        
        return True
    
    async def _heat_to_target(self) -> None:
        """Simulate heating process."""
        # Parse G-code for temperature commands
        for line in self._gcode_lines[:100]:  # Check first 100 lines
            if line.startswith("M104") or line.startswith("M109"):
                # Hotend temp
                if "S" in line:
                    try:
                        self.hotend_target = float(line.split("S")[1].split()[0])
                    except:
                        pass
            elif line.startswith("M140") or line.startswith("M190"):
                # Bed temp
                if "S" in line:
                    try:
                        self.bed_target = float(line.split("S")[1].split()[0])
                    except:
                        pass
        
        # Simulate heating (fast in simulation)
        heat_time = 5.0 / self.speed_multiplier  # 5 seconds real -> very fast
        
        steps = 10
        for i in range(steps):
            self.hotend_temp = 25 + (self.hotend_target - 25) * (i + 1) / steps
            self.bed_temp = 25 + (self.bed_target - 25) * (i + 1) / steps
            await asyncio.sleep(heat_time / steps)
        
        self.logger.info(
            "heating_complete",
            hotend=self.hotend_temp,
            bed=self.bed_temp,
        )
    
    async def execute_line(self, line: str) -> None:
        """Execute a single G-code line."""
        line = line.strip()
        
        # Skip comments and empty lines
        if not line or line.startswith(";"):
            # Check for layer change markers
            if ";LAYER:" in line or ";LAYER_CHANGE" in line:
                self._current_layer += 1
                if self._on_layer_change:
                    self._on_layer_change(self._current_layer)
            return
        
        # Parse movement commands
        if line.startswith("G0") or line.startswith("G1"):
            await self._execute_move(line)
        elif line.startswith("G28"):
            await self._execute_home(line)
        elif line.startswith("M104") or line.startswith("M109"):
            self._parse_hotend_temp(line)
        elif line.startswith("M140") or line.startswith("M190"):
            self._parse_bed_temp(line)
        elif line.startswith("M106"):
            self._parse_fan_speed(line)
        elif line.startswith("M107"):
            self.fan_speed = 0
    
    async def _execute_move(self, line: str) -> None:
        """Execute a move command."""
        x, y, z = self.position
        feedrate = 3000  # Default
        
        parts = line.split()
        for part in parts[1:]:
            if part.startswith("X"):
                x = float(part[1:])
            elif part.startswith("Y"):
                y = float(part[1:])
            elif part.startswith("Z"):
                z = float(part[1:])
            elif part.startswith("F"):
                feedrate = float(part[1:])
        
        # Calculate move time (simplified)
        dx = x - self.position[0]
        dy = y - self.position[1]
        dz = z - self.position[2]
        distance = (dx**2 + dy**2 + dz**2) ** 0.5
        
        move_time = (distance / feedrate * 60) / self.speed_multiplier
        
        # Simulate the move (capped to prevent long waits)
        await asyncio.sleep(min(move_time, 0.01))
        
        self.position = (x, y, z)
    
    async def _execute_home(self, line: str) -> None:
        """Execute homing command."""
        self.position = (0.0, 0.0, 0.0)
        await asyncio.sleep(0.1 / self.speed_multiplier)
    
    def _parse_hotend_temp(self, line: str) -> None:
        """Parse hotend temperature command."""
        if "S" in line:
            try:
                self.hotend_target = float(line.split("S")[1].split()[0])
                self.hotend_temp = self.hotend_target  # Instant in simulation
            except:
                pass
    
    def _parse_bed_temp(self, line: str) -> None:
        """Parse bed temperature command."""
        if "S" in line:
            try:
                self.bed_target = float(line.split("S")[1].split()[0])
                self.bed_temp = self.bed_target  # Instant in simulation
            except:
                pass
    
    def _parse_fan_speed(self, line: str) -> None:
        """Parse fan speed command."""
        if "S" in line:
            try:
                pwm = int(line.split("S")[1].split()[0])
                self.fan_speed = int(pwm / 255 * 100)
            except:
                pass
    
    async def run_print(
        self,
        progress_callback: Callable[[PrintProgress], None] | None = None,
    ) -> bool:
        """
        Run the full print simulation.
        
        Args:
            progress_callback: Called periodically with progress updates
            
        Returns:
            True if print completed successfully
        """
        if not await self.start_print():
            return False
        
        try:
            for i, line in enumerate(self._gcode_lines):
                if self.state != PrinterState.PRINTING:
                    break
                
                self._current_line = i
                await self.execute_line(line)
                
                # Report progress periodically
                if progress_callback and i % 100 == 0:
                    progress_callback(self.status.progress)
            
            self.state = PrinterState.COMPLETE
            self.logger.info("print_complete")
            return True
            
        except Exception as e:
            self.state = PrinterState.ERROR
            self.logger.error("print_error", error=str(e))
            return False
    
    async def pause(self) -> None:
        """Pause the print."""
        if self.state == PrinterState.PRINTING:
            self.state = PrinterState.PAUSED
            self.logger.info("print_paused")
    
    async def resume(self) -> None:
        """Resume a paused print."""
        if self.state == PrinterState.PAUSED:
            self.state = PrinterState.PRINTING
            self.logger.info("print_resumed")
    
    async def cancel(self) -> None:
        """Cancel the print."""
        self.state = PrinterState.IDLE
        self._gcode_lines = []
        self._current_line = 0
        self.logger.info("print_cancelled")
    
    def get_mock_camera_image(self, camera_id: int = 0) -> bytes:
        """
        Get a mock camera image.
        
        Returns a simple placeholder image.
        In a real implementation, this would return renders of the
        current print state.
        """
        try:
            from PIL import Image
            import io
            
            # Create a simple mock image
            width, height = 640, 480
            img = Image.new("RGB", (width, height), color=(40, 40, 40))
            
            # Add some text/indicators
            from PIL import ImageDraw
            draw = ImageDraw.Draw(img)
            
            # Draw build plate
            plate_color = (60, 60, 70)
            draw.rectangle([50, 350, 590, 450], fill=plate_color)
            
            # Draw print progress indicator
            if self.state == PrinterState.PRINTING and self.status.progress:
                progress = self.status.progress.percent_complete / 100
                draw.rectangle(
                    [50, 330, 50 + int(540 * progress), 345],
                    fill=(0, 200, 100),
                )
            
            # Add status text
            status_text = f"State: {self.state.value}"
            draw.text((10, 10), status_text, fill=(200, 200, 200))
            
            temp_text = f"Hotend: {self.hotend_temp:.0f}°C  Bed: {self.bed_temp:.0f}°C"
            draw.text((10, 30), temp_text, fill=(200, 200, 200))
            
            # Convert to bytes
            buffer = io.BytesIO()
            img.save(buffer, format="PNG")
            return buffer.getvalue()
            
        except ImportError:
            # Return empty bytes if PIL not available
            return b""
