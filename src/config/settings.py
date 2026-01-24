"""
Global Configuration Settings
=============================

Implements logic from Source Document, Phase 3 - Cost Profiles

Manages configuration for:
- Model selection (cloud vs local, high-fidelity vs eco-mode)
- Printer profiles (Bambu P2S, Creality K2 Plus)
- Material profiles
- Hardware connections
"""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class OperatingMode(str, Enum):
    """Cost-profile operating modes."""
    HIGH_FIDELITY = "high_fidelity"  # SOTA models for complex tasks
    ECO = "eco"                       # Efficient models for iterative tasks
    LOCAL_ONLY = "local_only"         # No cloud API, fully offline


class PrinterType(str, Enum):
    """Supported printer configurations."""
    BAMBU_P2S = "bambu_p2s"           # Single camera, AMS 2 Pro
    CREALITY_K2_PLUS = "creality_k2_plus"  # Dual camera, heated chamber
    SIMULATOR = "simulator"            # Mock printer for testing


class CloudModelConfig(BaseSettings):
    """
    Cloud LLM configuration for Gemini 2.5 family.
    
    Implements cost optimization from Source Document, Section 3.
    """
    model_config = SettingsConfigDict(
        env_prefix="CLOUD_",
        extra="ignore"
    )
    
    # Gemini 2.5 model selection
    planner_model: str = Field(
        default="gemini-2.5-pro-preview-05-06",
        description="Model for Planner Agent (complex reasoning)"
    )
    coder_model: str = Field(
        default="gemini-2.5-pro-preview-05-06",
        description="Model for Coder Agent (code generation)"
    )
    optimizer_model: str = Field(
        default="gemini-2.5-flash-preview-05-20",
        description="Model for Parameter Optimizer (quick tuning)"
    )
    eco_model: str = Field(
        default="gemini-2.5-flash-lite-preview-06-17",
        description="Model for Eco-Mode operations"
    )
    
    # API configuration
    api_key: str = Field(
        default="",
        description="Google AI API key"
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Generation temperature"
    )
    max_tokens: int = Field(
        default=4096,
        description="Maximum tokens per response"
    )


class LocalModelConfig(BaseSettings):
    """
    Local model configuration for RTX 2080 Ti (11GB VRAM).
    
    VRAM Budget:
    - SLM: 4.5 GB (Qwen2.5-7B Q4)
    - VLM: 5.0 GB (Qwen2.5-VL-7B) or 1.5 GB (Moondream2)
    - Overhead: 1.5 GB
    """
    model_config = SettingsConfigDict(
        env_prefix="LOCAL_",
        extra="ignore"
    )
    
    # Ollama configuration
    ollama_host: str = Field(
        default="http://localhost:11434",
        description="Ollama server URL"
    )
    
    # SLM for G-code validation and log parsing
    slm_model: str = Field(
        default="qwen2.5:7b-instruct-q4_K_M",
        description="Small Language Model for code validation"
    )
    slm_vram_gb: float = Field(
        default=4.5,
        description="Estimated VRAM usage"
    )
    
    # VLM for visual inspection (primary - accurate)
    vlm_primary_model: str = Field(
        default="qwen2.5-vl-7b-instruct",
        description="Primary VLM for detailed inspection"
    )
    vlm_primary_vram_gb: float = Field(
        default=5.0,
        description="Estimated VRAM usage"
    )
    
    # VLM for real-time monitoring (fast - lightweight)
    vlm_fast_model: str = Field(
        default="moondream:latest",
        description="Fast VLM for real-time monitoring"
    )
    vlm_fast_vram_gb: float = Field(
        default=1.5,
        description="Estimated VRAM usage"
    )
    
    # GPU constraints
    total_vram_gb: float = Field(
        default=11.0,
        description="Total available VRAM"
    )
    
    @property
    def can_run_primary_vlm(self) -> bool:
        """Check if we can fit primary VLM in VRAM alongside SLM."""
        return (self.slm_vram_gb + self.vlm_primary_vram_gb + 1.5) <= self.total_vram_gb


class HardwareConfig(BaseSettings):
    """
    Hardware interface configuration.
    
    Implements logic from Source Document, Section 4.
    """
    model_config = SettingsConfigDict(
        env_prefix="HARDWARE_",
        extra="ignore"
    )
    
    # Printer selection
    printer_type: PrinterType = Field(
        default=PrinterType.SIMULATOR,
        description="Target printer configuration"
    )
    
    # Connection settings
    serial_port: str | None = Field(
        default=None,
        description="Serial port for USB connection"
    )
    serial_baudrate: int = Field(
        default=115200,
        description="Serial communication baud rate"
    )
    mqtt_broker: str | None = Field(
        default=None,
        description="MQTT broker address for network printers"
    )
    mqtt_port: int = Field(
        default=1883,
        description="MQTT broker port"
    )
    
    # Safety limits (Implements guardrails from Section 4)
    max_bed_temp: int = Field(
        default=110,
        description="Maximum bed temperature (°C)"
    )
    max_hotend_temp: int = Field(
        default=300,
        description="Maximum hotend temperature (°C)"
    )
    max_travel_speed: int = Field(
        default=500,
        description="Maximum travel speed (mm/s)"
    )
    min_z_height: float = Field(
        default=0.0,
        description="Minimum Z height to prevent bed crashes"
    )


class SlicerConfig(BaseSettings):
    """
    Slicer configuration for OrcaSlicer CLI integration.
    
    Implements logic from Source Document, Section 3.
    """
    model_config = SettingsConfigDict(
        env_prefix="SLICER_",
        extra="ignore"
    )
    
    # OrcaSlicer path
    executable_path: Path = Field(
        default=Path("C:/Program Files/OrcaSlicer/orca-slicer-console.exe"),
        description="Path to OrcaSlicer CLI executable"
    )
    
    # Default settings
    default_profile: str = Field(
        default="0.20mm Standard",
        description="Default print quality profile"
    )
    
    # Output directory
    gcode_output_dir: Path = Field(
        default=Path("./output/gcode"),
        description="Directory for generated G-code files"
    )
    
    @field_validator("executable_path", mode="before")
    @classmethod
    def validate_path(cls, v: str | Path) -> Path:
        return Path(v)


class Settings(BaseSettings):
    """
    Master configuration combining all sub-configurations.
    
    Usage:
        settings = Settings()
        # Override with environment variables:
        # OPERATING_MODE=eco
        # CLOUD_API_KEY=your-key
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # Operating mode
    operating_mode: OperatingMode = Field(
        default=OperatingMode.HIGH_FIDELITY,
        description="Cost-profile operating mode"
    )
    
    # Project paths
    project_root: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent.parent,
        description="Project root directory"
    )
    output_dir: Path = Field(
        default=Path("./output"),
        description="Output directory for generated files"
    )
    
    # Sub-configurations
    cloud: CloudModelConfig = Field(default_factory=CloudModelConfig)
    local: LocalModelConfig = Field(default_factory=LocalModelConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    slicer: SlicerConfig = Field(default_factory=SlicerConfig)
    
    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging verbosity"
    )
    
    def get_active_llm_model(self) -> str:
        """Get the appropriate LLM model based on operating mode."""
        if self.operating_mode == OperatingMode.HIGH_FIDELITY:
            return self.cloud.planner_model
        elif self.operating_mode == OperatingMode.ECO:
            return self.cloud.eco_model
        else:  # LOCAL_ONLY
            return self.local.slm_model
    
    def get_active_vlm_model(self) -> str:
        """Get the appropriate VLM model based on operating mode."""
        if self.operating_mode == OperatingMode.HIGH_FIDELITY:
            return self.local.vlm_primary_model
        else:
            return self.local.vlm_fast_model


# Global settings instance (lazy-loaded)
_settings: Settings | None = None


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def configure(**kwargs: Any) -> Settings:
    """
    Configure settings with custom values.
    
    Example:
        configure(operating_mode=OperatingMode.ECO)
    """
    global _settings
    _settings = Settings(**kwargs)
    return _settings
