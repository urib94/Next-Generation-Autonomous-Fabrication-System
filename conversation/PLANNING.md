## Phase 1: Architectural Analysis & Tool Selection (Reasoning Phase)

---

## Executive Summary

This document outlines the comprehensive architectural analysis and tool selection for building a Multi-Agent System (MAS) for autonomous 3D printing fabrication. The system is optimized for two hardware configurations:
- **Single-Camera Setup**: Bambu Lab P2S (one camera)
- **Dual-Camera Setup**: Creality K2 Plus Combo (two AI cameras)

Target Hardware: **RTX 2080 Ti (11GB VRAM)** + **Intel 12th Gen i7**

---

## 1. Hardware Analysis & Constraints

### 1.1 GPU Specifications (RTX 2080 Ti)
| Specification | Value |
|---------------|-------|
| VRAM | 11GB GDDR6 |
| Memory Bandwidth | 616 GB/s |
| CUDA Cores | 4,352 |
| Tensor Cores | 544 (2nd Gen) |
| Supported Precision | FP16, INT8, INT4 |
| PCIe | 3.0 x16 |

**Key Constraint**: 11GB VRAM limits us to **7B-8B parameter models** at Q4 quantization for smooth inference (~20-40 tokens/sec).

### 1.2 CPU Specifications (Intel 12th Gen i7)
- 12-16 cores (P+E cores)
- Suitable for running CPU-offloaded tasks
- Can handle G-code parsing, mesh validation, and deterministic algorithms

### 1.3 VRAM Budget Allocation
| Component | Estimated VRAM | Purpose |
|-----------|---------------|---------|
| Local SLM (Code/Syntax) | 3-4 GB | G-code validation, log parsing |
| Local VLM (Critic Agent) | 4-5 GB | Visual inspection, defect detection |
| System/Framework Overhead | 1-2 GB | CUDA context, buffers |
| **Total** | **~10-11 GB** | Maximum utilization |

---

## 2. Model Selection & Comparison

### 2.1 Cloud API Models (High-Fidelity Mode)

#### Gemini 2.5 Family Comparison

| Model | Tokens/Sec | Cost (per 1M tokens) | Context Window | Best Use Case |
|-------|------------|---------------------|----------------|---------------|
| **Gemini 2.5 Pro** | ~50-80 | $11.25 input / $45 output | 1M (2M planned) | Complex reasoning, code generation, agentic workflows |
| **Gemini 2.5 Flash** | 274+ | $0.75 input / $3 output | 1M | Real-time tasks, quick responses, cost-efficient |
| **Gemini 2.5 Flash-Lite** | 300+ | ~$0.30 input / $1.20 output | 1M | High-throughput classification, summarization |

**Recommendation for This System**:
- **Planner Agent**: Gemini 2.5 Pro (complex reasoning, intent decomposition)
- **Coder Agent**: Gemini 2.5 Pro (code generation for CadQuery)
- **Parameter Optimizer**: Gemini 2.5 Flash (quick parameter tuning)
- **Eco-Mode Operations**: Gemini 2.5 Flash-Lite (iterative loops, simple validation)

### 2.2 Local Models (RTX 2080 Ti Optimized)

#### Local LLM Options for SLM Tasks

| Model | Parameters | Quantization | VRAM (Q4) | Tokens/Sec | Best For |
|-------|------------|--------------|-----------|------------|----------|
| **Qwen2.5-7B-Instruct** | 7B | Q4_K_M | 4.5 GB | 25-35 | G-code validation, log parsing |
| **Llama-3.1-8B-Instruct** | 8B | Q4_K_M | 5 GB | 20-30 | General code understanding |
| **Phi-3-mini-4k** | 3.8B | Q4_K_M | 2.5 GB | 40-50 | Fast syntax checking |
| **DeepSeek-Coder-V2-Lite** | 2.4B | Q4_K_M | 1.8 GB | 50-60 | Code-specific tasks |

**Recommended SLM**: **Qwen2.5-7B-Instruct (Q4_K_M)** - Best balance of capability and VRAM usage.

#### Local VLM Options for Visual Inspection

| Model | Parameters | VRAM (Q4) | Speed | Capabilities |
|-------|------------|-----------|-------|--------------|
| **Qwen2.5-VL-7B-Instruct** | 7B | 5 GB | 10-15 fps | Object detection, OCR, defect detection |
| **Qwen2.5-VL-3B-Instruct** | 3B | 2.5 GB | 20-25 fps | Fast inspection, basic defect detection |
| **Moondream2** | 1.9B | 1.5 GB | 30+ fps | Lightweight, edge-friendly |
| **MiniCPM-V-2.6** | 8B | 5.5 GB | 8-12 fps | Best accuracy, multi-image |

**Recommended VLM Configuration**:
- **Primary (Accuracy)**: Qwen2.5-VL-7B-Instruct (when GPU available)
- **Fallback (Speed)**: Moondream2 (lightweight, real-time monitoring)
- **Dual-Camera Setup**: Run Moondream2 on both feeds simultaneously (3 GB total)

---

## 3. Geometry Engine Selection

### 3.1 Comparative Analysis

| Criteria | OpenSCAD | CadQuery | Blender (Python API) | FreeCAD |
|----------|----------|----------|---------------------|---------|
| **LLM-Friendliness** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐⭐ |
| **Hallucination Rate** | Medium | Low | High | Medium |
| **Manifold Guarantee** | Yes (CSG) | Yes (OCCT) | No (mesh-based) | Yes (BREP) |
| **Python Native** | No (DSL) | **Yes** | Yes | Yes |
| **Parametric Control** | Good | **Excellent** | Complex | Good |
| **Documentation** | Good | Good | Extensive | Variable |
| **Headless Rendering** | Via CLI | **Native** | Via bpy | Via FreeCAD |

### 3.2 Decision: **CadQuery** ✅

**Justification**:
1. **LLM-Friendly**: Pure Python API eliminates DSL translation errors
2. **Semantic-to-Parametric**: Natural language maps directly to Python functions
3. **Manifold Guarantee**: Built on OpenCASCADE Technology (OCCT) - always watertight
4. **Inspection Ready**: Can export to multiple formats (STL, STEP, OBJ)
5. **Lower Hallucination Rate**: Simpler API reduces LLM errors

**Example CadQuery Code (LLM-Generated)**:
```python
import cadquery as cq

# Create a gear-like shape
gear = (
    cq.Workplane(\"XY\")
    .circle(20)  # Base circle
    .extrude(5)  # Extrude to height
    .faces(\">Z\")
    .workplane()
    .polygon(6, 15)  # Hexagonal feature
    .cutThruAll()
)

# Export for slicing
cq.exporters.export(gear, \"gear.stl\")
```

---

## 4. Orchestration Framework Selection

### 4.1 Framework Comparison

| Feature | LangGraph | CrewAI | AutoGen |
|---------|-----------|--------|---------|
| **Architecture** | Graph-based (DAG) | Role-based | Conversational |
| **State Management** | Explicit checkpoints | Built-in | Message-based |
| **Human-in-the-Loop** | `interrupt_before` | `human_input=True` | `UserProxyAgent` |
| **Cyclic Workflows** | **Native support** | Limited | Via conversation |
| **Learning Curve** | Steep | Gentle | Medium |
| **Production Ready** | **Yes** | Yes | Yes (Azure) |
| **Visual Debugging** | LangGraph Studio | Limited | AutoGen Studio |

### 4.2 Decision: **LangGraph** ✅

**Justification per Source Document Requirements**:

1. **\"Human-on-the-loop\"**: LangGraph's `interrupt_before` allows explicit human checkpoints
2. **\"Cyclic Refinement\"**: Native support for cycles in workflow graphs (Code → Render → VLM → Code)
3. **State Management**: Explicit state objects track printer state, filament inventory
4. **Parallel Processing**: Can run multiple agents concurrently (design + slicing prep)
5. **Integration**: Works seamlessly with LangChain tools for API calls

**Architecture Diagram**:
```
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Planner   │───▶│   Coder     │───▶│   Critic    │
│   Agent     │    │   Agent     │    │   (VLM)     │
└─────────────┘    └─────────────┘    └──────┬──────┘
       ▲                                      │
       │              Refinement Loop         │
       └──────────────────────────────────────┘
                          │
                          ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│   Slicer    │───▶│  Executor   │───▶│  Inspector  │
│   Manager   │    │   Agent     │    │   (VLM)     │
└─────────────┘    └─────────────┘    └─────────────┘
```

---

## 5. Hybrid Compute Strategy

### 5.1 AI vs Algorithm Division of Labor

| Task Type | Handler | Rationale |
|-----------|---------|-----------|
| **High-Level Reasoning** | Cloud LLM (Gemini 2.5 Pro) | Complex intent decomposition |
| **Code Generation** | Cloud LLM (Gemini 2.5 Pro) | CadQuery script generation |
| **Visual Critique** | Local VLM (Qwen2.5-VL-7B) | PIVOT-style visual feedback |
| **Defect Detection** | Local VLM (Moondream2) | Real-time monitoring |
| **G-code Validation** | Local SLM (Qwen2.5-7B) | Syntax checking |
| **Log Parsing** | Local SLM (Phi-3-mini) | Low-latency extraction |
| **Math Calculations** | Python (NumPy) | Cooling time, travel distance |
| **Slicing** | CLI Slicer (OrcaSlicer) | Deterministic output |
| **Geometry Rendering** | CadQuery + VTK | Preview generation |
| **G-code Execution** | Serial/MQTT Protocol | Hardware communication |

### 5.2 Cost Profiles

#### High-Fidelity Mode
```yaml
planner_agent:
  model: gemini-2.5-pro
  use_case: complex_reasoning
  
coder_agent:
  model: gemini-2.5-pro
  use_case: code_generation
  
critic_agent:
  model: gemini-2.5-pro  # For complex visual analysis
  fallback: local_qwen_vl_7b
  
parameter_optimizer:
  model: gemini-2.5-flash
  use_case: quick_tuning
```

#### Eco-Mode
```yaml
planner_agent:
  model: gemini-2.5-flash-lite
  use_case: simple_tasks
  
coder_agent:
  model: local_qwen2.5_7b  # For iterative refinements
  use_case: code_fixes
  
critic_agent:
  model: local_qwen_vl_3b
  use_case: basic_inspection
  
validator:
  model: local_phi3_mini
  use_case: syntax_check
```

---

## 6. Printer Integration Analysis

### 6.1 Bambu Lab P2S (Single-Camera Configuration)

**Specifications**:
- Build Volume: 256×256×256 mm
- Speed: Up to 600 mm/s
- Camera: 1× HD 1080p camera (AI-enabled)
- AI Features: Spaghetti detection, first layer inspection
- Connectivity: WiFi, LAN Mode, Bambu Cloud
- Filament System: AMS 2 Pro (4 colors, expandable to 20)

**Integration Strategy**:
```yaml
camera_config:
  count: 1
  resolution: 1920x1080
  fps: 30
  position: \"top-down\"
  
vlm_assignment:
  primary_camera:
    model: qwen2.5_vl_7b
    tasks:
      - print_quality_assessment
      - spaghetti_detection
      - first_layer_check
      - completion_verification
```

**Viability Assessment**: ✅ **VIABLE**
- Single camera provides adequate coverage for enclosed printer
- Bambu's API supports remote monitoring and control
- AI detection can be augmented with our VLM agents

### 6.2 Creality K2 Plus Combo (Dual-Camera Configuration)

**Specifications**:
- Build Volume: 350×350×350 mm
- Speed: Up to 600 mm/s
- Cameras: 2× AI cameras (one general view, one nozzle-focused)
- AI Features: Spaghetti detection, flow compensation
- Connectivity: WiFi, Creality Cloud, Local Network
- Heated Chamber: Up to 60°C (better for ABS/ASA)

**Integration Strategy**:
```yaml
camera_config:
  count: 2
  camera_1:  # General view
    resolution: 1920x1080
    fps: 30
    position: \"wide-angle\"
  camera_2:  # Nozzle focus
    resolution: 1920x1080
    fps: 30
    position: \"nozzle-close\"
    
vlm_assignment:
  camera_1:
    model: moondream2  # Lightweight for continuous monitoring
    tasks:
      - overall_print_monitoring
      - spaghetti_detection
      - warping_detection
  camera_2:
    model: qwen2.5_vl_3b  # More capable for detail work
    tasks:
      - extrusion_quality
      - layer_adhesion
      - flow_compensation_feedback
```

**Viability Assessment**: ✅ **HIGHLY VIABLE**
- Dual cameras enable specialized monitoring
- Larger build volume supports more complex prints
- Heated chamber expands material compatibility
- Can run two lightweight VLMs simultaneously (3-4 GB total)

---

## 7. System Modules Design

### 7.1 Design Module (Ref: Sections 2.1 - 2.3)

```python
# Implements logic from Source 1, Section 2.1-2.3
class DesignModule:
    \"\"\"
    Multi-agent design module implementing PIVOT algorithm concept.
    
    Agents:
    - Planner: Decomposes user prompts into sub-tasks
    - Coder: Generates CadQuery scripts
    - Critic: Visual feedback loop (VLM-based)
    \"\"\"
    
    def __init__(self, config: DesignConfig):
        self.planner = PlannerAgent(model=config.planner_model)
        self.coder = CoderAgent(model=config.coder_model)
        self.critic = CriticAgent(vlm=config.vlm_model)
        self.geometry_engine = CadQueryEngine()
```

### 7.2 Process Engineering Module (Ref: Section 3)

```python
# Implements logic from Source 1, Section 3
class ProcessModule:
    \"\"\"
    Slicing and parameter optimization module.
    
    Components:
    - SlicerManager: Drives OrcaSlicer CLI
    - ParameterOptimizer: Tweaks print parameters
    \"\"\"
    
    def __init__(self, config: ProcessConfig):
        self.slicer = OrcaSlicerCLI(path=config.slicer_path)
        self.optimizer = ParameterOptimizer(
            material_profiles=config.material_profiles
        )
```

### 7.3 Hardware Interface (Ref: Section 4)

```python
# Implements logic from Source 1, Section 4
class HardwareInterface:
    \"\"\"
    Printer communication and state management.
    
    Components:
    - DigitalTwin: Tracks printer state and inventory
    - GCodeExecutor: Safe command streaming with guardrails
    \"\"\"
    
    def __init__(self, config: HardwareConfig):
        self.digital_twin = PrinterDigitalTwin(config.printer_type)
        self.executor = GCodeExecutor(
            connection=config.connection,
            guardrails=SafetyGuardrails()
        )
```

---

## 8. Development Roadmap

### Phase 1: Foundation (Week 1-2)
- [ ] Set up development environment
- [ ] Install CadQuery, LangGraph, Ollama
- [ ] Configure local models (Qwen2.5-7B, Moondream2)
- [ ] Create printer simulator class

### Phase 2: Design Module (Week 3-4)
- [ ] Implement Planner Agent
- [ ] Implement Coder Agent (CadQuery generation)
- [ ] Implement Critic Agent (VLM feedback loop)
- [ ] Test PIVOT-style iterative refinement

### Phase 3: Process Module (Week 5-6)
- [ ] Integrate OrcaSlicer CLI
- [ ] Implement Parameter Optimizer
- [ ] Create material profile database
- [ ] Test semantic parameter mapping

### Phase 4: Hardware Interface (Week 7-8)
- [ ] Implement Digital Twin
- [ ] Create G-code Executor with guardrails
- [ ] Integrate camera feeds (simulator)
- [ ] Test end-to-end pipeline

### Phase 5: Integration & Testing (Week 9-10)
- [ ] Full system integration
- [ ] Real printer testing (if available)
- [ ] Performance optimization
- [ ] Documentation

---

## 9. File Structure

```
Next-Generation-Autonomous-Fabrication-System/
├── .claude/
│   └── CLAUDE.md                    # Claude configuration
├── docs/
│   ├── PLANNING.md                  # This document
│   └── API_REFERENCE.md             # API documentation
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── settings.py              # Global settings
│   │   ├── printer_profiles/
│   │   │   ├── bambu_p2s.yaml
│   │   │   └── creality_k2_plus.yaml
│   │   └── material_profiles/
│   │       ├── pla.yaml
│   │       ├── petg.yaml
│   │       └── abs.yaml
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── planner_agent.py         # Task decomposition
│   │   ├── coder_agent.py           # CadQuery generation
│   │   ├── critic_agent.py          # VLM visual feedback
│   │   ├── slicer_agent.py          # Slicer management
│   │   └── executor_agent.py        # G-code execution
│   ├── models/
│   │   ├── __init__.py
│   │   ├── llm_interface.py         # Cloud LLM wrapper
│   │   ├── local_llm.py             # Local SLM (Ollama)
│   │   └── local_vlm.py             # Local VLM
│   ├── geometry/
│   │   ├── __init__.py
│   │   ├── cadquery_engine.py       # Geometry generation
│   │   └── mesh_validator.py        # Manifold checking
│   ├── slicing/
│   │   ├── __init__.py
│   │   ├── orca_slicer_cli.py       # OrcaSlicer wrapper
│   │   └── parameter_optimizer.py   # Print parameter tuning
│   ├── hardware/
│   │   ├── __init__.py
│   │   ├── digital_twin.py          # Printer state management
│   │   ├── gcode_executor.py        # Safe G-code streaming
│   │   ├── camera_interface.py      # Camera feed handling
│   │   └── safety_guardrails.py     # Safety checks
│   ├── orchestration/
│   │   ├── __init__.py
│   │   ├── workflow_graph.py        # LangGraph workflow
│   │   └── state_manager.py         # Workflow state
│   ├── simulation/
│   │   ├── __init__.py
│   │   ├── printer_simulator.py     # Mock printer
│   │   └── camera_simulator.py      # Mock camera feeds
│   └── utils/
│       ├── __init__.py
│       ├── logging_config.py
│       └── image_utils.py
├── tests/
│   ├── __init__.py
│   ├── test_agents/
│   ├── test_geometry/
│   └── test_hardware/
├── examples/
│   ├── simple_gear.py
│   └── multi_color_print.py
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

## 10. Dependencies

```txt
# requirements.txt

# Core Framework
langgraph>=0.2.0
langchain>=0.2.0
langchain-google-genai>=1.0.0

# Geometry Engine
cadquery>=2.4.0
ocp-vscode>=1.0.0  # For visualization
trimesh>=4.0.0     # Mesh operations
numpy>=1.24.0

# Local AI Models
ollama>=0.3.0
transformers>=4.40.0
torch>=2.2.0

# Slicing
# (OrcaSlicer installed separately as CLI tool)

# Hardware Communication
pyserial>=3.5
paho-mqtt>=2.0.0

# Computer Vision
opencv-python>=4.9.0
pillow>=10.0.0

# Utilities
pyyaml>=6.0
pydantic>=2.0.0
httpx>=0.27.0

# Development
pytest>=8.0.0
pytest-asyncio>=0.23.0
black>=24.0.0
mypy>=1.8.0
```

---

## 11. Appendix: Model Download Commands

```bash
# Install Ollama first
# Windows: Download from https://ollama.com/download

# Pull required models
ollama pull qwen2.5:7b-instruct-q4_K_M      # SLM for code validation
ollama pull qwen2.5-coder:7b-instruct        # Alternative coder model
ollama pull moondream:latest                 # Lightweight VLM
ollama pull llava:7b-v1.6                    # Alternative VLM

# For Qwen2.5-VL (requires transformers)
# Use HuggingFace: Qwen/Qwen2.5-VL-7B-Instruct
```

---

**Document Version**: 1.0  
**Last Updated**: 2025-01-23  
**Author**: AI Architect System
`
}