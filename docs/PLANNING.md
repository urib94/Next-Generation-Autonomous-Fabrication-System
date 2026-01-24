# Next-Generation Autonomous Fabrication System - Planning Document

> **Version**: 1.0  
> **Architecture**: Multi-Agent System (MAS) for Agentic Manufacturing  
> **Target Hardware**: RTX 2080 Ti (11GB) + Intel 12th Gen i7

---

## 1. Executive Summary

This system implements autonomous 3D printing through a multi-agent architecture combining cloud LLMs, local VLMs/SLMs, and deterministic algorithms. Optimized for consumer-grade hardware with support for single-camera (Bambu P2S) and dual-camera (Creality K2 Plus) configurations.

---

## 2. Hardware Specifications & Constraints

### 2.1 GPU (RTX 2080 Ti)
| Spec | Value | Implication |
|------|-------|-------------|
| VRAM | 11GB GDDR6 | Max 7B-8B models @ Q4 |
| Tensor Cores | 544 (2nd Gen) | INT8/FP16 acceleration |
| Memory BW | 616 GB/s | 25-35 tok/sec throughput |

### 2.2 VRAM Budget
```
┌─────────────────────────────────────────┐
│ Local SLM (Qwen2.5-7B Q4)    │ 4.5 GB  │
│ Local VLM (Qwen2.5-VL-7B)    │ 5.0 GB  │
│ CUDA/Framework Overhead       │ 1.5 GB  │
├─────────────────────────────────────────┤
│ TOTAL                         │ 11.0 GB │
└─────────────────────────────────────────┘
```

---

## 3. Model Selection

### 3.1 Cloud API (High-Fidelity Mode)
| Agent | Model | Cost/1M tokens | Use Case |
|-------|-------|----------------|----------|
| Planner | Gemini 2.5 Pro | $11.25 in / $45 out | Complex reasoning |
| Coder | Gemini 2.5 Pro | $11.25 in / $45 out | CadQuery generation |
| Optimizer | Gemini 2.5 Flash | $0.75 in / $3 out | Parameter tuning |
| Eco Tasks | Gemini 2.5 Flash-Lite | $0.30 in / $1.20 out | Iterative loops |

### 3.2 Local Models (RTX 2080 Ti)
| Role | Model | VRAM | Speed | Purpose |
|------|-------|------|-------|---------|
| SLM | Qwen2.5-7B-Instruct Q4_K_M | 4.5 GB | 25-35 t/s | G-code validation |
| VLM Primary | Qwen2.5-VL-7B-Instruct | 5.0 GB | 10-15 fps | Defect detection |
| VLM Fast | Moondream2 | 1.5 GB | 30+ fps | Real-time monitoring |

---

## 4. Architecture Decisions

### 4.1 Geometry Engine: **CadQuery** ✅
- Pure Python API → Low hallucination rate
- OpenCASCADE kernel → Guaranteed manifold geometry
- Direct semantic-to-parametric translation

### 4.2 Orchestration: **LangGraph** ✅
- Native cyclic workflow support (Code→Render→VLM→Code)
- Explicit `interrupt_before` for human-in-the-loop
- State checkpointing for recovery

### 4.3 Slicer: **OrcaSlicer CLI** ✅
- Fork of PrusaSlicer with advanced features
- CLI interface for automation
- Supports both target printers

---

## 5. Hybrid Compute Strategy

```
┌────────────────────────────────────────────────────────────────┐
│                    HYBRID COMPUTE MATRIX                        │
├─────────────────────┬──────────────────────────────────────────┤
│ TASK                │ HANDLER                                   │
├─────────────────────┼──────────────────────────────────────────┤
│ Intent Decomposition│ Cloud LLM (Gemini 2.5 Pro)               │
│ CadQuery Generation │ Cloud LLM (Gemini 2.5 Pro)               │
│ Visual Critique     │ Local VLM (Qwen2.5-VL-7B) + PIVOT        │
│ Real-time Monitor   │ Local VLM (Moondream2)                   │
│ G-code Validation   │ Local SLM (Qwen2.5-7B)                   │
│ Math Calculations   │ Deterministic (NumPy)                    │
│ Slicing             │ Deterministic (OrcaSlicer CLI)           │
│ Mesh Validation     │ Deterministic (trimesh)                  │
│ Hardware Protocol   │ Deterministic (pyserial/paho-mqtt)       │
└─────────────────────┴──────────────────────────────────────────┘
```

---

## 6. Printer Configurations

### 6.1 Bambu Lab P2S (Single-Camera)
```yaml
build_volume: [256, 256, 256]  # mm
max_speed: 600  # mm/s
cameras: 1
camera_position: "top-down"
connectivity: ["wifi", "lan", "bambu_cloud"]
filament_system: "AMS 2 Pro"  # Up to 20 colors

vlm_config:
  camera_0: qwen2.5_vl_7b
  tasks: [quality_check, spaghetti_detect, layer_inspect]
```

### 6.2 Creality K2 Plus (Dual-Camera)
```yaml
build_volume: [350, 350, 350]  # mm
max_speed: 600  # mm/s
cameras: 2
camera_positions: ["wide-angle", "nozzle-close"]
heated_chamber: 60  # °C - enables ABS/ASA
connectivity: ["wifi", "creality_cloud", "local"]
filament_system: "CFS"  # 4-16 colors

vlm_config:
  camera_0: moondream2  # Wide-angle: continuous monitoring
  camera_1: qwen2.5_vl_3b  # Nozzle: detail inspection
  total_vram: 3.5 GB  # Parallel operation
```

---

## 7. System Modules

### 7.1 Design Module (Source: Sections 2.1-2.3)
```
User Prompt → [Planner] → Sub-tasks
                ↓
           [Coder] → CadQuery Script
                ↓
           [Render] → Preview Image
                ↓
           [Critic/VLM] → Feedback
                ↓
           (Loop until approved)
```

### 7.2 Process Module (Source: Section 3)
```
STL File → [SlicerManager] → G-code
              ↓
         [ParameterOptimizer]
              ↓
         Semantic Request: "high strength"
              ↓
         Concrete Parameters: infill=60%, walls=4
```

### 7.3 Hardware Interface (Source: Section 4)
```
G-code → [SafetyGuardrails] → [GCodeExecutor] → Printer
              ↓                      ↓
         Bed crash prevention    State tracking
              ↓                      ↓
         [DigitalTwin] ←── Filament inventory
```

---

## 8. Development Phases

| Phase | Duration | Deliverables |
|-------|----------|--------------|
| 1. Foundation | Week 1-2 | Environment, models, simulator |
| 2. Design Module | Week 3-4 | Planner, Coder, Critic + PIVOT loop |
| 3. Process Module | Week 5-6 | OrcaSlicer integration, optimizer |
| 4. Hardware Interface | Week 7-8 | Digital twin, executor, cameras |
| 5. Integration | Week 9-10 | Full pipeline, testing, docs |

---

## 9. Cost Profiles

### High-Fidelity Mode
- **When**: Complex designs, new geometries, critical prints
- **Models**: Gemini 2.5 Pro (reasoning), Qwen-VL-7B (local vision)
- **Est. Cost**: $0.05-0.15 per design iteration

### Eco-Mode
- **When**: Simple modifications, iterative refinements, monitoring
- **Models**: Gemini 2.5 Flash-Lite (cloud), Qwen2.5-7B + Moondream2 (local)
- **Est. Cost**: $0.01-0.03 per design iteration

---

## 10. Key Dependencies

```
langgraph>=0.2.0          # Orchestration
cadquery>=2.4.0           # Geometry engine
ollama>=0.3.0             # Local model serving
langchain-google-genai    # Gemini API
opencv-python>=4.9.0      # Vision processing
pyserial>=3.5             # Hardware communication
paho-mqtt>=2.0.0          # MQTT protocol
```

---

*Last Updated: 2025-01-23*
