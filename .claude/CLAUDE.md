# CLAUDE.md - Project Configuration for Claude AI Assistant

## Project Overview
**Name**: Next-Generation Autonomous Fabrication System  
**Type**: Multi-Agent AI System for 3D Printing Automation  
**Language**: Python 3.11+  
**Architecture**: LangGraph-based orchestration with hybrid cloud/local AI

---

## Quick Reference

### Core Commands
```bash
# Environment setup
python -m venv .venv
.venv\Scripts\activate  # Windows
pip install -r requirements.txt

# Local model setup
ollama pull qwen2.5:7b-instruct-q4_K_M
ollama pull moondream:latest

# Run tests
pytest tests/ -v

# Run example
python examples/simple_gear.py
```

### Key Files
| File | Purpose |
|------|---------|
| `src/orchestration/workflow_graph.py` | Main LangGraph workflow |
| `src/agents/planner_agent.py` | Intent decomposition |
| `src/agents/coder_agent.py` | CadQuery code generation |
| `src/agents/critic_agent.py` | VLM visual feedback (PIVOT) |
| `src/geometry/cadquery_engine.py` | Geometry generation/export |
| `src/slicing/orca_slicer_cli.py` | Slicer integration |
| `src/hardware/gcode_executor.py` | Safe G-code streaming |

---

## Architecture Summary

### Agent Roles
1. **Planner Agent** (Cloud LLM) → Decomposes user prompts into sub-tasks
2. **Coder Agent** (Cloud LLM) → Generates CadQuery Python scripts
3. **Critic Agent** (Local VLM) → Visual feedback loop using PIVOT algorithm
4. **Slicer Agent** (Deterministic) → Drives OrcaSlicer CLI
5. **Executor Agent** (Deterministic) → Safe G-code streaming with guardrails

### Compute Distribution
```
┌─────────────────┬────────────────────────────────┐
│ Cloud (API)     │ Gemini 2.5 Pro/Flash          │
│                 │ - Complex reasoning            │
│                 │ - Code generation              │
├─────────────────┼────────────────────────────────┤
│ Local GPU       │ Qwen2.5-7B, Qwen2.5-VL-7B     │
│ (RTX 2080 Ti)   │ - G-code validation            │
│                 │ - Visual inspection            │
├─────────────────┼────────────────────────────────┤
│ Deterministic   │ CadQuery, OrcaSlicer, NumPy    │
│ (CPU)           │ - Geometry, slicing, math      │
└─────────────────┴────────────────────────────────┘
```

---

## Coding Standards

### Type Hints
All functions must have complete type annotations:
```python
def generate_geometry(
    prompt: str,
    parameters: dict[str, Any],
    *,
    validate: bool = True
) -> CadQueryResult:
    ...
```

### Documentation
Reference source document sections in comments:
```python
# Implements logic from Source 1, Section 2.1 - Planner Agent
class PlannerAgent:
    """Decomposes user prompts into fabrication sub-tasks."""
    ...
```

### Error Handling
Use custom exceptions for domain-specific errors:
```python
class GeometryError(FabricationError): ...
class SlicingError(FabricationError): ...
class ExecutionError(FabricationError): ...
```

---

## Configuration

### Environment Variables
```bash
# .env file
GOOGLE_API_KEY=your-gemini-api-key
OLLAMA_HOST=http://localhost:11434
ORCASLICER_PATH=C:/Program Files/OrcaSlicer/orca-slicer-console.exe
PRINTER_TYPE=bambu_p2s  # or creality_k2_plus
```

### Printer Profiles
Located in `src/config/printer_profiles/`:
- `bambu_p2s.yaml` - Single camera, AMS 2 Pro
- `creality_k2_plus.yaml` - Dual camera, heated chamber

### Material Profiles
Located in `src/config/material_profiles/`:
- `pla.yaml`, `petg.yaml`, `abs.yaml`, `tpu.yaml`

---

## Testing

### Run Tests
```bash
# All tests
pytest tests/ -v

# Specific module
pytest tests/test_agents/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Categories
- `tests/test_agents/` - Agent behavior tests
- `tests/test_geometry/` - CadQuery generation tests
- `tests/test_hardware/` - Simulator and executor tests
- `tests/test_integration/` - End-to-end workflow tests

---

## Common Tasks

### Adding a New Agent
1. Create agent file in `src/agents/`
2. Inherit from `BaseAgent` class
3. Implement required methods: `process()`, `validate()`
4. Register in workflow graph

### Adding Material Profile
1. Create YAML in `src/config/material_profiles/`
2. Define temperature, speed, and retraction settings
3. Add semantic mappings (e.g., "high_strength" → parameters)

### Modifying Workflow
1. Edit `src/orchestration/workflow_graph.py`
2. Use LangGraph's `StateGraph` for node management
3. Add edges with conditions for branching logic

---

## Troubleshooting

### Common Issues

**VRAM Exhaustion**
```python
# Use smaller model in eco-mode
config.vlm_model = "moondream2"  # 1.5GB vs 5GB
```

**Ollama Connection Failed**
```bash
# Ensure Ollama is running
ollama serve
# Check port
curl http://localhost:11434/api/tags
```

**CadQuery Import Error**
```bash
# Install with conda for OCCT dependencies
conda install -c conda-forge cadquery
```

**Slicer Not Found**
```bash
# Verify path in .env
ORCASLICER_PATH="C:/Program Files/OrcaSlicer/orca-slicer-console.exe"
```

---

## Project Structure
```
src/
├── agents/           # AI agent implementations
├── config/           # YAML configurations
├── geometry/         # CadQuery engine
├── hardware/         # Printer communication
├── models/           # LLM/VLM interfaces
├── orchestration/    # LangGraph workflows
├── simulation/       # Printer/camera simulators
├── slicing/          # OrcaSlicer integration
└── utils/            # Shared utilities
```

---

## References

- **Source Document**: Research Process Fundamentals and Planning
- **CadQuery Docs**: https://cadquery.readthedocs.io/
- **LangGraph Docs**: https://langchain-ai.github.io/langgraph/
- **Gemini API**: https://ai.google.dev/docs
- **OrcaSlicer**: https://github.com/SoftFever/OrcaSlicer

---

*This file configures Claude AI assistant behavior for this project.*
