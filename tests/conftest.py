"""
Pytest Configuration and Shared Fixtures
=========================================

Provides common fixtures for testing the fabrication system.
"""

import asyncio
import os
import tempfile
from pathlib import Path
from typing import AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Set test environment before importing project modules
os.environ["OPERATING_MODE"] = "eco"
os.environ["CLOUD_API_KEY"] = "test-api-key"


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for async tests."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Provide a temporary directory for test outputs."""
    with tempfile.TemporaryDirectory(prefix="fab_test_") as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_cadquery_code() -> str:
    """Provide sample CadQuery code for testing."""
    return '''import cadquery as cq

# Create a simple box
result = cq.Workplane("XY").box(30, 20, 10)
'''


@pytest.fixture
def sample_cadquery_code_with_hole() -> str:
    """Provide sample CadQuery code with a hole."""
    return '''import cadquery as cq

# Create a box with a center hole
box = cq.Workplane("XY").box(30, 20, 10)
result = box.faces(">Z").workplane().hole(5)
'''


@pytest.fixture
def sample_invalid_code() -> str:
    """Provide invalid code for error testing."""
    return '''import cadquery as cq

# Missing result variable
box = cq.Workplane("XY").box(30, 20, 10)
'''


@pytest.fixture
def sample_syntax_error_code() -> str:
    """Provide code with syntax error."""
    return '''import cadquery as cq

# Syntax error - missing parenthesis
result = cq.Workplane("XY".box(30, 20, 10)
'''


@pytest.fixture
def mock_llm_response():
    """Create a mock LLM response."""
    mock = MagicMock()
    mock.content = '''```python
import cadquery as cq

result = cq.Workplane("XY").box(30, 20, 10)
```'''
    return mock


@pytest.fixture
def mock_planner_response():
    """Create a mock planner LLM response."""
    mock = MagicMock()
    mock.content = '''{
    "intent_summary": "Create a simple box",
    "sub_tasks": [
        {
            "id": 1,
            "description": "Create base box",
            "feature": "box",
            "parameters": {"width": 30, "height": 20, "depth": 10},
            "depends_on": []
        }
    ],
    "global_constraints": [],
    "recommended_material": "PLA",
    "estimated_complexity": 2
}'''
    return mock


@pytest.fixture
def mock_critic_response():
    """Create a mock critic VLM response."""
    mock = MagicMock()
    mock.content = '''{
    "approved": true,
    "overall_assessment": "Geometry matches intent. Simple box created correctly.",
    "critiques": [],
    "printability_issues": [],
    "refinement_prompt": null,
    "confidence": 0.95
}'''
    return mock


@pytest.fixture
def mock_gemini_client(mock_llm_response):
    """Create a mock Gemini client."""
    mock_client = AsyncMock()
    mock_client.ainvoke = AsyncMock(return_value=mock_llm_response)
    return mock_client


@pytest.fixture
def sample_stl_content() -> bytes:
    """Provide minimal valid STL content (ASCII format)."""
    return b'''solid test
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 1 1 0
    endloop
  endfacet
  facet normal 0 0 -1
    outer loop
      vertex 0 0 0
      vertex 1 1 0
      vertex 0 1 0
    endloop
  endfacet
endsolid test
'''


@pytest.fixture
def sample_stl_file(temp_dir, sample_stl_content) -> Path:
    """Create a sample STL file."""
    stl_path = temp_dir / "test_model.stl"
    stl_path.write_bytes(sample_stl_content)
    return stl_path


# Markers for different test categories
def pytest_configure(config):
    """Configure custom pytest markers."""
    config.addinivalue_line("markers", "slow: marks tests as slow")
    config.addinivalue_line("markers", "integration: marks integration tests")
    config.addinivalue_line("markers", "requires_gpu: marks tests requiring GPU")
    config.addinivalue_line("markers", "requires_ollama: marks tests requiring Ollama")
    config.addinivalue_line("markers", "requires_cadquery: marks tests requiring CadQuery")
