"""
Curated Few-Shot Examples for CadQuery Code Generation
======================================================

Based on Text-to-CadQuery paper's approach of providing in-context examples.
These examples are carefully selected to demonstrate common CadQuery patterns
and help the LLM generate correct code on the first attempt.

Reference: "Text-to-CadQuery: A New Paradigm for CAD Generation" (arXiv:2505.06507)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class CadQueryExample:
    """A single CadQuery code example."""
    description: str
    code: str
    features: list[str]  # Tags for example selection
    difficulty: int  # 1-5 scale
    common_errors: list[str]  # Errors this example helps prevent


# Curated examples covering common patterns and gotchas
CADQUERY_EXAMPLES: list[CadQueryExample] = [
    CadQueryExample(
        description="A simple box with filleted top edges",
        code='''import cadquery as cq

# Create base box
box = cq.Workplane("XY").box(50, 30, 20)

# Fillet the top edges
# IMPORTANT: Use ">Z" to select edges on the top face (highest Z)
result = box.edges(">Z").fillet(3)
''',
        features=["box", "fillet", "edge_selection"],
        difficulty=1,
        common_errors=[
            "Forgetting to select specific edges before fillet",
            "Using wrong edge selector syntax",
        ],
    ),
    
    CadQueryExample(
        description="A cylinder with a centered through-hole",
        code='''import cadquery as cq

# Create outer cylinder
outer = cq.Workplane("XY").circle(25).extrude(40)

# Cut inner hole through center
# IMPORTANT: Select top face first, then create workplane, then cut hole
result = outer.faces(">Z").workplane().hole(10)
''',
        features=["cylinder", "hole", "face_selection", "workplane"],
        difficulty=1,
        common_errors=[
            "Not establishing workplane before hole operation",
            "Confusing circle().extrude() with cylinder primitive",
        ],
    ),
    
    CadQueryExample(
        description="Boolean union of two overlapping boxes",
        code='''import cadquery as cq

# Create first box at origin
box1 = cq.Workplane("XY").box(30, 30, 20)

# Create second box offset in X direction
# IMPORTANT: Use .center() to offset, not .translate()
box2 = cq.Workplane("XY").center(15, 0).box(30, 30, 20)

# Union the two boxes into single solid
result = box1.union(box2)
''',
        features=["box", "union", "boolean", "center"],
        difficulty=2,
        common_errors=[
            "Shapes not overlapping for valid boolean",
            "Using translate() which moves the workplane not the object",
        ],
    ),
    
    CadQueryExample(
        description="A bracket with mounting holes",
        code='''import cadquery as cq

# Base plate
base = cq.Workplane("XY").box(60, 40, 5)

# Add vertical wall using union
wall = (
    cq.Workplane("XY")
    .workplane(offset=5)  # Start above base
    .center(-25, 0)  # Position at edge
    .box(10, 40, 30)
)
bracket = base.union(wall)

# Add mounting holes to base plate
# IMPORTANT: Use pushPoints() for multiple holes
bracket = (
    bracket
    .faces("<Z")  # Select bottom face
    .workplane()
    .pushPoints([(20, 10), (20, -10), (-10, 10), (-10, -10)])
    .hole(5)
)

result = bracket
''',
        features=["bracket", "hole", "union", "pushPoints", "multiple_holes"],
        difficulty=3,
        common_errors=[
            "Not using pushPoints for multiple holes",
            "Holes not going through - need to select correct face",
        ],
    ),
    
    CadQueryExample(
        description="A simple spur gear (20 teeth)",
        code='''import cadquery as cq
import math

# Gear parameters
teeth = 20
module = 2.0  # mm (tooth size)
pressure_angle = 20  # degrees
face_width = 10  # mm
shaft_hole = 8  # mm

# Derived dimensions
pitch_diameter = module * teeth  # 40mm
addendum = module  # Height above pitch circle
dedendum = 1.25 * module  # Depth below pitch circle
outer_diameter = pitch_diameter + 2 * addendum
root_diameter = pitch_diameter - 2 * dedendum

# Create gear blank (outer cylinder)
gear = cq.Workplane("XY").circle(outer_diameter / 2).extrude(face_width)

# Cut tooth gaps (simplified rectangular approximation)
# For production gears, use involute profile
tooth_angle = 360 / teeth
tooth_width = module * 1.5  # Approximate

for i in range(teeth):
    angle = i * tooth_angle
    # Rotate workplane and cut rectangular slot
    gear = gear.cut(
        cq.Workplane("XY")
        .transformed(rotate=(0, 0, angle))
        .center(outer_diameter / 2, 0)
        .rect(module * 2, tooth_width)
        .extrude(face_width)
    )

# Add center shaft hole
gear = gear.faces(">Z").workplane().hole(shaft_hole)

result = gear
''',
        features=["gear", "loop", "transformed", "rotate", "hole"],
        difficulty=4,
        common_errors=[
            "Forgetting to use .transformed() for rotation",
            "Not cutting deep enough for tooth gaps",
            "Shaft hole not centered",
        ],
    ),
    
    CadQueryExample(
        description="A rounded box (all edges filleted)",
        code='''import cadquery as cq

# Create box
box = cq.Workplane("XY").box(40, 30, 20)

# Fillet ALL edges with same radius
# IMPORTANT: Use .edges() without selector to get all edges
result = box.edges().fillet(3)
''',
        features=["box", "fillet", "rounded"],
        difficulty=1,
        common_errors=[
            "Fillet radius too large for geometry",
            "Trying to fillet edges that would self-intersect",
        ],
    ),
    
    CadQueryExample(
        description="A pipe (hollow cylinder)",
        code='''import cadquery as cq

outer_radius = 20
inner_radius = 15
height = 50

# Create outer cylinder
pipe = cq.Workplane("XY").circle(outer_radius).extrude(height)

# Create inner cylinder and cut it out
pipe = pipe.cut(
    cq.Workplane("XY").circle(inner_radius).extrude(height)
)

# Alternative: Use shell operation
# pipe = cq.Workplane("XY").circle(outer_radius).extrude(height).shell(-(outer_radius - inner_radius))

result = pipe
''',
        features=["pipe", "hollow", "cut", "shell"],
        difficulty=2,
        common_errors=[
            "Inner cylinder taller than outer causing invalid boolean",
            "Shell with wrong sign (positive vs negative thickness)",
        ],
    ),
    
    CadQueryExample(
        description="A chamfered edge box",
        code='''import cadquery as cq

# Create box
box = cq.Workplane("XY").box(40, 30, 20)

# Chamfer only the top edges
# IMPORTANT: chamfer() takes distance, not angle
result = box.edges(">Z").chamfer(2)
''',
        features=["box", "chamfer", "edge_selection"],
        difficulty=1,
        common_errors=[
            "Confusing chamfer distance with angle",
            "Chamfer too large causing invalid geometry",
        ],
    ),
    
    CadQueryExample(
        description="Extruding a custom 2D sketch",
        code='''import cadquery as cq

# Create custom 2D profile using lines and arcs
profile = (
    cq.Workplane("XY")
    .lineTo(30, 0)
    .lineTo(30, 20)
    .threePointArc((25, 25), (20, 20))
    .lineTo(0, 20)
    .close()  # IMPORTANT: Always close the sketch
)

# Extrude the profile
result = profile.extrude(15)
''',
        features=["sketch", "lineTo", "arc", "close", "extrude", "custom"],
        difficulty=3,
        common_errors=[
            "Forgetting to close() the sketch",
            "Arc points not forming valid arc",
            "Self-intersecting profile",
        ],
    ),
    
    CadQueryExample(
        description="A counterbored hole",
        code='''import cadquery as cq

# Create base block
block = cq.Workplane("XY").box(40, 40, 20)

# Add counterbored hole (for bolt head to sit flush)
# IMPORTANT: cboreHole(hole_dia, cbore_dia, cbore_depth, depth=None)
result = (
    block
    .faces(">Z")
    .workplane()
    .cboreHole(5, 10, 5)  # M5 bolt with 10mm counterbore, 5mm deep
)
''',
        features=["hole", "counterbore", "cboreHole", "fastener"],
        difficulty=2,
        common_errors=[
            "Parameter order confusion in cboreHole",
            "Counterbore depth deeper than total depth",
        ],
    ),
    
    CadQueryExample(
        description="Linear pattern of holes",
        code='''import cadquery as cq

# Create base plate
plate = cq.Workplane("XY").box(100, 40, 10)

# Create linear pattern of holes
# IMPORTANT: Use rarray(x_spacing, y_spacing, x_count, y_count)
result = (
    plate
    .faces(">Z")
    .workplane()
    .rarray(20, 0, 4, 1)  # 4 holes, 20mm apart in X direction
    .hole(5)
)
''',
        features=["pattern", "rarray", "hole", "linear_pattern"],
        difficulty=2,
        common_errors=[
            "rarray parameters in wrong order",
            "Pattern extends beyond part boundary",
        ],
    ),
    
    CadQueryExample(
        description="Polar pattern (circular array)",
        code='''import cadquery as cq
import math

# Create base disk
disk = cq.Workplane("XY").circle(40).extrude(10)

# Create polar pattern of holes around center
# IMPORTANT: Use polarArray(radius, start_angle, angle_span, count)
result = (
    disk
    .faces(">Z")
    .workplane()
    .polarArray(30, 0, 360, 6)  # 6 holes at 30mm radius, full circle
    .hole(5)
)
''',
        features=["pattern", "polarArray", "hole", "circular_pattern"],
        difficulty=2,
        common_errors=[
            "Angle span 360 creates overlapping first/last hole",
            "Radius too large, holes extend beyond part",
        ],
    ),
]


def get_examples_for_features(features: list[str], max_examples: int = 3) -> list[CadQueryExample]:
    """
    Select relevant examples based on requested features.
    
    Args:
        features: List of feature tags to match (e.g., ["gear", "hole"])
        max_examples: Maximum number of examples to return
        
    Returns:
        List of matching CadQueryExample objects, prioritized by relevance
    """
    # Score each example by feature overlap
    scored_examples: list[tuple[int, CadQueryExample]] = []
    
    features_lower = {f.lower() for f in features}
    
    for example in CADQUERY_EXAMPLES:
        example_features = {f.lower() for f in example.features}
        overlap = len(features_lower & example_features)
        
        if overlap > 0:
            scored_examples.append((overlap, example))
    
    # Sort by overlap score (descending) then difficulty (ascending)
    scored_examples.sort(key=lambda x: (-x[0], x[1].difficulty))
    
    # Return top examples
    return [ex for _, ex in scored_examples[:max_examples]]


def get_examples_for_prompt(prompt: str, max_examples: int = 2) -> list[CadQueryExample]:
    """
    Select relevant examples based on natural language prompt.
    
    Uses simple keyword matching to identify likely features.
    
    Args:
        prompt: Natural language description of desired geometry
        max_examples: Maximum number of examples to return
        
    Returns:
        List of relevant CadQueryExample objects
    """
    prompt_lower = prompt.lower()
    
    # Keyword to feature mapping
    keyword_features: dict[str, list[str]] = {
        "gear": ["gear", "loop", "transformed"],
        "tooth": ["gear"],
        "teeth": ["gear"],
        "hole": ["hole", "face_selection"],
        "holes": ["hole", "pushPoints", "pattern"],
        "bracket": ["bracket", "union", "hole"],
        "mount": ["bracket", "hole"],
        "box": ["box"],
        "cube": ["box"],
        "fillet": ["fillet", "edge_selection"],
        "round": ["fillet", "rounded"],
        "chamfer": ["chamfer", "edge_selection"],
        "cylinder": ["cylinder", "extrude"],
        "pipe": ["pipe", "hollow", "shell"],
        "tube": ["pipe", "hollow"],
        "hollow": ["pipe", "hollow", "shell"],
        "pattern": ["pattern", "rarray", "polarArray"],
        "array": ["pattern", "rarray", "polarArray"],
        "circular": ["polarArray", "circular_pattern"],
        "sketch": ["sketch", "lineTo", "custom"],
        "profile": ["sketch", "custom"],
        "union": ["union", "boolean"],
        "combine": ["union", "boolean"],
        "cut": ["cut", "boolean"],
        "subtract": ["cut", "boolean"],
        "counterbore": ["counterbore", "cboreHole"],
        "bolt": ["counterbore", "hole"],
        "screw": ["hole", "counterbore"],
    }
    
    # Find matching features
    matched_features: set[str] = set()
    for keyword, features in keyword_features.items():
        if keyword in prompt_lower:
            matched_features.update(features)
    
    if not matched_features:
        # Return basic examples if no specific features matched
        return [CADQUERY_EXAMPLES[0], CADQUERY_EXAMPLES[1]][:max_examples]
    
    return get_examples_for_features(list(matched_features), max_examples)


def format_examples_for_prompt(examples: list[CadQueryExample]) -> str:
    """
    Format examples as a string for inclusion in LLM prompt.
    
    Args:
        examples: List of CadQueryExample objects
        
    Returns:
        Formatted string with examples
    """
    lines = ["## Reference Examples:", ""]
    
    for i, example in enumerate(examples, 1):
        lines.append(f"### Example {i}: {example.description}")
        lines.append("```python")
        lines.append(example.code.strip())
        lines.append("```")
        
        if example.common_errors:
            lines.append(f"**Common pitfalls to avoid:**")
            for error in example.common_errors:
                lines.append(f"- {error}")
        
        lines.append("")
    
    return "\n".join(lines)


# Error-specific examples for self-repair
ERROR_REPAIR_EXAMPLES: dict[str, str] = {
    "workplane": '''
**Error Pattern**: "No workplane specified" or "workplane not found"
**Solution**: Ensure you start with cq.Workplane("XY") and re-establish workplane after operations:
```python
# WRONG:
shape = cq.box(10, 10, 10)  # Missing Workplane

# CORRECT:
shape = cq.Workplane("XY").box(10, 10, 10)

# After face selection, re-establish workplane:
shape = shape.faces(">Z").workplane().hole(5)  # Note .workplane() call
```
''',
    
    "fillet": '''
**Error Pattern**: "Cannot fillet edge" or "fillet failed"
**Solution**: Fillet radius may be too large, or edges are invalid. Try:
```python
# Check fillet radius is smaller than smallest adjacent face dimension
# WRONG:
box = cq.Workplane("XY").box(10, 10, 10).edges().fillet(6)  # Radius > half of dimension

# CORRECT:
box = cq.Workplane("XY").box(10, 10, 10).edges().fillet(2)  # Safe radius
```
''',
    
    "boolean": '''
**Error Pattern**: "Boolean operation failed" or "shapes don't intersect"
**Solution**: Ensure shapes overlap for union/intersect, or one fully contains the cut:
```python
# WRONG: Non-overlapping shapes
box1 = cq.Workplane("XY").box(10, 10, 10)
box2 = cq.Workplane("XY").center(100, 0).box(10, 10, 10)  # Too far away
result = box1.union(box2)

# CORRECT: Overlapping shapes
box1 = cq.Workplane("XY").box(10, 10, 10)
box2 = cq.Workplane("XY").center(5, 0).box(10, 10, 10)  # Overlapping
result = box1.union(box2)
```
''',
    
    "result": '''
**Error Pattern**: "Code did not produce a 'result' variable"
**Solution**: Always assign final geometry to variable named 'result':
```python
# WRONG:
shape = cq.Workplane("XY").box(10, 10, 10)
# Missing result assignment

# CORRECT:
shape = cq.Workplane("XY").box(10, 10, 10)
result = shape  # Explicit assignment

# Or directly:
result = cq.Workplane("XY").box(10, 10, 10)
```
''',
    
    "extrude": '''
**Error Pattern**: "extrude failed" or "cannot extrude"
**Solution**: Ensure you have a valid 2D sketch before extruding:
```python
# WRONG: Extruding 3D object
box = cq.Workplane("XY").box(10, 10, 10).extrude(5)  # Can't extrude a box

# CORRECT: Extrude 2D sketch
result = cq.Workplane("XY").circle(10).extrude(20)

# CORRECT: Create 2D then extrude
result = cq.Workplane("XY").rect(10, 20).extrude(5)
```
''',
    
    "close": '''
**Error Pattern**: "Wire is not closed" or "cannot create face"
**Solution**: When drawing custom profiles, always close the wire:
```python
# WRONG:
profile = cq.Workplane("XY").lineTo(10, 0).lineTo(10, 10).lineTo(0, 10)
# Wire is not closed!

# CORRECT:
profile = cq.Workplane("XY").lineTo(10, 0).lineTo(10, 10).lineTo(0, 10).close()
result = profile.extrude(5)
```
''',
}


def get_repair_hint_for_error(error_message: str) -> str | None:
    """
    Get a repair hint based on the error message.
    
    Args:
        error_message: The error message from CadQuery execution
        
    Returns:
        Repair hint string, or None if no matching hint
    """
    error_lower = error_message.lower()
    
    # Check for matching error patterns
    for pattern, hint in ERROR_REPAIR_EXAMPLES.items():
        if pattern in error_lower:
            return hint
    
    # Generic hints for common patterns
    if "manifold" in error_lower or "watertight" in error_lower:
        return '''
**Error**: Non-manifold geometry
**Solution**: Ensure all shapes form closed solids without self-intersection.
Check that boolean operations create valid solids.
'''
    
    if "syntax" in error_lower:
        return '''
**Error**: Python syntax error
**Solution**: Check for:
- Missing parentheses or brackets
- Incorrect indentation
- Missing import statements
'''
    
    return None
