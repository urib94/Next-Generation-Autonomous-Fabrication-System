#!/usr/bin/env python3
"""
Quick Geometry Example
======================

Demonstrates direct CadQuery code execution without LLM.
Useful for testing the geometry engine independently.

Usage:
    python examples/quick_geometry.py

Requirements:
    - CadQuery installed (conda install -c conda-forge cadquery)
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def run_quick_geometry():
    """Generate geometry directly with CadQuery."""
    from src.geometry.cadquery_engine import CadQueryEngine, generate_geometry

    print("=" * 60)
    print("Quick Geometry Generation")
    print("=" * 60)

    # Example 1: Simple Box
    print("\n1. Generating a simple box...")
    box_code = '''import cadquery as cq

# Create a rounded box
box = cq.Workplane("XY").box(40, 30, 20)
result = box.edges(">Z").fillet(3)
'''

    output_dir = Path("./output/quick_geometry")
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = CadQueryEngine(output_dir=output_dir)
    result = engine.execute_code(box_code, filename="simple_box")

    if result.success:
        print(f"  ✓ STL generated: {result.stl_path}")
        print(f"  ✓ Vertices: {result.mesh_info.get('vertices', 'N/A')}")
        print(f"  ✓ Volume: {result.mesh_info.get('volume', 'N/A'):.2f} mm³")
    else:
        print(f"  ✗ Failed: {result.error}")

    # Example 2: Bracket with Holes
    print("\n2. Generating a mounting bracket...")
    bracket_code = '''import cadquery as cq

# Create an L-bracket with mounting holes
base = cq.Workplane("XY").box(60, 40, 5)

# Add vertical wall
wall = (
    cq.Workplane("XY")
    .workplane(offset=5)
    .center(-25, 0)
    .box(10, 40, 30)
)
bracket = base.union(wall)

# Add mounting holes
bracket = (
    bracket
    .faces("<Z")
    .workplane()
    .pushPoints([(20, 10), (20, -10)])
    .hole(5)
)

# Add fillets for strength
result = bracket.edges("|Z").fillet(2)
'''

    result = engine.execute_code(bracket_code, filename="bracket")

    if result.success:
        print(f"  ✓ STL generated: {result.stl_path}")
        print(f"  ✓ Vertices: {result.mesh_info.get('vertices', 'N/A')}")
    else:
        print(f"  ✗ Failed: {result.error}")

    # Example 3: Cylindrical Container
    print("\n3. Generating a cylindrical container...")
    container_code = '''import cadquery as cq

# Create a cylindrical container (like a cup)
outer_radius = 25
inner_radius = 22
height = 50
wall_thickness = outer_radius - inner_radius

# Outer cylinder
container = cq.Workplane("XY").circle(outer_radius).extrude(height)

# Cut inner cavity (leave bottom)
container = container.faces(">Z").workplane().hole(inner_radius * 2, depth=height - 3)

# Add a handle
handle = (
    cq.Workplane("XZ")
    .center(outer_radius + 5, height / 2)
    .ellipse(8, 15)
    .extrude(5)
)

result = container.union(handle)
'''

    result = engine.execute_code(container_code, filename="container")

    if result.success:
        print(f"  ✓ STL generated: {result.stl_path}")
        print(f"  ✓ Vertices: {result.mesh_info.get('vertices', 'N/A')}")
        print(f"  ✓ Is manifold: {result.mesh_info.get('is_manifold', 'N/A')}")
    else:
        print(f"  ✗ Failed: {result.error}")

    print("\n" + "=" * 60)
    print(f"Output files saved to: {output_dir.absolute()}")
    print("=" * 60)


def run_structural_analysis():
    """Run structural analysis on generated geometry."""
    from src.geometry.structural_analyzer import StructuralAnalyzer, StructuralRisk

    print("\n" + "=" * 60)
    print("Structural Analysis Example")
    print("=" * 60)

    # Check if we have generated files
    output_dir = Path("./output/quick_geometry")
    stl_files = list(output_dir.glob("*.stl")) if output_dir.exists() else []

    if not stl_files:
        print("\nNo STL files found. Run geometry generation first.")
        return

    analyzer = StructuralAnalyzer(material="PLA")

    for stl_path in stl_files:
        print(f"\nAnalyzing: {stl_path.name}")
        print("-" * 40)

        result = analyzer.analyze(stl_path)

        risk_emoji = {
            StructuralRisk.LOW: "✓",
            StructuralRisk.MEDIUM: "⚠",
            StructuralRisk.HIGH: "✗",
            StructuralRisk.CRITICAL: "☠",
        }

        print(f"  Risk Level: {risk_emoji.get(result.overall_risk, '?')} {result.overall_risk.value.upper()}")
        print(f"  Min Wall Thickness: {result.min_wall_thickness:.2f}mm")
        print(f"  Stable on Bed: {'Yes' if result.is_stable_on_bed else 'No'}")
        print(f"  Analysis Time: {result.analysis_time_ms:.1f}ms")

        if result.recommendations:
            print(f"  Recommendations:")
            for rec in result.recommendations[:3]:
                print(f"    • {rec}")


if __name__ == "__main__":
    print("Quick Geometry Examples")
    print("-" * 40)
    print("1. Generate geometry (requires CadQuery)")
    print("2. Run structural analysis (requires trimesh)")
    print("3. Both")

    choice = input("\nEnter choice (1, 2, or 3): ").strip()

    try:
        if choice in ["1", "3"]:
            run_quick_geometry()

        if choice in ["2", "3"]:
            run_structural_analysis()

    except ImportError as e:
        print(f"\nMissing dependency: {e}")
        print("Install with: conda install -c conda-forge cadquery")
        print("             pip install trimesh scipy")
