#!/usr/bin/env python3
"""
Simple Gear Example
===================

Demonstrates the fabrication workflow by generating a simple spur gear.

This example shows:
1. Setting up the environment
2. Running the full workflow
3. Generating CadQuery code via LLM
4. Structural analysis of the result
5. Exporting to STL

Usage:
    python examples/simple_gear.py

Requirements:
    - GOOGLE_API_KEY environment variable set
    - CadQuery installed (conda install -c conda-forge cadquery)
    - Optional: Ollama running for local VLM
"""

import asyncio
import os
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


async def run_simple_gear_example():
    """Run the simple gear fabrication example."""
    from src.config import OperatingMode, configure, get_settings
    from src.orchestration.workflow_graph import FabricationWorkflow

    print("=" * 60)
    print("Next-Generation Autonomous Fabrication System")
    print("Simple Gear Example")
    print("=" * 60)

    # Check for API key
    if not os.environ.get("GOOGLE_API_KEY"):
        print("\nERROR: GOOGLE_API_KEY environment variable not set.")
        print("Please set it in your .env file or environment:")
        print("  export GOOGLE_API_KEY=your-api-key")
        return None

    # Configure settings
    settings = configure(
        operating_mode=OperatingMode.HIGH_FIDELITY,
        output_dir=Path("./output/examples"),
    )

    print(f"\nConfiguration:")
    print(f"  Operating Mode: {settings.operating_mode.value}")
    print(f"  Output Directory: {settings.output_dir}")
    print(f"  Planner Model: {settings.cloud.planner_model}")
    print(f"  Coder Model: {settings.cloud.coder_model}")

    # Create the workflow
    workflow = FabricationWorkflow(
        max_iterations=3,
        enable_structural_check=True,
    )

    # Define the prompt
    prompt = """
    Create a spur gear with the following specifications:
    - 20 teeth
    - Module: 2mm (tooth size)
    - Face width: 10mm
    - Center hole diameter: 8mm for a shaft
    - Add small fillets on the teeth edges

    The gear should be printable on an FDM printer without supports.
    """

    print(f"\nDesign Request:")
    print("-" * 40)
    print(prompt.strip())
    print("-" * 40)

    print("\nStarting fabrication workflow...")
    print("This will:")
    print("  1. Plan the geometry decomposition")
    print("  2. Generate CadQuery code")
    print("  3. Execute and render the model")
    print("  4. Perform structural analysis")
    print("  5. Visual critique (if image generated)")
    print("  6. Export final STL")
    print()

    # Run the workflow
    try:
        final_state = await workflow.run(
            prompt=prompt,
            context={"material": "PLA", "printer": "bambu_p2s"},
            thread_id="simple_gear_example",
        )

        # Print results
        print("\n" + "=" * 60)
        print("WORKFLOW COMPLETE")
        print("=" * 60)

        print(f"\nFinal Phase: {final_state['phase']}")
        print(f"Iterations: {final_state.get('metrics', {}).get('total_iterations', 0)}")

        if final_state.get("error"):
            print(f"\nError: {final_state['error']}")

        if final_state.get("plan"):
            print(f"\nPlanner Summary:")
            print(f"  Intent: {final_state['plan'].intent_summary}")
            print(f"  Tasks: {len(final_state['plan'].sub_tasks)}")
            print(f"  Complexity: {final_state['plan'].estimated_complexity}/10")

        if final_state.get("code"):
            print(f"\nGenerated Code:")
            print(f"  Length: {len(final_state['code'].code)} characters")
            print(f"  Self-repair attempts: {final_state['code'].self_repair_attempts}")

            # Save the code to a file
            code_path = settings.output_dir / "simple_gear_code.py"
            code_path.parent.mkdir(parents=True, exist_ok=True)
            code_path.write_text(final_state["code"].get_full_script())
            print(f"  Saved to: {code_path}")

        if final_state.get("structural_analysis"):
            struct = final_state["structural_analysis"]
            print(f"\nStructural Analysis:")
            print(f"  Risk Level: {struct.overall_risk.value}")
            print(f"  Min Wall Thickness: {struct.min_wall_thickness:.2f}mm")
            print(f"  Stable on Bed: {struct.is_stable_on_bed}")
            if struct.recommendations:
                print(f"  Recommendations:")
                for rec in struct.recommendations[:3]:
                    print(f"    - {rec}")

        if final_state.get("final_stl_path"):
            print(f"\nOutput Files:")
            print(f"  STL: {final_state['final_stl_path']}")
            if final_state.get("final_image_path"):
                print(f"  Image: {final_state['final_image_path']}")

        return final_state

    except Exception as e:
        print(f"\nWorkflow failed with error: {e}")
        import traceback
        traceback.print_exc()
        return None


async def run_direct_code_generation():
    """
    Alternative: Generate gear code directly without full workflow.

    Useful for testing just the code generation component.
    """
    from src.agents.coder_agent import CoderAgent, CoderInput

    print("\n" + "=" * 60)
    print("Direct Code Generation (No Full Workflow)")
    print("=" * 60)

    coder = CoderAgent(
        enable_self_repair=True,
        enable_few_shot=True,
    )

    input_data = CoderInput(
        raw_prompt="""
        Create a simple spur gear:
        - 16 teeth
        - Module 2.5mm
        - 8mm face width
        - 6mm center bore
        """,
        max_self_repair_attempts=3,
    )

    print("\nGenerating code with self-repair enabled...")

    result = await coder.generate_with_self_repair(input_data)

    if result.is_success and result.output:
        print("\nCode generated successfully!")
        print(f"Self-repair attempts: {result.output.self_repair_attempts}")
        print(f"Execution success: {result.output.final_execution_success}")
        print("\nGenerated code preview (first 500 chars):")
        print("-" * 40)
        print(result.output.code[:500])
        print("-" * 40)
    else:
        print(f"\nCode generation failed: {result.error}")


if __name__ == "__main__":
    print("Choose example to run:")
    print("  1. Full workflow (requires API key)")
    print("  2. Direct code generation only")

    choice = input("\nEnter choice (1 or 2): ").strip()

    if choice == "2":
        asyncio.run(run_direct_code_generation())
    else:
        asyncio.run(run_simple_gear_example())
