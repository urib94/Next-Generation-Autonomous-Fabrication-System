"""
CAD Intermediate Representation (IR)
====================================

A structured intermediate representation between natural language
and CadQuery code, inspired by Zoo's KCL (KittyCAD Language) approach.

Reference: Zoo Design Studio architecture (github.com/KittyCAD/modeling-app)

Benefits:
- Explicit, inspectable representation of design intent
- Validates operations before code generation
- Enables deterministic code generation (same IR = same code)
- Improves few-shot learning by providing structured examples
- Better debugging and traceability

The IR acts as a contract between the Planner and Coder agents,
ensuring clear communication of geometric intent.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

import structlog

logger = structlog.get_logger(__name__)


class IROperation(str, Enum):
    """
    Supported CAD operations in the intermediate representation.
    
    These map directly to CadQuery operations.
    """
    # Primitive shapes
    BOX = "box"
    CYLINDER = "cylinder"
    SPHERE = "sphere"
    CONE = "cone"
    TORUS = "torus"
    WEDGE = "wedge"
    
    # 2D sketch operations
    CIRCLE = "circle"
    RECT = "rect"
    POLYGON = "polygon"
    ELLIPSE = "ellipse"
    SLOT = "slot"
    
    # 3D construction operations
    EXTRUDE = "extrude"
    REVOLVE = "revolve"
    LOFT = "loft"
    SWEEP = "sweep"
    
    # Modification operations
    FILLET = "fillet"
    CHAMFER = "chamfer"
    SHELL = "shell"
    
    # Boolean operations
    UNION = "union"
    CUT = "cut"
    INTERSECT = "intersect"
    
    # Feature operations
    HOLE = "hole"
    COUNTERBORE_HOLE = "cbore_hole"
    COUNTERSINK_HOLE = "csink_hole"
    THREAD = "thread"
    
    # Pattern operations
    LINEAR_PATTERN = "linear_pattern"
    POLAR_PATTERN = "polar_pattern"
    
    # Transform operations
    TRANSLATE = "translate"
    ROTATE = "rotate"
    MIRROR = "mirror"
    SCALE = "scale"


# Parameter schemas for validation
OPERATION_PARAMS: dict[IROperation, dict[str, dict[str, Any]]] = {
    IROperation.BOX: {
        "required": {"length": float, "width": float, "height": float},
        "optional": {"centered": bool},
    },
    IROperation.CYLINDER: {
        "required": {"radius": float, "height": float},
        "optional": {"centered": bool, "angle": float},
    },
    IROperation.SPHERE: {
        "required": {"radius": float},
        "optional": {"angle1": float, "angle2": float, "angle3": float},
    },
    IROperation.CONE: {
        "required": {"radius1": float, "radius2": float, "height": float},
        "optional": {"centered": bool},
    },
    IROperation.TORUS: {
        "required": {"major_radius": float, "minor_radius": float},
        "optional": {},
    },
    IROperation.CIRCLE: {
        "required": {"radius": float},
        "optional": {},
    },
    IROperation.RECT: {
        "required": {"width": float, "height": float},
        "optional": {"centered": bool},
    },
    IROperation.EXTRUDE: {
        "required": {"distance": float},
        "optional": {"taper": float, "both": bool},
    },
    IROperation.REVOLVE: {
        "required": {"angle": float},
        "optional": {"axis": str},
    },
    IROperation.FILLET: {
        "required": {"radius": float},
        "optional": {"edges": str},  # Edge selector
    },
    IROperation.CHAMFER: {
        "required": {"distance": float},
        "optional": {"edges": str, "distance2": float},
    },
    IROperation.SHELL: {
        "required": {"thickness": float},
        "optional": {"faces": str},
    },
    IROperation.HOLE: {
        "required": {"diameter": float},
        "optional": {"depth": float, "face": str},
    },
    IROperation.COUNTERBORE_HOLE: {
        "required": {"hole_diameter": float, "cbore_diameter": float, "cbore_depth": float},
        "optional": {"depth": float, "face": str},
    },
    IROperation.LINEAR_PATTERN: {
        "required": {"x_spacing": float, "y_spacing": float, "x_count": int, "y_count": int},
        "optional": {},
    },
    IROperation.POLAR_PATTERN: {
        "required": {"radius": float, "count": int},
        "optional": {"start_angle": float, "span_angle": float},
    },
    IROperation.TRANSLATE: {
        "required": {"x": float, "y": float, "z": float},
        "optional": {},
    },
    IROperation.ROTATE: {
        "required": {"angle": float},
        "optional": {"axis": str},
    },
    IROperation.MIRROR: {
        "required": {},
        "optional": {"plane": str},
    },
    IROperation.UNION: {
        "required": {},
        "optional": {"clean": bool},
    },
    IROperation.CUT: {
        "required": {},
        "optional": {"clean": bool},
    },
    IROperation.INTERSECT: {
        "required": {},
        "optional": {"clean": bool},
    },
}


@dataclass
class IRNode:
    """
    A single node in the CAD IR tree.
    
    Represents one geometric operation with its parameters
    and child operations (for booleans and modifications).
    """
    operation: IROperation
    parameters: dict[str, Any]
    children: list[IRNode] = field(default_factory=list)
    workplane: str = "XY"  # Default workplane
    comment: str = ""  # Human-readable description
    id: str = ""  # Optional identifier for references
    
    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "operation": self.operation.value,
            "parameters": self.parameters,
            "children": [c.to_dict() for c in self.children],
            "workplane": self.workplane,
            "comment": self.comment,
            "id": self.id,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IRNode:
        """Deserialize from dictionary."""
        return cls(
            operation=IROperation(data["operation"]),
            parameters=data.get("parameters", {}),
            children=[cls.from_dict(c) for c in data.get("children", [])],
            workplane=data.get("workplane", "XY"),
            comment=data.get("comment", ""),
            id=data.get("id", ""),
        )
    
    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate this node's parameters against the schema.
        
        Returns:
            (is_valid, list of error messages)
        """
        errors = []
        
        schema = OPERATION_PARAMS.get(self.operation)
        if not schema:
            # Unknown operation, can't validate
            return True, []
        
        required = schema.get("required", {})
        
        for param, expected_type in required.items():
            if param not in self.parameters:
                errors.append(f"{self.operation.value}: missing required parameter '{param}'")
            elif not isinstance(self.parameters[param], (expected_type, int, float)):
                # Allow int where float expected
                if not (expected_type == float and isinstance(self.parameters[param], (int, float))):
                    errors.append(
                        f"{self.operation.value}: parameter '{param}' should be "
                        f"{expected_type.__name__}, got {type(self.parameters[param]).__name__}"
                    )
        
        return len(errors) == 0, errors


@dataclass
class CADIR:
    """
    Complete CAD Intermediate Representation.
    
    This is the interface between the Planner and Coder agents.
    Contains the full tree of operations needed to create the geometry.
    """
    name: str
    description: str
    root_nodes: list[IRNode]
    units: Literal["mm", "inches"] = "mm"
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_json(self, indent: int = 2) -> str:
        """Serialize to JSON string."""
        return json.dumps({
            "name": self.name,
            "description": self.description,
            "root_nodes": [n.to_dict() for n in self.root_nodes],
            "units": self.units,
            "metadata": self.metadata,
        }, indent=indent)
    
    @classmethod
    def from_json(cls, json_str: str) -> CADIR:
        """Deserialize from JSON string."""
        data = json.loads(json_str)
        return cls(
            name=data.get("name", "unnamed"),
            description=data.get("description", ""),
            root_nodes=[IRNode.from_dict(n) for n in data.get("root_nodes", [])],
            units=data.get("units", "mm"),
            metadata=data.get("metadata", {}),
        )
    
    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate the entire IR for completeness and consistency.
        
        Returns:
            (is_valid, list of error messages)
        """
        errors = []
        
        if not self.root_nodes:
            errors.append("IR has no root nodes - nothing to generate")
        
        def validate_node(node: IRNode, path: str = "root"):
            # Validate this node
            is_valid, node_errors = node.validate()
            for err in node_errors:
                errors.append(f"{path}: {err}")
            
            # Validate children
            for i, child in enumerate(node.children):
                validate_node(child, f"{path}.{node.operation.value}[{i}]")
        
        for i, node in enumerate(self.root_nodes):
            validate_node(node, f"root[{i}]")
        
        return len(errors) == 0, errors
    
    def get_operations_summary(self) -> dict[str, int]:
        """Get a count of each operation type used."""
        counts: dict[str, int] = {}
        
        def count_node(node: IRNode):
            op = node.operation.value
            counts[op] = counts.get(op, 0) + 1
            for child in node.children:
                count_node(child)
        
        for node in self.root_nodes:
            count_node(node)
        
        return counts


class IRToCadQuery:
    """
    Transpiler from CAD IR to CadQuery Python code.
    
    This provides deterministic code generation: same IR always
    produces the same CadQuery code, making debugging and
    reproducibility easier.
    """
    
    def __init__(self):
        self._variable_counter = 0
        self._indent_level = 0
    
    def _next_var(self, prefix: str = "shape") -> str:
        """Generate unique variable name."""
        self._variable_counter += 1
        return f"{prefix}_{self._variable_counter}"
    
    def _indent(self) -> str:
        """Get current indentation."""
        return "    " * self._indent_level
    
    def transpile(self, ir: CADIR) -> str:
        """
        Convert CAD IR to CadQuery Python code.
        
        Args:
            ir: The CAD intermediate representation
            
        Returns:
            Complete Python script with CadQuery code
        """
        self._variable_counter = 0
        
        lines = [
            '"""',
            f'{ir.name}',
            f'{ir.description}',
            '',
            'Generated from CAD IR - Deterministic output',
            f'Units: {ir.units}',
            '"""',
            '',
            'import cadquery as cq',
            'import math',
            '',
        ]
        
        result_vars = []
        
        for node in ir.root_nodes:
            var_name, node_lines = self._transpile_node(node)
            lines.extend(node_lines)
            result_vars.append(var_name)
        
        # Combine all root nodes into final result
        lines.append('')
        lines.append('# Final result')
        if len(result_vars) == 1:
            lines.append(f'result = {result_vars[0]}')
        elif len(result_vars) > 1:
            lines.append(f'result = {result_vars[0]}')
            for var in result_vars[1:]:
                lines.append(f'result = result.union({var})')
        else:
            lines.append('result = None  # No geometry generated')
        
        return '\n'.join(lines)
    
    def _transpile_node(self, node: IRNode) -> tuple[str, list[str]]:
        """
        Transpile a single IR node to CadQuery code.
        
        Returns:
            (variable_name, list of code lines)
        """
        var = self._next_var()
        lines = []
        
        if node.comment:
            lines.append(f'# {node.comment}')
        
        p = node.parameters  # Shorthand
        
        # Generate code based on operation type
        if node.operation == IROperation.BOX:
            centered = p.get("centered", True)
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.box({p["length"]}, {p["width"]}, {p["height"]}, centered={centered})'
            )
        
        elif node.operation == IROperation.CYLINDER:
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.circle({p["radius"]}).extrude({p["height"]})'
            )
        
        elif node.operation == IROperation.SPHERE:
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.sphere({p["radius"]})'
            )
        
        elif node.operation == IROperation.CONE:
            # CadQuery doesn't have native cone, use cylinder with taper
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.circle({p["radius1"]}).extrude({p["height"]}, taper=-({p["radius1"]}-{p["radius2"]})/{p["height"]}*90)'
            )
        
        elif node.operation == IROperation.TORUS:
            major = p["major_radius"]
            minor = p["minor_radius"]
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.center({major}, 0).circle({minor}).revolve(360, (0, 0, 0), (0, 1, 0))'
            )
        
        elif node.operation == IROperation.CIRCLE:
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.circle({p["radius"]})'
            )
        
        elif node.operation == IROperation.RECT:
            centered = p.get("centered", True)
            lines.append(
                f'{var} = cq.Workplane("{node.workplane}")'
                f'.rect({p["width"]}, {p["height"]}, centered={centered})'
            )
        
        elif node.operation == IROperation.EXTRUDE:
            # Extrude should operate on a sketch (child node)
            if node.children:
                sketch_var, sketch_lines = self._transpile_node(node.children[0])
                lines.extend(sketch_lines)
                taper = p.get("taper", 0)
                lines.append(f'{var} = {sketch_var}.extrude({p["distance"]}, taper={taper})')
            else:
                lines.append(f'# ERROR: EXTRUDE requires a sketch child')
                lines.append(f'{var} = cq.Workplane("{node.workplane}")')
        
        elif node.operation == IROperation.FILLET:
            edge_selector = p.get("edges", "")
            if edge_selector:
                lines.append(f'# Applied to edges: {edge_selector}')
            lines.append(
                f'# FILLET - apply to parent shape with .edges("{edge_selector}").fillet({p["radius"]})'
            )
            # Fillet modifies parent, return placeholder
            var = f'# fillet({p["radius"]})'
        
        elif node.operation == IROperation.CHAMFER:
            edge_selector = p.get("edges", "")
            lines.append(
                f'# CHAMFER - apply to parent shape with .edges("{edge_selector}").chamfer({p["distance"]})'
            )
            var = f'# chamfer({p["distance"]})'
        
        elif node.operation == IROperation.HOLE:
            face_selector = p.get("face", ">Z")
            depth = p.get("depth")
            if depth:
                lines.append(
                    f'# HOLE - apply with .faces("{face_selector}").workplane().hole({p["diameter"]}, {depth})'
                )
            else:
                lines.append(
                    f'# HOLE - apply with .faces("{face_selector}").workplane().hole({p["diameter"]})'
                )
            var = f'# hole({p["diameter"]})'
        
        elif node.operation == IROperation.COUNTERBORE_HOLE:
            face_selector = p.get("face", ">Z")
            lines.append(
                f'# CBORE HOLE - apply with .faces("{face_selector}").workplane()'
                f'.cboreHole({p["hole_diameter"]}, {p["cbore_diameter"]}, {p["cbore_depth"]})'
            )
            var = f'# cboreHole(...)'
        
        elif node.operation == IROperation.UNION:
            if len(node.children) >= 2:
                child1_var, child1_lines = self._transpile_node(node.children[0])
                child2_var, child2_lines = self._transpile_node(node.children[1])
                lines.extend(child1_lines)
                lines.extend(child2_lines)
                lines.append(f'{var} = {child1_var}.union({child2_var})')
                
                # Handle additional children
                for child in node.children[2:]:
                    child_var, child_lines = self._transpile_node(child)
                    lines.extend(child_lines)
                    lines.append(f'{var} = {var}.union({child_var})')
            elif len(node.children) == 1:
                child_var, child_lines = self._transpile_node(node.children[0])
                lines.extend(child_lines)
                var = child_var
        
        elif node.operation == IROperation.CUT:
            if len(node.children) >= 2:
                child1_var, child1_lines = self._transpile_node(node.children[0])
                child2_var, child2_lines = self._transpile_node(node.children[1])
                lines.extend(child1_lines)
                lines.extend(child2_lines)
                lines.append(f'{var} = {child1_var}.cut({child2_var})')
        
        elif node.operation == IROperation.INTERSECT:
            if len(node.children) >= 2:
                child1_var, child1_lines = self._transpile_node(node.children[0])
                child2_var, child2_lines = self._transpile_node(node.children[1])
                lines.extend(child1_lines)
                lines.extend(child2_lines)
                lines.append(f'{var} = {child1_var}.intersect({child2_var})')
        
        elif node.operation == IROperation.TRANSLATE:
            if node.children:
                child_var, child_lines = self._transpile_node(node.children[0])
                lines.extend(child_lines)
                lines.append(
                    f'{var} = {child_var}.translate(({p["x"]}, {p["y"]}, {p["z"]}))'
                )
        
        elif node.operation == IROperation.ROTATE:
            if node.children:
                child_var, child_lines = self._transpile_node(node.children[0])
                lines.extend(child_lines)
                axis = p.get("axis", "Z")
                lines.append(
                    f'{var} = {child_var}.rotate((0, 0, 0), (0, 0, 1) if "{axis}" == "Z" else (1, 0, 0), {p["angle"]})'
                )
        
        elif node.operation == IROperation.LINEAR_PATTERN:
            lines.append(
                f'# LINEAR PATTERN - apply with .rarray({p["x_spacing"]}, {p["y_spacing"]}, {p["x_count"]}, {p["y_count"]})'
            )
            var = f'# rarray(...)'
        
        elif node.operation == IROperation.POLAR_PATTERN:
            start = p.get("start_angle", 0)
            span = p.get("span_angle", 360)
            lines.append(
                f'# POLAR PATTERN - apply with .polarArray({p["radius"]}, {start}, {span}, {p["count"]})'
            )
            var = f'# polarArray(...)'
        
        else:
            lines.append(f'# Unsupported operation: {node.operation.value}')
            lines.append(f'{var} = cq.Workplane("{node.workplane}")')
        
        lines.append('')
        return var, lines


def create_ir_from_description(
    name: str,
    description: str,
    operations: list[dict[str, Any]],
) -> CADIR:
    """
    Helper function to create an IR from a simple list of operations.
    
    Args:
        name: Name for the model
        description: Description of the model
        operations: List of operation dicts with "operation", "parameters", etc.
        
    Returns:
        CADIR object
    """
    nodes = []
    for op_data in operations:
        node = IRNode(
            operation=IROperation(op_data["operation"]),
            parameters=op_data.get("parameters", {}),
            workplane=op_data.get("workplane", "XY"),
            comment=op_data.get("comment", ""),
            id=op_data.get("id", ""),
        )
        nodes.append(node)
    
    return CADIR(
        name=name,
        description=description,
        root_nodes=nodes,
    )


# Example IR definitions for common shapes
EXAMPLE_IRS: dict[str, CADIR] = {
    "simple_box": CADIR(
        name="Simple Box",
        description="A basic 30x20x10mm box",
        root_nodes=[
            IRNode(
                operation=IROperation.BOX,
                parameters={"length": 30, "width": 20, "height": 10},
                comment="Create main box",
            ),
        ],
    ),
    
    "box_with_hole": CADIR(
        name="Box with Hole",
        description="A 30x20x10mm box with a 5mm center hole",
        root_nodes=[
            IRNode(
                operation=IROperation.BOX,
                parameters={"length": 30, "width": 20, "height": 10},
                comment="Create main box",
            ),
        ],
        metadata={"post_operations": [
            {"operation": "hole", "diameter": 5, "face": ">Z"},
        ]},
    ),
    
    "bracket": CADIR(
        name="Simple Bracket",
        description="An L-shaped bracket with mounting holes",
        root_nodes=[
            IRNode(
                operation=IROperation.UNION,
                parameters={},
                comment="Combine base and wall",
                children=[
                    IRNode(
                        operation=IROperation.BOX,
                        parameters={"length": 60, "width": 40, "height": 5},
                        comment="Base plate",
                    ),
                    IRNode(
                        operation=IROperation.TRANSLATE,
                        parameters={"x": -25, "y": 0, "z": 17.5},
                        children=[
                            IRNode(
                                operation=IROperation.BOX,
                                parameters={"length": 10, "width": 40, "height": 30},
                                comment="Vertical wall",
                            ),
                        ],
                    ),
                ],
            ),
        ],
    ),
}
