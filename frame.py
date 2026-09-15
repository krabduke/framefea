#!/usr/bin/env python3
"""Structural analysis for space frames: deflection, stress, and mode shapes.

Built to answer a question about a drone frame that a slicer cannot: where does
it bend, where does it break, and at what frequency does it ring. That last one
matters more than it sounds. A frame whose first bending mode sits near the
motor order frequency will smear a gyro trace no amount of filtering fixes,
because the airframe itself is the resonator.

Euler-Bernoulli beam elements, twelve degrees of freedom each -- axial,
torsion, and bending in two planes -- assembled into a global system and solved
directly. Modal analysis uses a consistent mass matrix and a generalised
symmetric eigenvalue solve.

Everything here is verified against closed-form solutions where one exists:
cantilever tip deflection, axial extension, angle of twist, and the analytical
natural frequencies of a uniform beam. Those are the tests that matter, because
a stiffness matrix with a sign error produces answers that look entirely
reasonable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from linalg import (
    Matrix, Vector, generalised_eigen, matmul, solve_spd, transpose, zeros,
)

DOF_PER_NODE = 6          # three translations, three rotations
FREEDOMS = ("ux", "uy", "uz", "rx", "ry", "rz")


@dataclass(frozen=True)
class Material:
    name: str
    youngs_modulus: float      # Pa
    poissons_ratio: float
    density: float             # kg/m^3
    yield_strength: float      # Pa

    def __post_init__(self) -> None:
        if self.youngs_modulus <= 0 or self.density <= 0:
            raise ValueError(f"{self.name}: modulus and density must be positive")
        if not -1.0 < self.poissons_ratio < 0.5:
            raise ValueError(f"{self.name}: Poisson's ratio outside the physical range")

    @property
    def shear_modulus(self) -> float:
        return self.youngs_modulus / (2.0 * (1.0 + self.poissons_ratio))


# Values are representative rather than certified. Carbon plate in particular
# is wildly anisotropic and these numbers are for in-plane loading only.
MATERIALS = {
    "cf-plate": Material("cf-plate", 70e9, 0.10, 1550.0, 600e6),
    "aluminium-6061": Material("aluminium-6061", 68.9e9, 0.33, 2700.0, 276e6),
    "steel": Material("steel", 200e9, 0.30, 7850.0, 250e6),
    "petg": Material("petg", 2.0e9, 0.40, 1270.0, 50e6),
    "nylon-cf": Material("nylon-cf", 4.0e9, 0.40, 1200.0, 80e6),
}


@dataclass(frozen=True)
class Section:
    """Cross-section properties.

    area          axial stiffness
    izz, iyy      second moments for bending in each plane
    j             torsion constant (not the polar moment, for non-circular)
    max_y, max_z  extreme fibre distances, for recovering bending stress
    """

    name: str
    area: float
    izz: float
    iyy: float
    j: float
    max_y: float
    max_z: float

    def __post_init__(self) -> None:
        if min(self.area, self.izz, self.iyy, self.j) <= 0:
            raise ValueError(f"{self.name}: every section property must be positive")

    @classmethod
    def rectangle(cls, width: float, height: float, name: str = "") -> Section:
        """Width is along local y, height along local z."""
        long_side, short_side = max(width, height), min(width, height)
        ratio = short_side / long_side
        # Torsion constant for a solid rectangle, standard series approximation.
        beta = (1 / 3) * (1 - 0.630 * ratio + 0.052 * ratio ** 5)
        return cls(
            name or f"rect {width * 1000:.1f}x{height * 1000:.1f}mm",
            area=width * height,
            izz=width * height ** 3 / 12,
            iyy=height * width ** 3 / 12,
            j=beta * long_side * short_side ** 3,
            max_y=width / 2,
            max_z=height / 2,
        )

    @classmethod
    def tube(cls, outer_diameter: float, wall: float, name: str = "") -> Section:
        ro = outer_diameter / 2
        ri = max(ro - wall, 0.0)
        area = math.pi * (ro ** 2 - ri ** 2)
        second_moment = math.pi * (ro ** 4 - ri ** 4) / 4
        return cls(name or f"tube {outer_diameter * 1000:.1f}mm",
                   area=area, izz=second_moment, iyy=second_moment,
                   j=2 * second_moment, max_y=ro, max_z=ro)

    @classmethod
    def circle(cls, diameter: float, name: str = "") -> Section:
        return cls.tube(diameter, diameter / 2, name or f"rod {diameter * 1000:.1f}mm")


@dataclass
class Node:
    id: str
    x: float
    y: float
    z: float
    index: int = -1

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


@dataclass
class Element:
    id: str
    start: Node
    end: Node
    material: Material
    section: Section
    roll: float = 0.0        # rotation of the section about the element axis

    @property
    def length(self) -> float:
        return math.dist(self.start.position, self.end.position)

    def axes(self) -> tuple[Vector, Vector, Vector]:
        """Local axis triad in global coordinates.

        Local x runs start to end. The other two come from a reference
        direction, switched when the element is near-vertical because the usual
        reference becomes degenerate there -- the classic way a frame solver
        produces nonsense for one member out of forty.
        """
        length = self.length
        if length <= 0:
            raise ValueError(f"element {self.id}: zero length")

        ex = [(self.end.x - self.start.x) / length,
              (self.end.y - self.start.y) / length,
              (self.end.z - self.start.z) / length]

        reference = [0.0, 1.0, 0.0] if abs(ex[2]) > 0.999 else [0.0, 0.0, 1.0]

        ey = _cross(reference, ex)
        norm = math.sqrt(sum(c * c for c in ey))
        ey = [c / norm for c in ey]
        ez = _cross(ex, ey)

        if self.roll:
            c, s = math.cos(self.roll), math.sin(self.roll)
            ey, ez = ([c * ey[i] + s * ez[i] for i in range(3)],
                      [-s * ey[i] + c * ez[i] for i in range(3)])
        return ex, ey, ez

    def transformation(self) -> Matrix:
        """12x12 block-diagonal rotation from global to local coordinates."""
        ex, ey, ez = self.axes()
        rotation = [ex, ey, ez]
        t = zeros(12, 12)
        for block in range(4):
            for i in range(3):
                for j in range(3):
                    t[block * 3 + i][block * 3 + j] = rotation[i][j]
        return t

    def local_stiffness(self) -> Matrix:
        """Standard 12x12 Euler-Bernoulli frame element.

        Ordering is [ux uy uz rx ry rz] at the start node then the end node.
        The sign pattern on the iyy terms is opposite to the izz terms, because
        a positive rotation about local y moves a point in the negative z
        direction. Getting that backwards leaves a symmetric matrix that still
        solves and gives wrong deflections in one plane only.
        """
        e = self.material.youngs_modulus
        g = self.material.shear_modulus
        s = self.section
        length = self.length
        l2, l3 = length ** 2, length ** 3

        k = zeros(12, 12)

        # Axial
        axial = e * s.area / length
        k[0][0] = k[6][6] = axial
        k[0][6] = k[6][0] = -axial

        # Torsion
        torsion = g * s.j / length
        k[3][3] = k[9][9] = torsion
        k[3][9] = k[9][3] = -torsion

        # Bending in the local x-y plane: couples uy with rz
        a = 12 * e * s.izz / l3
        b = 6 * e * s.izz / l2
        c = 4 * e * s.izz / length
        d = 2 * e * s.izz / length
        for i, j, value in (
            (1, 1, a), (1, 5, b), (1, 7, -a), (1, 11, b),
            (5, 5, c), (5, 7, -b), (5, 11, d),
            (7, 7, a), (7, 11, -b),
            (11, 11, c),
        ):
            k[i][j] = k[j][i] = value

        # Bending in the local x-z plane: couples uz with ry, signs reversed
        a = 12 * e * s.iyy / l3
        b = 6 * e * s.iyy / l2
        c = 4 * e * s.iyy / length
        d = 2 * e * s.iyy / length
        for i, j, value in (
            (2, 2, a), (2, 4, -b), (2, 8, -a), (2, 10, -b),
            (4, 4, c), (4, 8, b), (4, 10, d),
            (8, 8, a), (8, 10, b),
            (10, 10, c),
        ):
            k[i][j] = k[j][i] = value

        return k

    def local_mass(self) -> Matrix:
        """Consistent mass matrix.

        Consistent rather than lumped because a lumped matrix carries no
        rotational inertia and pushes every bending frequency high, which is
        the wrong direction to be wrong in when the question is whether a mode
        sits near motor frequency.
        """
        rho = self.material.density
        s = self.section
        length = self.length
        m = zeros(12, 12)

        total = rho * s.area * length

        # Axial and torsional
        for i, j in ((0, 6), (3, 9)):
            factor = total / 6 if i == 0 else rho * s.j * length / 6
            m[i][i] = m[i + 6][i + 6] = 2 * factor
            m[i][j] = m[j][i] = factor

        base = total / 420
        l2 = length ** 2

        # Bending, x-y plane: uy and rz
        for i, j, value in (
            (1, 1, 156), (1, 5, 22 * length), (1, 7, 54), (1, 11, -13 * length),
            (5, 5, 4 * l2), (5, 7, 13 * length), (5, 11, -3 * l2),
            (7, 7, 156), (7, 11, -22 * length),
            (11, 11, 4 * l2),
        ):
            m[i][j] = m[j][i] = base * value

        # Bending, x-z plane: uz and ry, coupling signs reversed to match
        # the stiffness convention above
        for i, j, value in (
            (2, 2, 156), (2, 4, -22 * length), (2, 8, 54), (2, 10, 13 * length),
            (4, 4, 4 * l2), (4, 8, -13 * length), (4, 10, -3 * l2),
            (8, 8, 156), (8, 10, 22 * length),
            (10, 10, 4 * l2),
        ):
            m[i][j] = m[j][i] = base * value

        return m

    def global_stiffness(self) -> Matrix:
        t = self.transformation()
        return matmul(matmul(transpose(t), self.local_stiffness()), t)

    def global_mass(self) -> Matrix:
        t = self.transformation()
        return matmul(matmul(transpose(t), self.local_mass()), t)


def _cross(a: Vector, b: Vector) -> Vector:
    return [a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


@dataclass
class ElementForces:
    """Internal forces in local coordinates, at both ends."""

    element: Element
    axial: float
    shear_y: float
    shear_z: float
    torsion: float
    moment_y_start: float
    moment_z_start: float
    moment_y_end: float
    moment_z_end: float

    @property
    def max_bending_moment_y(self) -> float:
        return max(abs(self.moment_y_start), abs(self.moment_y_end))

    @property
    def max_bending_moment_z(self) -> float:
        return max(abs(self.moment_z_start), abs(self.moment_z_end))

    def max_stress(self) -> float:
        """Peak normal stress: axial plus bending about both axes.

        Combining the two bending peaks assumes they occur at the same corner
        of the section. They may not, so this is an upper bound rather than the
        exact value -- conservative, which is the correct direction for a
        screening tool.
        """
        section = self.element.section
        axial = abs(self.axial) / section.area
        bending_y = self.max_bending_moment_y * section.max_z / section.iyy
        bending_z = self.max_bending_moment_z * section.max_y / section.izz
        return axial + bending_y + bending_z

    def safety_factor(self) -> float:
        stress = self.max_stress()
        if stress <= 0:
            return float("inf")
        return self.element.material.yield_strength / stress

    @property
    def is_compression(self) -> bool:
        return self.axial < 0

    def euler_buckling_load(self, effective_length_factor: float = 1.0) -> float:
        """Euler critical load for this member: pi^2 E I / (K L)^2.

        The weaker axis is used, because a strut buckles about the axis it is
        least able to resist, and using the strong axis would overstate the
        load it can carry. `K` is the effective length factor for the end
        conditions -- 1.0 pinned, 0.5 fixed-fixed, 2.0 cantilever.
        """
        section = self.element.section
        material = self.element.material
        length = self.element.length
        if length <= 0:
            return float("inf")
        i_min = min(section.iyy, section.izz)
        return (math.pi ** 2 * material.youngs_modulus * i_min
                / (effective_length_factor * length) ** 2)

    def buckling_utilisation(self, effective_length_factor: float = 1.0) -> float:
        """Compressive force as a fraction of the Euler load. Zero in tension.

        A per-member check: it assumes the joints hold the member's ends and
        that the surrounding structure is stiff enough to ignore. That is not a
        global buckling analysis -- there is no geometric stiffness here -- but
        it is the right screen, and it costs nothing after a solve has already
        produced the axial forces.
        """
        if not self.is_compression:
            return 0.0
        critical = self.euler_buckling_load(effective_length_factor)
        return abs(self.axial) / critical if critical > 0 else float("inf")


@dataclass
class Result:
    displacements: dict[str, dict[str, float]]
    forces: dict[str, ElementForces]
    reactions: dict[str, dict[str, float]]

    def max_displacement(self) -> tuple[str, float]:
        worst_node, worst = "", 0.0
        for node_id, dofs in self.displacements.items():
            magnitude = math.sqrt(dofs["ux"] ** 2 + dofs["uy"] ** 2 + dofs["uz"] ** 2)
            if magnitude > worst:
                worst_node, worst = node_id, magnitude
        return worst_node, worst

    def min_safety_factor(self) -> tuple[str, float]:
        worst_element, worst = "", float("inf")
        for element_id, force in self.forces.items():
            factor = force.safety_factor()
            if factor < worst:
                worst_element, worst = element_id, factor
        return worst_element, worst

    def max_buckling_utilisation(self) -> tuple[str, float]:
        """The member closest to buckling, and how close. Only struts count."""
        worst_element, worst = "", 0.0
        for element_id, force in self.forces.items():
            utilisation = force.buckling_utilisation()
            if utilisation > worst:
                worst_element, worst = element_id, utilisation
        return worst_element, worst


@dataclass
class Mode:
    frequency_hz: float
    shape: dict[str, dict[str, float]]

    def dominant_nodes(self, count: int = 3) -> list[tuple[str, float]]:
        magnitudes = [
            (node, math.sqrt(d["ux"] ** 2 + d["uy"] ** 2 + d["uz"] ** 2))
            for node, d in self.shape.items()
        ]
        return sorted(magnitudes, key=lambda pair: -pair[1])[:count]


class Frame:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.elements: dict[str, Element] = {}
        self.supports: dict[str, set[str]] = {}
        self.loads: dict[str, dict[str, float]] = {}

    # ---- building
    def add_node(self, node_id: str, x: float, y: float, z: float = 0.0) -> Node:
        if node_id in self.nodes:
            raise ValueError(f"node {node_id!r} already exists")
        node = Node(node_id, x, y, z, index=len(self.nodes))
        self.nodes[node_id] = node
        return node

    def add_element(self, element_id: str, start: str, end: str,
                    material: Material | str, section: Section,
                    roll: float = 0.0) -> Element:
        if element_id in self.elements:
            raise ValueError(f"element {element_id!r} already exists")
        for node_id in (start, end):
            if node_id not in self.nodes:
                raise ValueError(f"element {element_id!r} refers to unknown node {node_id!r}")
        if start == end:
            raise ValueError(f"element {element_id!r} starts and ends at the same node")
        if isinstance(material, str):
            material = MATERIALS[material]

        element = Element(element_id, self.nodes[start], self.nodes[end],
                          material, section, roll)
        self.elements[element_id] = element
        return element

    def fix(self, node_id: str, freedoms: str = "all") -> None:
        """Restrain degrees of freedom. 'all' is fully clamped."""
        if node_id not in self.nodes:
            raise ValueError(f"unknown node {node_id!r}")
        restrained = set(FREEDOMS) if freedoms == "all" else set(freedoms.split())
        unknown = restrained - set(FREEDOMS)
        if unknown:
            raise ValueError(f"unknown freedoms {sorted(unknown)}")
        self.supports.setdefault(node_id, set()).update(restrained)

    def pin(self, node_id: str) -> None:
        """Translation restrained, rotation free."""
        self.fix(node_id, "ux uy uz")

    def load(self, node_id: str, **components: float) -> None:
        if node_id not in self.nodes:
            raise ValueError(f"unknown node {node_id!r}")
        unknown = set(components) - set(FREEDOMS)
        if unknown:
            raise ValueError(f"unknown load components {sorted(unknown)}")
        entry = self.loads.setdefault(node_id, {})
        for key, value in components.items():
            entry[key] = entry.get(key, 0.0) + value

    # ---- assembly
    @property
    def dof_count(self) -> int:
        return len(self.nodes) * DOF_PER_NODE

    def _dof_index(self, node: Node, freedom: str) -> int:
        return node.index * DOF_PER_NODE + FREEDOMS.index(freedom)

    def _element_dofs(self, element: Element) -> list[int]:
        return ([element.start.index * DOF_PER_NODE + i for i in range(6)]
                + [element.end.index * DOF_PER_NODE + i for i in range(6)])

    def assemble(self, matrix_of: str = "stiffness") -> Matrix:
        size = self.dof_count
        total = zeros(size, size)
        for element in self.elements.values():
            local = (element.global_stiffness() if matrix_of == "stiffness"
                     else element.global_mass())
            dofs = self._element_dofs(element)
            for i, gi in enumerate(dofs):
                for j, gj in enumerate(dofs):
                    total[gi][gj] += local[i][j]
        return total

    def restrained_dofs(self) -> set[int]:
        restrained = set()
        for node_id, freedoms in self.supports.items():
            node = self.nodes[node_id]
            for freedom in freedoms:
                restrained.add(self._dof_index(node, freedom))
        return restrained

    def free_dofs(self) -> list[int]:
        restrained = self.restrained_dofs()
        return [i for i in range(self.dof_count) if i not in restrained]

    def load_vector(self) -> Vector:
        vector = [0.0] * self.dof_count
        for node_id, components in self.loads.items():
            node = self.nodes[node_id]
            for freedom, value in components.items():
                vector[self._dof_index(node, freedom)] += value
        return vector

    # ---- solving
    def solve(self) -> Result:
        if not self.elements:
            raise ValueError("frame has no elements")
        if not self.supports:
            raise ValueError(
                "frame has no supports: an unrestrained structure has six "
                "rigid-body modes and no unique solution"
            )

        stiffness = self.assemble("stiffness")
        free = self.free_dofs()
        if not free:
            raise ValueError("every degree of freedom is restrained")

        reduced = [[stiffness[i][j] for j in free] for i in free]
        reduced_load = [self.load_vector()[i] for i in free]
        reduced_solution = solve_spd(reduced, reduced_load)

        displacement = [0.0] * self.dof_count
        for position, dof in enumerate(free):
            displacement[dof] = reduced_solution[position]

        displacements = {
            node_id: {f: displacement[self._dof_index(node, f)] for f in FREEDOMS}
            for node_id, node in self.nodes.items()
        }

        forces = {eid: self._element_forces(element, displacement)
                  for eid, element in self.elements.items()}

        # Reactions come from the full system: K u - f, which is zero at every
        # free degree of freedom and the support reaction at every restrained
        # one. Recovering them this way also checks the solve -- if the free
        # rows are not zero, something is wrong.
        residual = [sum(stiffness[i][j] * displacement[j] for j in range(self.dof_count))
                    - self.load_vector()[i] for i in range(self.dof_count)]
        reactions = {}
        for node_id, freedoms in self.supports.items():
            node = self.nodes[node_id]
            reactions[node_id] = {f: residual[self._dof_index(node, f)]
                                  for f in sorted(freedoms)}

        return Result(displacements, forces, reactions)

    def _element_forces(self, element: Element, displacement: Vector) -> ElementForces:
        dofs = self._element_dofs(element)
        global_displacement = [displacement[d] for d in dofs]
        t = element.transformation()
        local_displacement = [sum(t[i][j] * global_displacement[j] for j in range(12))
                              for i in range(12)]
        k = element.local_stiffness()
        f = [sum(k[i][j] * local_displacement[j] for j in range(12)) for i in range(12)]

        return ElementForces(
            element=element,
            axial=f[6],
            shear_y=f[7],
            shear_z=f[8],
            torsion=f[9],
            moment_y_start=f[4],
            moment_z_start=f[5],
            moment_y_end=f[10],
            moment_z_end=f[11],
        )

    def modes(self, count: int = 6) -> list[Mode]:
        """Natural frequencies and mode shapes of the restrained structure."""
        if not self.elements:
            raise ValueError("frame has no elements")

        stiffness = self.assemble("stiffness")
        mass = self.assemble("mass")
        free = self.free_dofs()
        if len(free) < 2:
            raise ValueError("too few free degrees of freedom for modal analysis")

        reduced_k = [[stiffness[i][j] for j in free] for i in free]
        reduced_m = [[mass[i][j] for j in free] for i in free]

        eigenvalues, eigenvectors = generalised_eigen(reduced_k, reduced_m)

        modes: list[Mode] = []
        for index, value in enumerate(eigenvalues):
            if len(modes) >= count:
                break
            # Rigid-body and numerical-noise modes sit at or below zero.
            if value <= 1e-6:
                continue
            frequency = math.sqrt(value) / (2 * math.pi)

            shape_vector = [0.0] * self.dof_count
            for position, dof in enumerate(free):
                shape_vector[dof] = eigenvectors[position][index]

            peak = max((abs(v) for v in shape_vector), default=1.0) or 1.0
            shape = {
                node_id: {f: shape_vector[self._dof_index(node, f)] / peak
                          for f in FREEDOMS}
                for node_id, node in self.nodes.items()
            }
            modes.append(Mode(frequency, shape))

        return modes

    def describe(self) -> str:
        return (f"  {len(self.nodes)} nodes, {len(self.elements)} elements, "
                f"{self.dof_count} degrees of freedom, "
                f"{len(self.restrained_dofs())} restrained")
