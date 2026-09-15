"""Tests for the frame solver.

A stiffness matrix with a sign error still solves, still produces a symmetric
system, and still returns numbers that look like deflections. So the tests are
built around answers that are known exactly -- closed-form beam solutions --
and around invariants that must hold whatever the geometry: symmetry,
equilibrium, and independence from how the structure is oriented in space.
"""
import math

import pytest

from frame import (
    FREEDOMS, MATERIALS, Element, Frame, Material, Section,
)
from linalg import (
    NotPositiveDefinite, cholesky, generalised_eigen, identity, jacobi_eigen,
    matmul, matvec, solve_spd, transpose,
)

ALU = MATERIALS["aluminium-6061"]
STEEL = MATERIALS["steel"]


def cantilever(length=0.5, elements=1, section=None, material=ALU, axis="x"):
    """A clamped beam along a chosen global axis."""
    section = section or Section.rectangle(0.02, 0.01)
    frame = Frame()
    for i in range(elements + 1):
        distance = length * i / elements
        coords = {"x": (distance, 0, 0), "y": (0, distance, 0), "z": (0, 0, distance)}[axis]
        frame.add_node(f"n{i}", *coords)
    for i in range(elements):
        frame.add_element(f"e{i}", f"n{i}", f"n{i + 1}", material, section)
    frame.fix("n0")
    return frame, section, material


# ============================================================ linear algebra

def test_cholesky_reconstructs_the_matrix():
    a = [[4.0, 2.0, 1.0], [2.0, 5.0, 3.0], [1.0, 3.0, 6.0]]
    lower = cholesky(a)
    rebuilt = matmul(lower, transpose(lower))
    for i in range(3):
        for j in range(3):
            assert rebuilt[i][j] == pytest.approx(a[i][j])


def test_cholesky_rejects_a_singular_matrix():
    with pytest.raises(NotPositiveDefinite, match="rigid-body"):
        cholesky([[1.0, 1.0], [1.0, 1.0]])


def test_cholesky_rejects_an_indefinite_matrix():
    with pytest.raises(NotPositiveDefinite):
        cholesky([[1.0, 2.0], [2.0, 1.0]])


def test_solve_spd_satisfies_the_system():
    a = [[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]
    b = [1.0, 2.0, 3.0]
    x = solve_spd(a, b)
    for got, want in zip(matvec(a, x), b):
        assert got == pytest.approx(want)


def test_jacobi_finds_known_eigenvalues():
    values, _ = jacobi_eigen([[2.0, 1.0], [1.0, 2.0]])
    assert values == pytest.approx([1.0, 3.0])


def test_jacobi_eigenvectors_satisfy_the_definition():
    a = [[6.0, 2.0, 1.0], [2.0, 5.0, 1.0], [1.0, 1.0, 4.0]]
    values, vectors = jacobi_eigen(a)
    for k, value in enumerate(values):
        v = [vectors[row][k] for row in range(3)]
        left = matvec(a, v)
        for i in range(3):
            assert left[i] == pytest.approx(value * v[i], abs=1e-9)


def test_jacobi_returns_ascending_eigenvalues():
    values, _ = jacobi_eigen([[5.0, 1.0, 0.0], [1.0, 2.0, 0.0], [0.0, 0.0, 9.0]])
    assert values == sorted(values)


def test_generalised_eigen_reduces_to_standard_with_identity_mass():
    a = [[4.0, 1.0], [1.0, 3.0]]
    plain, _ = jacobi_eigen(a)
    general, _ = generalised_eigen(a, identity(2))
    assert general == pytest.approx(plain)


def test_generalised_eigen_satisfies_k_phi_equals_lambda_m_phi():
    k = [[6.0, 2.0], [2.0, 4.0]]
    m = [[2.0, 0.5], [0.5, 1.0]]
    values, vectors = generalised_eigen(k, m)
    for index, value in enumerate(values):
        phi = [vectors[row][index] for row in range(2)]
        left, right = matvec(k, phi), matvec(m, phi)
        for i in range(2):
            assert left[i] == pytest.approx(value * right[i], abs=1e-9)


# ================================================================== sections

def test_rectangle_second_moments():
    section = Section.rectangle(0.02, 0.01)
    assert section.area == pytest.approx(0.0002)
    assert section.izz == pytest.approx(0.02 * 0.01 ** 3 / 12)
    assert section.iyy == pytest.approx(0.01 * 0.02 ** 3 / 12)


def test_tube_second_moment_matches_the_formula():
    section = Section.tube(0.010, 0.001)
    ro, ri = 0.005, 0.004
    assert section.izz == pytest.approx(math.pi * (ro ** 4 - ri ** 4) / 4)


def test_solid_circle_polar_moment_is_twice_the_second_moment():
    section = Section.circle(0.010)
    assert section.j == pytest.approx(2 * section.izz)


def test_negative_section_rejected():
    with pytest.raises(ValueError, match="positive"):
        Section("bad", area=-1, izz=1, iyy=1, j=1, max_y=1, max_z=1)


def test_material_validation():
    with pytest.raises(ValueError, match="positive"):
        Material("bad", -1, 0.3, 1000, 1e6)
    with pytest.raises(ValueError, match="Poisson"):
        Material("bad", 1e9, 0.6, 1000, 1e6)


def test_shear_modulus_relation():
    assert ALU.shear_modulus == pytest.approx(
        ALU.youngs_modulus / (2 * (1 + ALU.poissons_ratio)))


# ============================================================ element matrices

def test_stiffness_is_symmetric():
    frame, section, _ = cantilever()
    k = frame.elements["e0"].local_stiffness()
    for i in range(12):
        for j in range(12):
            assert k[i][j] == pytest.approx(k[j][i])


def test_mass_is_symmetric():
    frame, _, _ = cantilever()
    m = frame.elements["e0"].local_mass()
    for i in range(12):
        for j in range(12):
            assert m[i][j] == pytest.approx(m[j][i])


def test_rigid_translation_stores_no_energy():
    """Moving the whole element without deforming it must produce zero force.

    A stiffness matrix that fails this is not a stiffness matrix, and the
    failure is invisible in a deflection plot.
    """
    frame, _, _ = cantilever()
    k = frame.elements["e0"].local_stiffness()
    for direction in range(3):
        motion = [0.0] * 12
        motion[direction] = 1.0
        motion[direction + 6] = 1.0
        forces = [sum(k[i][j] * motion[j] for j in range(12)) for i in range(12)]
        assert max(abs(f) for f in forces) < 1e-6


def test_rigid_rotation_stores_no_energy():
    frame, _, _ = cantilever(length=1.0)
    element = frame.elements["e0"]
    k = element.local_stiffness()
    length = element.length
    # Small rotation about local z: uy varies linearly, rz constant.
    motion = [0.0] * 12
    motion[5] = motion[11] = 1.0
    motion[7] = length
    forces = [sum(k[i][j] * motion[j] for j in range(12)) for i in range(12)]
    assert max(abs(f) for f in forces) < 1e-6


def test_mass_matrix_total_equals_the_physical_mass():
    """Summing the translational entries must recover rho * A * L."""
    frame, section, material = cantilever(length=0.4)
    element = frame.elements["e0"]
    m = element.local_mass()
    for direction in range(3):
        dofs = [direction, direction + 6]
        total = sum(m[i][j] for i in dofs for j in dofs)
        assert total == pytest.approx(
            material.density * section.area * element.length)


def test_transformation_is_orthogonal():
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    frame.add_node("b", 0.3, 0.4, 0.5)
    frame.add_element("e", "a", "b", ALU, Section.rectangle(0.02, 0.01))
    t = frame.elements["e"].transformation()
    product = matmul(t, transpose(t))
    for i in range(12):
        for j in range(12):
            assert product[i][j] == pytest.approx(1.0 if i == j else 0.0, abs=1e-12)


def test_local_axes_are_a_right_handed_triad():
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    frame.add_node("b", 1.0, 2.0, 3.0)
    frame.add_element("e", "a", "b", ALU, Section.rectangle(0.02, 0.01))
    ex, ey, ez = frame.elements["e"].axes()
    for axis in (ex, ey, ez):
        assert math.sqrt(sum(c * c for c in axis)) == pytest.approx(1.0)
    assert sum(a * b for a, b in zip(ex, ey)) == pytest.approx(0.0, abs=1e-12)
    assert sum(a * b for a, b in zip(ey, ez)) == pytest.approx(0.0, abs=1e-12)
    cross = [ex[1] * ey[2] - ex[2] * ey[1],
             ex[2] * ey[0] - ex[0] * ey[2],
             ex[0] * ey[1] - ex[1] * ey[0]]
    for got, want in zip(cross, ez):
        assert got == pytest.approx(want, abs=1e-12)


def test_vertical_element_does_not_degenerate():
    """The reference direction has to switch for a near-vertical member, or the
    cross product collapses. This is the classic one-member-in-forty bug."""
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    frame.add_node("b", 0, 0, 1.0)
    frame.add_element("e", "a", "b", ALU, Section.rectangle(0.02, 0.01))
    ex, ey, ez = frame.elements["e"].axes()
    assert all(math.isfinite(c) for axis in (ex, ey, ez) for c in axis)
    assert math.sqrt(sum(c * c for c in ey)) == pytest.approx(1.0)


# ======================================================== closed-form statics

def test_cantilever_tip_deflection_under_point_load():
    """delta = P L^3 / (3 E I). Cubic shape functions represent this exactly,
    so a single element must match to machine precision, not approximately."""
    length, load = 0.5, 100.0
    frame, section, material = cantilever(length=length)
    frame.load("n1", uy=-load)
    result = frame.solve()

    expected = -load * length ** 3 / (3 * material.youngs_modulus * section.izz)
    assert result.displacements["n1"]["uy"] == pytest.approx(expected, rel=1e-12)


def test_cantilever_tip_rotation_under_point_load():
    """theta = P L^2 / (2 E I)."""
    length, load = 0.5, 100.0
    frame, section, material = cantilever(length=length)
    frame.load("n1", uy=-load)
    result = frame.solve()

    expected = -load * length ** 2 / (2 * material.youngs_modulus * section.izz)
    assert result.displacements["n1"]["rz"] == pytest.approx(expected, rel=1e-12)


def test_cantilever_deflection_under_end_moment():
    """delta = M L^2 / (2 E I)."""
    length, moment = 0.5, 20.0
    frame, section, material = cantilever(length=length)
    frame.load("n1", rz=moment)
    result = frame.solve()

    expected = moment * length ** 2 / (2 * material.youngs_modulus * section.izz)
    assert result.displacements["n1"]["uy"] == pytest.approx(expected, rel=1e-12)


def test_axial_extension():
    """delta = P L / (A E)."""
    length, load = 0.5, 5000.0
    frame, section, material = cantilever(length=length)
    frame.load("n1", ux=load)
    result = frame.solve()

    expected = load * length / (section.area * material.youngs_modulus)
    assert result.displacements["n1"]["ux"] == pytest.approx(expected, rel=1e-12)


def test_angle_of_twist():
    """theta = T L / (G J)."""
    length, torque = 0.5, 10.0
    frame, section, material = cantilever(length=length)
    frame.load("n1", rx=torque)
    result = frame.solve()

    expected = torque * length / (material.shear_modulus * section.j)
    assert result.displacements["n1"]["rx"] == pytest.approx(expected, rel=1e-12)


def test_bending_in_the_strong_axis_is_stiffer():
    """A 20x10 section must be stiffer edge-on than flat, by exactly the ratio
    of the second moments. Catches the two bending planes being swapped."""
    length, load = 0.5, 100.0
    section = Section.rectangle(0.02, 0.01)

    weak, _, _ = cantilever(length=length, section=section)
    weak.load("n1", uy=-load)
    weak_deflection = abs(weak.solve().displacements["n1"]["uy"])

    strong, _, _ = cantilever(length=length, section=section)
    strong.load("n1", uz=-load)
    strong_deflection = abs(strong.solve().displacements["n1"]["uz"])

    assert weak_deflection / strong_deflection == pytest.approx(
        section.iyy / section.izz, rel=1e-9)


def test_simply_supported_centre_deflection():
    """delta = P L^3 / (48 E I)."""
    length, load = 1.0, 200.0
    section = Section.rectangle(0.02, 0.01)
    frame = Frame()
    for i, x in enumerate((0.0, length / 2, length)):
        frame.add_node(f"n{i}", x, 0, 0)
    frame.add_element("e0", "n0", "n1", ALU, section)
    frame.add_element("e1", "n1", "n2", ALU, section)
    frame.fix("n0", "ux uy uz rx")
    frame.fix("n2", "uy uz rx")
    frame.load("n1", uy=-load)

    result = frame.solve()
    expected = -load * length ** 3 / (48 * ALU.youngs_modulus * section.izz)
    assert result.displacements["n1"]["uy"] == pytest.approx(expected, rel=1e-12)


def test_deflection_scales_linearly_with_load():
    frame, _, _ = cantilever()
    frame.load("n1", uy=-100.0)
    single = abs(frame.solve().displacements["n1"]["uy"])

    frame2, _, _ = cantilever()
    frame2.load("n1", uy=-300.0)
    triple = abs(frame2.solve().displacements["n1"]["uy"])

    assert triple == pytest.approx(3 * single, rel=1e-12)


def test_stiffer_material_deflects_less_in_proportion():
    frame_a, _, _ = cantilever(material=ALU)
    frame_a.load("n1", uy=-100.0)
    frame_b, _, _ = cantilever(material=STEEL)
    frame_b.load("n1", uy=-100.0)

    ratio = (abs(frame_a.solve().displacements["n1"]["uy"])
             / abs(frame_b.solve().displacements["n1"]["uy"]))
    assert ratio == pytest.approx(
        STEEL.youngs_modulus / ALU.youngs_modulus, rel=1e-9)


# =========================================================== frame invariants

@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_result_is_independent_of_orientation(axis):
    """The same beam pointing along three different global axes must deflect by
    the same amount under an equivalent load.

    The load is applied along the element's own local y axis, resolved into
    global components -- which is the only orientation-independent way to say
    "bend it about zz". Hardcoding a global direction per orientation is what
    my first version did, and it failed because local y points somewhere
    different in each case.
    """
    length, load = 0.5, 100.0
    frame, section, material = cantilever(length=length, axis=axis)

    _, local_y, _ = frame.elements["e0"].axes()
    frame.load("n1", ux=-load * local_y[0], uy=-load * local_y[1],
               uz=-load * local_y[2])
    result = frame.solve()

    magnitude = math.sqrt(sum(result.displacements["n1"][f] ** 2
                              for f in ("ux", "uy", "uz")))
    expected = load * length ** 3 / (3 * material.youngs_modulus * section.izz)
    assert magnitude == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_the_two_bending_planes_stay_distinct_in_every_orientation(axis):
    """Loading along local z must give the stiffer answer, whatever direction
    the beam points in global space."""
    length, load = 0.5, 100.0
    frame, section, material = cantilever(length=length, axis=axis)

    _, _, local_z = frame.elements["e0"].axes()
    frame.load("n1", ux=-load * local_z[0], uy=-load * local_z[1],
               uz=-load * local_z[2])
    magnitude = math.sqrt(sum(frame.solve().displacements["n1"][f] ** 2
                              for f in ("ux", "uy", "uz")))
    expected = load * length ** 3 / (3 * material.youngs_modulus * section.iyy)
    assert magnitude == pytest.approx(expected, rel=1e-9)


def test_reactions_balance_the_applied_load():
    frame, _, _ = cantilever()
    frame.load("n1", ux=30.0, uy=-100.0, uz=45.0)
    result = frame.solve()

    reactions = result.reactions["n0"]
    assert reactions["ux"] == pytest.approx(-30.0, abs=1e-6)
    assert reactions["uy"] == pytest.approx(100.0, abs=1e-6)
    assert reactions["uz"] == pytest.approx(-45.0, abs=1e-6)


def test_reaction_moment_balances_the_applied_moment():
    length, load = 0.5, 100.0
    frame, _, _ = cantilever(length=length)
    frame.load("n1", uy=-load)
    result = frame.solve()
    # Moment at the root is P * L.
    assert result.reactions["n0"]["rz"] == pytest.approx(load * length, abs=1e-6)


def test_refining_the_mesh_does_not_change_a_static_answer():
    """Cubic elements represent the exact solution, so refinement must change
    nothing. If it does, assembly is wrong."""
    load = 100.0
    results = []
    for count in (1, 2, 4, 8):
        frame, _, _ = cantilever(elements=count)
        frame.load(f"n{count}", uy=-load)
        results.append(frame.solve().displacements[f"n{count}"]["uy"])
    for value in results[1:]:
        assert value == pytest.approx(results[0], rel=1e-9)


def test_global_stiffness_is_symmetric():
    frame, _, _ = cantilever(elements=4)
    k = frame.assemble("stiffness")
    n = frame.dof_count
    for i in range(n):
        for j in range(n):
            assert k[i][j] == pytest.approx(k[j][i], rel=1e-9)


# ================================================================== stresses

def test_bending_stress_matches_the_beam_formula():
    """sigma = M c / I at the root of a cantilever."""
    length, load = 0.5, 100.0
    frame, section, _ = cantilever(length=length)
    frame.load("n1", uy=-load)
    result = frame.solve()

    forces = result.forces["e0"]
    expected_moment = load * length
    assert forces.max_bending_moment_z == pytest.approx(expected_moment, rel=1e-9)

    expected_stress = expected_moment * section.max_y / section.izz
    assert forces.max_stress() == pytest.approx(expected_stress, rel=1e-9)


def test_axial_stress_matches_load_over_area():
    load = 5000.0
    frame, section, _ = cantilever()
    frame.load("n1", ux=load)
    result = frame.solve()
    assert result.forces["e0"].max_stress() == pytest.approx(
        load / section.area, rel=1e-9)


def test_safety_factor_is_yield_over_stress():
    frame, section, material = cantilever()
    frame.load("n1", ux=5000.0)
    forces = frame.solve().forces["e0"]
    assert forces.safety_factor() == pytest.approx(
        material.yield_strength / forces.max_stress(), rel=1e-9)


def test_unloaded_element_carries_no_stress():
    """The outboard half of the beam translates and rotates rigidly, so it
    holds no internal force.

    Compared relatively, not against an absolute tolerance in pascals: stresses
    here run to tens of megapascals, so "close to zero" has to be measured
    against the loaded element rather than against 1e-9 Pa.
    """
    frame, _, _ = cantilever(elements=2)
    frame.load("n1", uy=-10.0)      # load the middle node only
    result = frame.solve()

    loaded = result.forces["e0"].max_stress()
    unloaded = result.forces["e1"].max_stress()
    assert loaded > 1e6
    assert unloaded / loaded < 1e-12
    assert result.forces["e1"].safety_factor() > 1e12


# ==================================================== closed-form modal

def _uniform_beam(elements, length=0.5, support="cantilever"):
    section = Section.rectangle(0.02, 0.01)
    frame = Frame()
    for i in range(elements + 1):
        frame.add_node(f"n{i}", length * i / elements, 0, 0)
    for i in range(elements):
        frame.add_element(f"e{i}", f"n{i}", f"n{i + 1}", ALU, section)
    if support == "cantilever":
        frame.fix("n0")
    else:
        frame.fix("n0", "ux uy uz rx")
        frame.fix(f"n{elements}", "uy uz rx")
    return frame, section


def _analytical_frequency(beta_l, section, length, material=ALU):
    inertia = min(section.izz, section.iyy)
    return (beta_l ** 2 / (2 * math.pi)) * math.sqrt(
        material.youngs_modulus * inertia / (material.density * section.area * length ** 4))


def test_cantilever_first_mode_matches_theory():
    """beta L = 1.8751 for the first mode of a clamped-free beam."""
    length = 0.5
    frame, section = _uniform_beam(16, length)
    computed = frame.modes(count=4)[0].frequency_hz
    expected = _analytical_frequency(1.8751, section, length)
    assert computed == pytest.approx(expected, rel=0.001)


def test_simply_supported_first_mode_matches_theory():
    """beta L = pi for a pinned-pinned beam."""
    length = 0.5
    frame, section = _uniform_beam(16, length, support="simple")
    computed = frame.modes(count=4)[0].frequency_hz
    expected = _analytical_frequency(math.pi, section, length)
    assert computed == pytest.approx(expected, rel=0.001)


def test_cantilever_second_mode_matches_theory():
    """beta L = 4.6941 for the second mode."""
    length = 0.5
    frame, section = _uniform_beam(20, length)
    modes = frame.modes(count=12)
    expected = _analytical_frequency(4.6941, section, length)
    assert any(mode.frequency_hz == pytest.approx(expected, rel=0.01)
               for mode in modes)


def test_consistent_mass_converges_from_above():
    """A consistent mass matrix is an upper bound on every frequency, so
    refinement must lower the answer monotonically. Converging from below would
    mean the mass matrix is wrong."""
    length = 0.5
    frequencies = []
    for count in (1, 2, 4, 8, 16):
        frame, section = _uniform_beam(count, length)
        frequencies.append(frame.modes(count=2)[0].frequency_hz)

    for earlier, later in zip(frequencies, frequencies[1:]):
        assert later <= earlier + 1e-9

    expected = _analytical_frequency(1.8751, section, length)
    assert frequencies[-1] >= expected - 1e-6
    assert frequencies[-1] == pytest.approx(expected, rel=0.001)


def test_frequencies_are_positive_and_ascending():
    frame, _ = _uniform_beam(8)
    modes = frame.modes(count=6)
    assert len(modes) == 6
    assert all(mode.frequency_hz > 0 for mode in modes)
    assert [m.frequency_hz for m in modes] == sorted(m.frequency_hz for m in modes)


def test_a_heavier_beam_has_lower_frequencies():
    length = 0.4
    section = Section.rectangle(0.02, 0.01)
    light = Frame()
    heavy = Frame()
    dense = Material("dense", ALU.youngs_modulus, ALU.poissons_ratio,
                     ALU.density * 4, ALU.yield_strength)
    for frame, material in ((light, ALU), (heavy, dense)):
        for i in range(9):
            frame.add_node(f"n{i}", length * i / 8, 0, 0)
        for i in range(8):
            frame.add_element(f"e{i}", f"n{i}", f"n{i + 1}", material, section)
        frame.fix("n0")

    ratio = light.modes(1)[0].frequency_hz / heavy.modes(1)[0].frequency_hz
    assert ratio == pytest.approx(2.0, rel=0.001)      # frequency goes as 1/sqrt(m)


def test_mode_shape_is_normalised_and_zero_at_the_support():
    frame, _ = _uniform_beam(8)
    mode = frame.modes(1)[0]
    assert all(abs(v) < 1e-12 for v in mode.shape["n0"].values())
    peak = max(abs(v) for dofs in mode.shape.values() for v in dofs.values())
    assert peak == pytest.approx(1.0)


def test_first_mode_displaces_the_tip_most():
    frame, _ = _uniform_beam(8)
    dominant = frame.modes(1)[0].dominant_nodes(1)
    assert dominant[0][0] == "n8"


# ================================================================ validation

def test_frame_without_supports_is_rejected():
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    frame.add_node("b", 1, 0, 0)
    frame.add_element("e", "a", "b", ALU, Section.rectangle(0.02, 0.01))
    with pytest.raises(ValueError, match="rigid-body"):
        frame.solve()


def test_empty_frame_is_rejected():
    with pytest.raises(ValueError, match="no elements"):
        Frame().solve()


def test_duplicate_node_rejected():
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    with pytest.raises(ValueError, match="already exists"):
        frame.add_node("a", 1, 1, 1)


def test_element_on_unknown_node_rejected():
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    with pytest.raises(ValueError, match="unknown node"):
        frame.add_element("e", "a", "ghost", ALU, Section.rectangle(0.02, 0.01))


def test_zero_length_element_rejected():
    frame = Frame()
    frame.add_node("a", 0, 0, 0)
    with pytest.raises(ValueError, match="same node"):
        frame.add_element("e", "a", "a", ALU, Section.rectangle(0.02, 0.01))


def test_unknown_freedom_rejected():
    frame, _, _ = cantilever()
    with pytest.raises(ValueError, match="unknown freedoms"):
        frame.fix("n0", "sideways")


def test_unknown_load_component_rejected():
    frame, _, _ = cantilever()
    with pytest.raises(ValueError, match="unknown load"):
        frame.load("n1", sideways=1.0)


def test_loads_accumulate():
    frame, _, _ = cantilever()
    frame.load("n1", uy=-50.0)
    frame.load("n1", uy=-50.0)
    single, _, _ = cantilever()
    single.load("n1", uy=-100.0)
    assert (frame.solve().displacements["n1"]["uy"]
            == pytest.approx(single.solve().displacements["n1"]["uy"]))


# ================================================================ buckling

def test_euler_load_matches_the_closed_form():
    frame, section, material = cantilever(length=0.5)
    force = frame.solve().forces["e0"]
    i_min = min(section.iyy, section.izz)          # a strut buckles about its weak axis
    expected = math.pi ** 2 * material.youngs_modulus * i_min / 0.5 ** 2
    assert force.euler_buckling_load() == pytest.approx(expected, rel=1e-12)


def test_buckling_utilisation_is_zero_in_tension():
    frame, _, _ = cantilever(length=0.5)
    frame.load("n1", ux=5000.0)                    # positive ux is a pull
    force = frame.solve().forces["e0"]
    assert not force.is_compression
    assert force.buckling_utilisation() == 0.0
    assert frame.solve().max_buckling_utilisation() == ("", 0.0)


def test_buckling_utilisation_for_a_compressed_strut():
    frame, _, _ = cantilever(length=0.5)
    frame.load("n1", ux=-5000.0)
    force = frame.solve().forces["e0"]
    assert force.is_compression
    assert force.buckling_utilisation() == pytest.approx(
        5000.0 / force.euler_buckling_load())


def test_effective_length_factor_squares_into_the_utilisation():
    # A cantilever strut (K=2) carries a quarter of the pinned load, so it is
    # four times as utilised.
    frame, _, _ = cantilever(length=0.5)
    frame.load("n1", ux=-5000.0)
    force = frame.solve().forces["e0"]
    assert force.buckling_utilisation(2.0) == pytest.approx(
        4 * force.buckling_utilisation(1.0))


def test_a_longer_strut_is_closer_to_buckling():
    short, _, _ = cantilever(length=0.25)
    long_strut, _, _ = cantilever(length=0.5)
    short.load("n1", ux=-5000.0)
    long_strut.load("n1", ux=-5000.0)
    assert (long_strut.solve().forces["e0"].buckling_utilisation()
            > short.solve().forces["e0"].buckling_utilisation())


def test_result_reports_the_worst_strut():
    frame, _, _ = cantilever(length=0.5)
    frame.load("n1", ux=-5000.0)
    element, utilisation = frame.solve().max_buckling_utilisation()
    assert element == "e0"
    assert utilisation > 0
