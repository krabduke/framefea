# framefea

Structural analysis for space frames: deflection, stress, and mode shapes.

Built to answer a question about a drone frame that a slicer cannot — where
does it bend, where does it break, and **at what frequency does it ring**. That
last one matters more than it sounds. A frame whose first bending mode sits
near motor order frequency will smear a gyro trace no amount of filtering
fixes, because the thing resonating is the airframe the gyro is bolted to.

```
$ python3 quadframe.py

  STATIC, 9.5N per motor
    tip deflection         0.093 mm  at a3_4
    worst safety factor   122.04  in e1_2
    worst buckling         no member is in compression

  MODAL
    motor order            416.7 Hz
    blade passing         1250.0 Hz

      mode    frequency   nearest excitation
         1      238.1 Hz   motor order  42.9% away
         5     1394.1 Hz   blade passing  11.5% away  <-- within 20%
```

The first four modes are degenerate at 238 Hz — four arms bending
independently on a symmetric frame, which is the physically correct answer.

## Why the tests are the interesting part

A stiffness matrix with a sign error still solves, still produces a symmetric
system, and still returns numbers that look like deflections. So correctness is
established against answers that are known exactly:

| check | closed form | agreement |
|---|---|---|
| Cantilever tip deflection | PL³/3EI | machine precision |
| Tip rotation | PL²/2EI | machine precision |
| Deflection under end moment | ML²/2EI | machine precision |
| Axial extension | PL/AE | machine precision |
| Angle of twist | TL/GJ | machine precision |
| Simply supported centre | PL³/48EI | machine precision |
| Cantilever 1st mode | (1.8751²/2π)√(EI/ρAL⁴) | 0.000% at 16 elements |
| Simply supported 1st mode | (π/2)√(EI/ρAL⁴) | 0.000% at 16 elements |

Cubic shape functions represent the static solutions *exactly*, so a single
element must match to machine precision — not approximately. There is a test
asserting mesh refinement changes a static answer by nothing at all.

Plus invariants that hold whatever the geometry: rigid-body motion stores no
energy, the mass matrix sums to ρAL, the transformation is orthogonal, and
**the same beam pointing along three different global axes deflects
identically**. That last one is the best single test of the coordinate
transformation, and it caught a bug in my own test before it caught anything
else.

Consistent mass converges from **above**, which is asserted — converging from
below would mean the mass matrix is wrong.

## What is modelled

Euler-Bernoulli beam elements, 12 DOF each: axial, torsion, and bending in two
planes with the correct opposite sign convention. Consistent mass matrix.
Generalised symmetric eigenvalue solve, reduced through the Cholesky factor of
M rather than by forming M⁻¹K — that product is not symmetric, and handing a
non-symmetric matrix to a symmetric eigensolver produces plausible, wrong
answers.

Cyclic Jacobi rather than QR for the eigenvalues: it computes small eigenvalues
to high *relative* accuracy, and the lowest frequencies are the ones that
decide whether a frame is flyable.

## Buckling, per member

Yield is not the only way a strut fails. Every member comes with its Euler
critical load, `π²EI/(KL)²`, taken about the **weaker** axis because that is the
axis it will buckle about, and the axial force a solve already produced turns
that into a utilisation:

```python
force = result.forces["arm"]
force.euler_buckling_load(effective_length_factor=2.0)   # cantilever end
force.buckling_utilisation()                             # 0 when in tension
result.max_buckling_utilisation()                         # worst strut, and how close
```

`K` is the end condition: 1.0 pinned, 0.5 fixed-fixed, 2.0 cantilever. The
test asserts the closed form exactly, that a strut in tension reports zero, and
that a member twice as long is worse than the same one short.

**This is a per-member screen, not a global buckling analysis.** It assumes the
joints hold the member's ends and the surrounding structure is stiff enough to
ignore. There is no geometric stiffness here, so a frame that buckles as a
whole — sway buckling of an unbraced arrangement — is not predicted.

Stdlib only. Tests: `python3 -m pytest test_frame.py` (68 tests)

## Not handled

No shear deformation (Timoshenko), so short stubby members come out too stiff.
No geometric stiffness and no global buckling analysis — only the per-member
Euler screen above. Linear elastic only. Rigid joints. Dense Cholesky, which is
fine to a few hundred degrees of freedom and cubic beyond that. Carbon plate is
treated as isotropic when it is emphatically not.

**The bundled material properties are representative, not certified**, and the
quad frame ignores hardware mass. Treat the frequency as an order of magnitude
to go looking for in a blackbox trace, not a measurement.
