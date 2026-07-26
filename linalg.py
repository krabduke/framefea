#!/usr/bin/env python3
"""Dense linear algebra for symmetric positive-definite systems.

Only what the solver needs, written out because the whole library is standard
library. Frames are small -- a few hundred degrees of freedom -- so dense
storage is the right trade; the cost is cubic and the README says where that
stops being acceptable.
"""
from __future__ import annotations

import math

Matrix = list[list[float]]
Vector = list[float]


class NotPositiveDefinite(ValueError):
    """Cholesky failed.

    In a structural context this is almost never a numerical accident. It means
    the structure has a rigid-body mode: a part of it can move without
    resisting, because something is unrestrained or a joint is a mechanism.
    """


def zeros(rows: int, cols: int) -> Matrix:
    return [[0.0] * cols for _ in range(rows)]


def identity(n: int) -> Matrix:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def matmul(a: Matrix, b: Matrix) -> Matrix:
    n, k, m = len(a), len(b), len(b[0])
    out = zeros(n, m)
    for i in range(n):
        row = a[i]
        out_row = out[i]
        for p in range(k):
            factor = row[p]
            if factor == 0.0:
                continue
            b_row = b[p]
            for j in range(m):
                out_row[j] += factor * b_row[j]
    return out


def transpose(a: Matrix) -> Matrix:
    return [list(col) for col in zip(*a)]


def matvec(a: Matrix, x: Vector) -> Vector:
    return [sum(row[j] * x[j] for j in range(len(x))) for row in a]


def cholesky(a: Matrix) -> Matrix:
    """Lower-triangular L with L Lt = A."""
    n = len(a)
    lower = zeros(n, n)
    for i in range(n):
        for j in range(i + 1):
            total = a[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if total <= 1e-12:
                    raise NotPositiveDefinite(
                        f"pivot {total:.3e} at row {i}: the system is singular or "
                        f"indefinite, which usually means an unrestrained "
                        f"rigid-body motion"
                    )
                lower[i][j] = math.sqrt(total)
            else:
                lower[i][j] = total / lower[j][j]
    return lower


def forward_substitute(lower: Matrix, b: Vector) -> Vector:
    n = len(b)
    y = [0.0] * n
    for i in range(n):
        y[i] = (b[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    return y


def back_substitute(lower: Matrix, y: Vector) -> Vector:
    """Solve Lt x = y, given L."""
    n = len(y)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - sum(lower[k][i] * x[k] for k in range(i + 1, n))) / lower[i][i]
    return x


def solve_spd(a: Matrix, b: Vector) -> Vector:
    lower = cholesky(a)
    return back_substitute(lower, forward_substitute(lower, b))


def invert_lower(lower: Matrix) -> Matrix:
    """Explicit inverse of a lower-triangular matrix."""
    n = len(lower)
    inverse = zeros(n, n)
    for j in range(n):
        inverse[j][j] = 1.0 / lower[j][j]
        for i in range(j + 1, n):
            total = -sum(lower[i][k] * inverse[k][j] for k in range(j, i))
            inverse[i][j] = total / lower[i][i]
    return inverse


def jacobi_eigen(a: Matrix, tolerance: float = 1e-12,
                 max_sweeps: int = 100) -> tuple[Vector, Matrix]:
    """Symmetric eigenvalue problem by cyclic Jacobi rotation.

    Chosen over QR because it is short, has no convergence traps, and computes
    small eigenvalues to high *relative* accuracy. For modal analysis that is
    the property that matters: the lowest frequencies are the ones that decide
    whether a frame is flyable, and they are the ones a QR shift strategy is
    most likely to smear.

    Returns (eigenvalues ascending, eigenvectors as columns).
    """
    n = len(a)
    work = [row[:] for row in a]
    vectors = identity(n)

    for _ in range(max_sweeps):
        off_diagonal = math.sqrt(sum(
            work[i][j] ** 2 for i in range(n) for j in range(n) if i != j
        ))
        if off_diagonal < tolerance:
            break

        for p in range(n - 1):
            for q in range(p + 1, n):
                if abs(work[p][q]) < 1e-300:
                    continue
                theta = (work[q][q] - work[p][p]) / (2.0 * work[p][q])
                sign = 1.0 if theta >= 0 else -1.0
                t = sign / (abs(theta) + math.sqrt(theta * theta + 1.0))
                c = 1.0 / math.sqrt(t * t + 1.0)
                s = t * c

                for k in range(n):
                    akp, akq = work[k][p], work[k][q]
                    work[k][p] = c * akp - s * akq
                    work[k][q] = s * akp + c * akq
                for k in range(n):
                    apk, aqk = work[p][k], work[q][k]
                    work[p][k] = c * apk - s * aqk
                    work[q][k] = s * apk + c * aqk
                for k in range(n):
                    vkp, vkq = vectors[k][p], vectors[k][q]
                    vectors[k][p] = c * vkp - s * vkq
                    vectors[k][q] = s * vkp + c * vkq

    eigenvalues = [work[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: eigenvalues[i])
    sorted_values = [eigenvalues[i] for i in order]
    sorted_vectors = [[vectors[row][i] for i in order] for row in range(n)]
    return sorted_values, sorted_vectors


def generalised_eigen(stiffness: Matrix, mass: Matrix) -> tuple[Vector, Matrix]:
    """Solve K phi = lambda M phi for a symmetric pair with M positive definite.

    Reduced to a standard problem through the Cholesky factor of M rather than
    by inverting M and forming M^-1 K. That product is not symmetric, and
    handing a non-symmetric matrix to a symmetric eigensolver produces
    plausible, wrong answers -- the failure mode this reduction exists to
    avoid.
    """
    lower = cholesky(mass)
    lower_inverse = invert_lower(lower)
    reduced = matmul(matmul(lower_inverse, stiffness), transpose(lower_inverse))

    # Force exact symmetry: round-off leaves the two triangles differing in the
    # last bits, and Jacobi assumes they agree.
    n = len(reduced)
    for i in range(n):
        for j in range(i + 1, n):
            average = 0.5 * (reduced[i][j] + reduced[j][i])
            reduced[i][j] = reduced[j][i] = average

    values, reduced_vectors = jacobi_eigen(reduced)
    upper_inverse = transpose(lower_inverse)
    vectors = matmul(upper_inverse, reduced_vectors)
    return values, vectors
