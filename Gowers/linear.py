"""Small exact linear-algebra routines over integers modulo a prime.

A row is a tuple of integers. A basis is a tuple of (pivot_column, row)
entries in reduced row-echelon form. No floating-point arithmetic is used.
"""
from __future__ import annotations

from typing import Tuple

# typing.Tuple works in Python 3.7 (builtin tuple[...] requires 3.9).
Row = Tuple[int, ...]
Basis = Tuple[Tuple[int, Row], ...]


def inverse_mod(a, p):
    """Exact inverse modulo the prime p, compatible with Python 3.7."""
    if a % p == 0:
        raise ZeroDivisionError("Zero has no modular inverse.")
    return pow(a % p, p - 2, p)


def is_prime(p: int) -> bool:
    """Trial division: adequate for the small/moderate primes in this project."""
    if not isinstance(p, int) or isinstance(p, bool) or p < 2:
        return False
    if p % 2 == 0:
        return p == 2
    divisor = 3
    while divisor * divisor <= p:
        if p % divisor == 0:
            return False
        divisor += 2
    return True


def dot(a: Row, b: Row, p: int) -> int:
    if len(a) != len(b):
        raise ValueError("The two rows must have equal length.")
    return sum(x * y for x, y in zip(a, b)) % p


def reduce_row(row: Row, basis: Basis, p: int) -> Row:
    values = [x % p for x in row]
    for pivot, other in basis:
        coefficient = values[pivot]
        if coefficient:
            values = [(x - coefficient * y) % p
                      for x, y in zip(values, other)]
    return tuple(values)


def add_row(basis: Basis, row: Row, p: int) -> Basis:
    """Return a new basis; leave the argument unchanged."""
    row = reduce_row(row, basis, p)
    pivot = next((i for i, x in enumerate(row) if x), None)
    if pivot is None:
        return basis
    inverse = inverse_mod(row[pivot], p)
    row = tuple(x * inverse % p for x in row)
    result = []
    for i, other in basis:
        coefficient = other[pivot]
        new_row = tuple((x - coefficient * y) % p
                        for x, y in zip(other, row))
        result.append((i, new_row))
    result.append((pivot, row))
    return tuple(sorted(result))


def row_basis(rows, p: int) -> Basis:
    basis = ()
    for row in rows:
        basis = add_row(basis, tuple(row), p)
    return basis


def rank(rows, p: int) -> int:
    return len(row_basis(rows, p))


def in_span(row: Row, basis: Basis, p: int) -> bool:
    return not any(reduce_row(row, basis, p))


def nullspace(rows, dimension: int, p: int) -> tuple[Row, ...]:
    """Return basis vectors h for the solutions of row.h = 0."""
    basis = row_basis(rows, p)
    pivots = {i for i, row in basis}
    result = []
    for free in range(dimension):
        if free in pivots:
            continue
        vector = [0] * dimension
        vector[free] = 1
        for pivot, row in basis:
            vector[pivot] = -row[free] % p
        result.append(tuple(vector))
    return tuple(result)


def separating_direction(rows, distinguished: Row, p: int) -> Row:
    """Solve row.U = 0 for these rows and distinguished.U = 1."""
    kernel = nullspace(rows, len(distinguished), p)
    for vector in kernel:
        value = dot(distinguished, vector, p)
        if value:
            inverse = inverse_mod(value, p)
            return tuple(inverse * x % p for x in vector)
    raise ValueError("The distinguished row is in the span of the other rows.")


def unit_row(dimension: int, index: int) -> Row:
    return tuple(int(i == index) for i in range(dimension))


def independent_columns(rows, p: int) -> tuple[int, ...]:
    """Pivot columns span the same image as the full matrix."""
    return tuple(i for i, row in row_basis(rows, p))
