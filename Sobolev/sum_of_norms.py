"""Format symbolic sums of Sobolev-type norms."""

from __future__ import annotations

import math
from typing import Sequence


Number = int | float
MultiIndex3 = tuple[int, int, int]

TripleNormFactor = tuple[MultiIndex3, str, int, Number]
TripleNormEntry = Sequence[TripleNormFactor]

ProductNormFactor = tuple[
    MultiIndex3,
    MultiIndex3,
    MultiIndex3,
    MultiIndex3,
    str,
    str,
    str,
    int,
    Number,
]
ProductNormEntry = Sequence[object]

FormatterInput = tuple[Sequence[TripleNormEntry], Sequence[ProductNormEntry]]


def _format_number(value: Number) -> str:
    if not isinstance(value, (int, float)):
        raise ValueError("Numeric values must be integers or floats.")
    if math.isinf(value):
        return r"\infty"
    if float(value).is_integer():
        return str(int(value))
    return str(value)


def _validate_multi_index(name: str, value: MultiIndex3) -> None:
    if not isinstance(value, tuple) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-tuple.")
    if any(not isinstance(component, int) or component < 0 for component in value):
        raise ValueError(f"{name} must contain nonnegative integers.")


def _validate_function_name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string.")


def _validate_nonnegative_integer(name: str, value: int) -> None:
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


def _validate_exponent(name: str, value: Number) -> None:
    if not isinstance(value, (int, float)) or value < 1:
        raise ValueError(f"{name} must be a real number greater than or equal to 1.")


def _format_multi_index(index: MultiIndex3) -> str:
    return f"({index[0]},{index[1]},{index[2]})"


def _format_space(order: int, exponent: Number) -> str:
    exponent_text = _format_number(exponent)
    if order == 0:
        return f"L^{{{exponent_text}}}"
    if exponent == 2:
        return f"H^{{{order}}}"
    return f"W^{{{order},{exponent_text}}}"


def _format_derived_factor(derivative: MultiIndex3, function_name: str) -> str:
    if derivative == (0, 0, 0):
        return function_name
    return f"D^{{{_format_multi_index(derivative)}}}{function_name}"


def _format_sobolev_norm(
    derivative: MultiIndex3,
    function_name: str,
    order: int,
    exponent: Number,
) -> str:
    factor = _format_derived_factor(derivative, function_name)
    return f"\\|{factor}\\|_{{{_format_space(order, exponent)}}}"


def _normalize_component(component: Sequence[object]) -> Sequence[object]:
    if len(component) == 1 and component[0] == []:
        return []
    return component


def _normalize_product_entry(entry: Sequence[object]) -> ProductNormFactor:
    if isinstance(entry, (list, tuple)) and len(entry) == 9:
        return tuple(entry)  # type: ignore[return-value]
    if isinstance(entry, (list, tuple)) and len(entry) == 1 and isinstance(entry[0], (list, tuple)) and len(entry[0]) == 9:
        return tuple(entry[0])  # type: ignore[return-value]
    raise ValueError(
        "Each second component entry must have the form (g, A, B, C, U, V, W, s, t) "
        "or [(g, A, B, C, U, V, W, s, t)]."
    )


def _format_product_norm(
    g_index: MultiIndex3,
    a_index: MultiIndex3,
    b_index: MultiIndex3,
    c_index: MultiIndex3,
    u_name: str,
    v_name: str,
    w_name: str,
    order: int,
    exponent: Number,
) -> str:
    product = "".join(
        [
            _format_derived_factor(a_index, u_name),
            _format_derived_factor(b_index, v_name),
            _format_derived_factor(c_index, w_name),
        ]
    )
    if g_index == (0, 0, 0):
        body = product
    else:
        body = f"D^{{{_format_multi_index(g_index)}}}({product})"
    return f"\\|{body}\\|_{{{_format_space(order, exponent)}}}"


def validate_input(data: FormatterInput) -> None:
    if not isinstance(data, tuple) or len(data) != 2:
        raise ValueError("Input must be a tuple of length 2.")

    first_sum, second_sum = data
    first_sum = _normalize_component(first_sum)
    second_sum = _normalize_component(second_sum)

    for i, entry in enumerate(first_sum, start=1):
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ValueError(f"First component entry {i} must contain exactly three terms.")
        for label, term in zip(("first", "second", "third"), entry):
            if not isinstance(term, tuple) or len(term) != 4:
                raise ValueError(
                    f"{label} term in first component entry {i} must have the form (index, name, k, p)."
                )
            index, function_name, order, exponent = term
            _validate_multi_index(f"{label} index in first component entry {i}", index)
            _validate_function_name(f"{label} function name in first component entry {i}", function_name)
            _validate_nonnegative_integer(f"{label} order in first component entry {i}", order)
            _validate_exponent(f"{label} exponent in first component entry {i}", exponent)

    for j, entry in enumerate(second_sum, start=1):
        term = _normalize_product_entry(entry)
        g_index, a_index, b_index, c_index, u_name, v_name, w_name, order, exponent = term
        _validate_multi_index(f"g index in second component entry {j}", g_index)
        _validate_multi_index(f"A index in second component entry {j}", a_index)
        _validate_multi_index(f"B index in second component entry {j}", b_index)
        _validate_multi_index(f"C index in second component entry {j}", c_index)
        _validate_function_name(f"U name in second component entry {j}", u_name)
        _validate_function_name(f"V name in second component entry {j}", v_name)
        _validate_function_name(f"W name in second component entry {j}", w_name)
        _validate_nonnegative_integer(f"s in second component entry {j}", order)
        _validate_exponent(f"t in second component entry {j}", exponent)


def sum_of_norms(data: FormatterInput) -> str:
    """Format the requested sum of Sobolev-type norms."""
    validate_input(data)
    first_sum, second_sum = data
    first_sum = _normalize_component(first_sum)
    second_sum = _normalize_component(second_sum)

    pieces: list[str] = []

    for entry in first_sum:
        factors = [
            _format_sobolev_norm(derivative, function_name, order, exponent)
            for derivative, function_name, order, exponent in entry
        ]
        pieces.append("".join(factors))

    for entry in second_sum:
        pieces.append(_format_product_norm(*_normalize_product_entry(entry)))

    return " + ".join(pieces) if pieces else "0"


if __name__ == "__main__":
    sample_input: FormatterInput = (
        [
            [
                ((0, 0, 0), "u1", 2, 3),
                ((2, 0, 0), "v1", 4, 2),
                ((2, 0, 1), "w1", 4, 2),
            ],
            [
                ((1, 6, 1), "f", 0, math.inf),
                ((0, 0, 0), "g", 1, 6),
                ((0, 0, 0), "u", 1, 6),
            ],
        ],
        [
            [((2, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0), "u1", "v1", "w1", 0, 3)],
            [((1, 1, 1), (0, 0, 1), (2, 0, 1), (4, 2, 0), "f", "g", "h", 2, 7)],
        ],
    )

    print(sum_of_norms(sample_input))
