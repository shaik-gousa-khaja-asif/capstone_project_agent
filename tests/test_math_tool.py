import math

import pytest

from app.math_tool import InvalidExpression, MathError, evaluate, format_number


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("2*(3+4)", 14),
        ("7/2", 3.5),
        ("2+3*4", 14),
        ("(2+3)*4", 20),
        ("10-4-3", 3),
        ("100/10/5", 2),
        ("-2^2", -4),
        ("-2**2", -4),
        ("(-2)^2", 4),
        ("2^3^2", 512),
        ("2**3**2", 512),
        ("2^-1", 0.5),
        ("2*-3", -6),
        ("--3", 3),
        ("2^10", 1024),
        ("0.5+0.25", 0.75),
        (".5*4", 2),
        ("0.1+0.2", 0.3),
        ("sqrt(16)", 4),
        ("sqrt(2)^2", 2),
        ("abs(-5)", 5),
        ("log(e)", 1),
        ("ln(1)", 0),
        ("exp(0)", 1),
        ("sin(0)", 0),
        ("sin(pi)", 0),
        ("cos(pi)", -1),
        ("cos(pi/2)", 0),
        ("tan(pi/4)", 1),
        ("exp(ln(5))", 5),
        ("  2 +   2 ", 4),
        ("15/100*240", 36),
        ("1/4", 0.25),
        ("9/3", 3),
        ("2^0.5*2^0.5", 2),
    ],
)
def test_exact_results(expr, expected):
    result = evaluate(expr)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("1/3", 1 / 3),
        ("sqrt(2)", math.sqrt(2)),
        ("pi", math.pi),
        ("e", math.e),
        ("sin(1)", math.sin(1)),
        ("log(10)", math.log(10)),
        ("26.2*1.609344", 26.2 * 1.609344),
        ("2^0.5", 2**0.5),
    ],
)
def test_precise_results(expr, expected):
    result = evaluate(expr)
    assert f"{result:.10g}" == f"{expected:.10g}"


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("sin(0.00000000000000001)", 1e-17),
        ("tan(0.00000000000000001)", 1e-17),
        ("-sin(0.00000000000000001)", -1e-17),
        ("sin(0.0000000001)", 1e-10),
    ],
)
def test_tiny_trig_results_are_not_snapped_to_zero(expr, expected):
    # Snapping float noise to 0 (sin(pi) -> 0) must not erase genuinely tiny values.
    result = evaluate(expr)
    assert result != 0
    assert f"{result:.10g}" == f"{expected:.10g}"


@pytest.mark.parametrize(
    "expr",
    [
        "1/0",
        "5/(3-3)",
        "0^-1",
        "log(0)",
        "ln(-1)",
        "sqrt(-1)",
        "sqrt(-4)",
        "(-8)^(1/3)",
        "exp(1000)",
        "10^10^10",
        "tan(pi/2)",
        "2^99999",
    ],
)
def test_math_errors(expr):
    with pytest.raises(MathError):
        evaluate(expr)


@pytest.mark.parametrize(
    "expr",
    [
        None,
        5,
        3.5,
        True,
        [],
        {},
        "",
        "   ",
        "2 +",
        "*2",
        "2 2",
        "(2+3",
        "2+3)",
        "()",
        "x+1",
        "2x",
        "2pi",
        "sqrt 4",
        "sqrt()",
        "sqrt(1,2)",
        "pow(2,3)",
        "max(1,2)",
        "PI",
        "2 % 3",
        "2 // 3",
        "2 & 3",
        "2 = 2",
        "1e5",
        "1,000",
        "__import__('os').system('dir')",
        "open('x')",
        "lambda: 1",
        "[1,2]",
        "'2'+'2'",
        "2;3",
        "a.b",
        "exp",
        "sin",
        "1..2",
        "2^",
        "(" * 500 + "1" + ")" * 500,
        "1" + "+1" * 1000,
    ],
)
def test_invalid_expressions(expr):
    with pytest.raises(InvalidExpression):
        evaluate(expr)


@pytest.mark.parametrize(
    "value, text",
    [
        (4, "4"),
        (-4, "-4"),
        (3.5, "3.50"),
        (2.5, "2.50"),
        (0.25, "0.25"),
        (1 / 3, "0.333333333333333"),
        (42.16481280000001, "42.1648128"),
        (1e-5, "0.00001"),
        (2**60, str(2**60)),
    ],
)
def test_format_number(value, text):
    assert format_number(value) == text
