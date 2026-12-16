"""Safe arithmetic evaluator for the evaluate_math tool.

The expression is treated strictly as data: it is tokenized and parsed by a
small recursive-descent parser over a fixed whitelist. Nothing is ever passed
to eval/exec/compile or to sympy.sympify (which uses eval internally).

Grammar (lowest to highest precedence):
    expr    := term (('+' | '-') term)*
    term    := unary (('*' | '/') unary)*
    unary   := ('-' | '+') unary | power
    power   := primary (('^' | '**') unary)?      # right-assoc; 2^-1 allowed
    primary := NUMBER | CONST | FUNC '(' expr ')' | '(' expr ')'

Because unary minus sits *below* power, -2^2 parses as -(2^2) = -4.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable

Number = int | float


class InvalidExpression(Exception):
    """Syntax error, unknown name, or anything outside the whitelist."""


class MathError(Exception):
    """Valid expression whose value is not a real, finite number."""


# --------------------------------------------------------------------------- #
# Tokenizer
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<num>[0-9]+(?:\.[0-9]*)?|\.[0-9]+)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op>\*\*|[+\-*/^()])
    """,
    re.VERBOSE,
)

MAX_EXPRESSION_LENGTH = 1000
MAX_DEPTH = 100


@dataclass(frozen=True)
class Token:
    kind: str  # "num" | "name" | "op" | "end"
    text: str


def _tokenize(src: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if not m:
            raise InvalidExpression(f"unexpected character {src[pos]!r}")
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        tokens.append(Token(kind, m.group()))  # type: ignore[arg-type]
    tokens.append(Token("end", ""))
    return tokens


# --------------------------------------------------------------------------- #
# Whitelisted functions and constants
# --------------------------------------------------------------------------- #

_TRIG_EPS = 1e-15


def _sqrt(x: Number) -> Number:
    if x < 0:
        raise MathError("sqrt of negative number")
    if isinstance(x, int):
        r = math.isqrt(x)
        if r * r == x:
            return r
    return math.sqrt(x)


def _log(x: Number) -> Number:
    if x <= 0:
        raise MathError("log of non-positive number")
    return math.log(x)


def _exp(x: Number) -> Number:
    return math.exp(x)


def _snap(v: float, x: Number) -> float:
    # sin(pi), cos(pi/2) etc. are exactly 0 mathematically; float noise gives ~1e-16.
    # Only snap when the input is not itself tiny: sin(1e-17) really is 1e-17.
    return 0.0 if abs(v) < _TRIG_EPS and abs(x) >= _TRIG_EPS else v


def _sin(x: Number) -> Number:
    return _snap(math.sin(x), x)


def _cos(x: Number) -> Number:
    return _snap(math.cos(x), x)


def _tan(x: Number) -> Number:
    if abs(math.cos(x)) < _TRIG_EPS:
        raise MathError("tan undefined (odd multiple of pi/2)")
    return _snap(math.tan(x), x)


def _abs(x: Number) -> Number:
    return abs(x)


FUNCTIONS: dict[str, Callable[[Number], Number]] = {
    "sqrt": _sqrt,
    "abs": _abs,
    "sin": _sin,
    "cos": _cos,
    "tan": _tan,
    "log": _log,  # natural logarithm, per the contract
    "ln": _log,
    "exp": _exp,
}

CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e}


# --------------------------------------------------------------------------- #
# Arithmetic helpers (exact ints where possible, floats otherwise)
# --------------------------------------------------------------------------- #

# Cap on exact-integer results; anything bigger would not fit a float anyway.
_MAX_INT_BITS = 1024


def _check(v: Number) -> Number:
    if isinstance(v, complex):
        raise MathError("complex result")
    if isinstance(v, float) and not math.isfinite(v):
        raise MathError("non-finite result")
    if isinstance(v, int) and v.bit_length() > _MAX_INT_BITS:
        raise MathError("result too large")
    return v


def _div(a: Number, b: Number) -> Number:
    if b == 0:
        raise MathError("division by zero")
    if isinstance(a, int) and isinstance(b, int) and a % b == 0:
        return a // b
    return a / b  # true division, never floor


def _pow(base: Number, exp: Number) -> Number:
    if base == 0 and exp < 0:
        raise MathError("zero to a negative power")
    if isinstance(base, int) and isinstance(exp, int) and exp >= 0:
        # Guard against huge exact powers like 10^10^10 before computing them.
        if abs(base) > 1 and exp * math.log2(abs(base)) > _MAX_INT_BITS:
            raise MathError("result too large")
        return base**exp
    try:
        return math.pow(base, exp)  # raises ValueError for (-8)^(1/3)
    except ValueError as exc:
        raise MathError("no real result") from exc


# --------------------------------------------------------------------------- #
# Parser / evaluator
# --------------------------------------------------------------------------- #


class _Parser:
    def __init__(self, tokens: list[Token]):
        self.tokens = tokens
        self.i = 0
        self.depth = 0

    def peek(self) -> Token:
        return self.tokens[self.i]

    def next(self) -> Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def expect(self, text: str) -> None:
        tok = self.next()
        if tok.text != text or tok.kind == "end":
            raise InvalidExpression(f"expected {text!r}")

    def _enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise InvalidExpression("expression nested too deeply")

    def parse(self) -> Number:
        value = self.expr()
        if self.peek().kind != "end":
            raise InvalidExpression(f"unexpected token {self.peek().text!r}")
        return value

    def expr(self) -> Number:
        value = self.term()
        while self.peek().kind == "op" and self.peek().text in "+-":
            op = self.next().text
            rhs = self.term()
            value = _check(value + rhs if op == "+" else value - rhs)
        return value

    def term(self) -> Number:
        value = self.unary()
        while self.peek().kind == "op" and self.peek().text in ("*", "/"):
            op = self.next().text
            rhs = self.unary()
            value = _check(value * rhs if op == "*" else _div(value, rhs))
        return value

    def unary(self) -> Number:
        tok = self.peek()
        if tok.kind == "op" and tok.text in "+-":
            self.next()
            self._enter()
            operand = self.unary()
            self.depth -= 1
            return -operand if tok.text == "-" else operand
        return self.power()

    def power(self) -> Number:
        base = self.primary()
        tok = self.peek()
        if tok.kind == "op" and tok.text in ("^", "**"):
            self.next()
            self._enter()
            exponent = self.unary()  # right-associative, allows 2^-1
            self.depth -= 1
            return _check(_pow(base, exponent))
        return base

    def primary(self) -> Number:
        tok = self.next()
        if tok.kind == "num":
            return float(tok.text) if "." in tok.text else int(tok.text)
        if tok.kind == "name":
            if tok.text in CONSTANTS:
                return CONSTANTS[tok.text]
            if tok.text in FUNCTIONS:
                self.expect("(")
                self._enter()
                arg = self.expr()
                self.depth -= 1
                self.expect(")")
                return _check(FUNCTIONS[tok.text](arg))
            raise InvalidExpression(f"unknown name {tok.text!r}")
        if tok.kind == "op" and tok.text == "(":
            self._enter()
            value = self.expr()
            self.depth -= 1
            self.expect(")")
            return value
        raise InvalidExpression(f"unexpected token {tok.text or 'end of input'!r}")


def _normalize(v: Number) -> Number:
    """Strip float noise and return ints for whole numbers."""
    v = _check(v)
    if isinstance(v, float):
        # 15 significant digits: removes noise (0.1+0.2 -> 0.3) and keeps >= 10.
        v = float(f"{v:.15g}")
        if v == 0:
            return 0
        if v.is_integer() and abs(v) < 2**53:
            return int(v)
    return v


def evaluate(expression: object) -> Number:
    """Evaluate a whitelisted arithmetic expression.

    Raises InvalidExpression or MathError.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise InvalidExpression("expression must be a non-empty string")
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise InvalidExpression("expression too long")
    tokens = _tokenize(expression)
    try:
        value = _Parser(tokens).parse()
    except (OverflowError,) as exc:
        raise MathError("overflow") from exc
    except ZeroDivisionError as exc:
        raise MathError("division by zero") from exc
    except ValueError as exc:  # math domain errors not caught above
        raise MathError(str(exc)) from exc
    return _normalize(value)


def format_number(value: Number) -> str:
    """Format a result for the human answer: digits, >= 2 decimals if non-integer."""
    if isinstance(value, int):
        return str(value)
    from decimal import Decimal

    text = format(Decimal(f"{value:.15g}"), "f")  # fixed-point, never 1e-05
    if "." not in text:
        return text  # whole number too large for int conversion
    whole, frac = text.split(".")
    frac = frac.rstrip("0")
    if len(frac) < 2:
        frac = frac.ljust(2, "0")
    return f"{whole}.{frac}"
