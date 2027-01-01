"""Calculator and unit-conversion tools (row 2386, lane W3). Read-only, deterministic, offline.

Language models are unreliable at arithmetic and conversions; a tool is instant
and exact. These two tools take model-written text, so they are written to
survive hostile input:

* ``calculate`` parses with ``ast`` and walks the tree itself against a
  whitelist (numbers, ``+ - * / // % **``, a few ``math`` functions, the names
  ``pi``/``e``/``tau``). There is no ``eval``, ``exec`` or ``compile`` here, no
  attribute access, no names beyond that list, no strings, no containers.
* Limits: expression length, node count, nesting depth, integer size in bits
  (so ``9**9**9`` and giant products are refused BEFORE they are computed),
  float range (no ``inf``/``nan``), factorial size.
* ``convert_units`` covers length, mass, temperature, volume, speed, time and
  data size. Currency is deliberately not included (it needs a live rate).

Both are registered through ``tools.register_plugin_tools`` (see
``DEFAULT_PLUGIN_PROVIDERS``) and are flagged ``read_only`` so remote channels
may use them. Unit tables here are our own (SI, US customary, IEC), written from
the definitions, not copied from any project.
"""

from __future__ import annotations

import ast
import decimal
import math
import re

MAX_EXPR_LEN = 200
MAX_NODES = 120
MAX_DEPTH = 40
MAX_INT_BITS = 4096
MAX_FLOAT = 1e300
MAX_POW_EXPONENT = 10_000
MAX_FACTORIAL = 500
MAX_CALL_ARGS = 8
MAX_UNIT_LEN = 40

_ALLOWED_CHARS = re.compile(r"^[0-9A-Za-z_+\-*/%(). ,]*$")
_PERCENT_OF = re.compile(r"(\d{1,20}(?:\.\d{1,20})?)\s*%\s*of\s+", re.IGNORECASE)


class CalcError(ValueError):
    """The input is not a supported, safe calculation. The message is safe to show the model."""


# ---------------------------------------------------------------------------
# calculator
# ---------------------------------------------------------------------------

_CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _check(value):
    """Return ``value`` when it is a plain number inside the limits, else raise."""
    if type(value) is int:
        if value.bit_length() > MAX_INT_BITS:
            raise CalcError("number too large")
        return value
    if type(value) is float:
        if not math.isfinite(value) or abs(value) > MAX_FLOAT:
            raise CalcError("number out of range")
        return value
    raise CalcError("only plain numbers are supported")


def _pow(left, right):
    if type(left) is int and type(right) is int and right >= 0:
        if right > MAX_POW_EXPONENT or abs(left).bit_length() * right > MAX_INT_BITS:
            raise CalcError("power too large")
        return left**right
    try:
        return math.pow(left, right)
    except OverflowError:
        raise CalcError("power too large") from None
    except (ValueError, ZeroDivisionError):
        raise CalcError("power is not defined for these numbers") from None


def _mul(left, right):
    if type(left) is int and type(right) is int and left.bit_length() + right.bit_length() > MAX_INT_BITS + 1:
        raise CalcError("number too large")
    return left * right


def _binop(op, left, right):
    try:
        if isinstance(op, ast.Add):
            return _check(left + right)
        if isinstance(op, ast.Sub):
            return _check(left - right)
        if isinstance(op, ast.Mult):
            return _check(_mul(left, right))
        if isinstance(op, ast.Div):
            return _check(left / right)
        if isinstance(op, ast.FloorDiv):
            return _check(left // right)
        if isinstance(op, ast.Mod):
            return _check(left % right)
        if isinstance(op, ast.Pow):
            return _check(_pow(left, right))
    except ZeroDivisionError:
        raise CalcError("division by zero") from None
    except OverflowError:
        raise CalcError("number too large") from None
    raise CalcError("operator not supported")


def _as_int(value, what: str) -> int:
    if type(value) is int:
        return value
    if type(value) is float and value.is_integer():
        return int(value)
    raise CalcError(f"{what} needs a whole number")


def _factorial(n):
    n = _as_int(n, "factorial")
    if n < 0 or n > MAX_FACTORIAL:
        raise CalcError(f"factorial needs 0 to {MAX_FACTORIAL}")
    return math.factorial(n)


def _round(x, digits=0):
    digits = _as_int(digits, "round digits")
    if not -15 <= digits <= 15:
        raise CalcError("round digits must be between -15 and 15")
    if type(x) is float and not math.isfinite(x):
        return x
    if type(x) not in (int, float):
        return round(x, digits)
    # Half up, away from zero, on the number as written ("2.675" -> 2.68): what people expect from
    # "round" on paper. Python's own round() is banker's rounding (2.5 -> 2) and sees 2.675 as 2.67499...
    exact = decimal.Decimal(repr(x))
    with decimal.localcontext() as ctx:
        ctx.prec = len(exact.as_tuple().digits) + abs(digits) + 10
        rounded = exact.quantize(decimal.Decimal(1).scaleb(-digits), rounding=decimal.ROUND_HALF_UP)
    return int(rounded) if type(x) is int else float(rounded)


def _log(x, base=None):
    return math.log(x) if base is None else math.log(x, base)


_FUNCTIONS = {
    "sqrt": math.sqrt, "abs": abs, "round": _round, "min": min, "max": max,
    "floor": math.floor, "ceil": math.ceil,
    "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "log": _log, "ln": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "degrees": math.degrees, "radians": math.radians, "factorial": _factorial,
}


def _eval(node, depth: int = 0):
    if depth > MAX_DEPTH:
        raise CalcError("expression is nested too deeply")
    if isinstance(node, ast.Expression):
        return _eval(node.body, depth + 1)
    if isinstance(node, ast.Constant):
        return _check(node.value) if type(node.value) in (int, float) else _bad_constant()
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise CalcError(f"unknown name {node.id[:30]!r}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _eval(node.operand, depth + 1)
        return _check(-operand if isinstance(node.op, ast.USub) else operand)
    if isinstance(node, ast.BinOp):
        return _binop(node.op, _eval(node.left, depth + 1), _eval(node.right, depth + 1))
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise CalcError("function not supported")
        if node.keywords or not 1 <= len(node.args) <= MAX_CALL_ARGS:
            raise CalcError("bad function arguments")
        if any(isinstance(a, ast.Starred) for a in node.args):
            raise CalcError("bad function arguments")
        args = [_eval(a, depth + 1) for a in node.args]
        try:
            return _check(_FUNCTIONS[node.func.id](*args))
        except CalcError:
            raise
        except (ValueError, OverflowError, TypeError, ZeroDivisionError):
            raise CalcError(f"{node.func.id}() is not defined for these numbers") from None
    raise CalcError("only numbers, + - * / // % ** and a few functions are supported")


def _bad_constant():
    raise CalcError("only plain numbers are supported")


def _normalise(text: str) -> str:
    text = (
        text.replace("×", "*").replace("÷", "/").replace("−", "-")
        .replace("^", "**")
    )
    text = _PERCENT_OF.sub(lambda m: f"({m.group(1)}/100)*", text)
    return text.strip()


def safe_eval(expression) -> int | float:
    """Evaluate one arithmetic expression safely; raises CalcError on anything else."""
    if not isinstance(expression, str):
        raise CalcError("expression must be text")
    if len(expression) > MAX_EXPR_LEN:
        raise CalcError(f"expression is too long (limit {MAX_EXPR_LEN} characters)")
    text = _normalise(expression)
    if not text:
        raise CalcError("empty expression")
    if len(text) > MAX_EXPR_LEN * 2 or not _ALLOWED_CHARS.match(text):
        raise CalcError("expression has characters that are not supported")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CalcError("not a valid arithmetic expression") from None
    count = 0
    for _ in ast.walk(tree):
        count += 1
        if count > MAX_NODES:
            raise CalcError("expression is too complex")
    try:
        return _eval(tree)
    except RecursionError:
        raise CalcError("expression is nested too deeply") from None


def format_number(value) -> str:
    """Plain text for a number: exact for ints, up to 12 significant digits for floats."""
    if type(value) is int:
        return str(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.12g}"


def calculate(expression: str = "") -> str:
    """Tool handler: the result as text, or ``error: ...`` (never raises)."""
    try:
        return format_number(safe_eval(expression))
    except CalcError as exc:
        return f"error: {exc}"


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

# dimension -> {canonical: size of one unit in the base unit}; base: m, kg, L, m/s, s, byte
_UNITS: dict[str, dict[str, float]] = {
    "length": {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "in": 0.0254, "ft": 0.3048, "yd": 0.9144,
               "mi": 1609.344, "nmi": 1852.0},
    "mass": {"mg": 1e-6, "g": 1e-3, "kg": 1.0, "t": 1000.0, "oz": 0.028349523125, "lb": 0.45359237, "st": 6.35029318},
    "volume": {"ml": 1e-3, "l": 1.0, "m3": 1000.0, "tsp": 0.00492892159375, "tbsp": 0.01478676478125,
               "fl oz": 0.0295735295625, "cup": 0.2365882365, "pt": 0.473176473, "qt": 0.946352946, "gal": 3.785411784},
    "speed": {"m/s": 1.0, "km/h": 1000.0 / 3600.0, "mph": 0.44704, "kn": 1852.0 / 3600.0, "ft/s": 0.3048},
    "time": {"ms": 1e-3, "s": 1.0, "min": 60.0, "h": 3600.0, "d": 86400.0, "wk": 604800.0, "yr": 31557600.0},
    "data": {"bit": 0.125, "B": 1.0, "KB": 1e3, "MB": 1e6, "GB": 1e9, "TB": 1e12, "PB": 1e15,
             "KiB": 1024.0, "MiB": 1024.0**2, "GiB": 1024.0**3, "TiB": 1024.0**4,
             "Kb": 125.0, "Mb": 125_000.0, "Gb": 1.25e8, "Tb": 1.25e11},
    "temperature": {"C": 0.0, "F": 0.0, "K": 0.0},  # factors unused: handled below
}

# Spelling of each canonical unit people use. Lower-case unless the case matters (data, K).
_ALIASES: dict[str, tuple[str, ...]] = {
    "mm": ("mm", "millimeter", "millimetre"), "cm": ("cm", "centimeter", "centimetre"),
    "m": ("m", "meter", "metre"), "km": ("km", "kilometer", "kilometre"),
    "in": ("in", "inch", "inches"), "ft": ("ft", "foot", "feet"), "yd": ("yd", "yard"),
    "mi": ("mi", "mile"), "nmi": ("nmi", "nautical mile"),
    "mg": ("mg", "milligram"), "g": ("g", "gram", "gramme"), "kg": ("kg", "kilogram", "kilo"),
    "t": ("t", "tonne", "metric ton"), "oz": ("oz", "ounce"), "lb": ("lb", "lbs", "pound"), "st": ("st", "stone"),
    "ml": ("ml", "milliliter", "millilitre"), "l": ("l", "liter", "litre"), "m3": ("m3", "m^3", "cubic meter", "cubic metre"),
    "tsp": ("tsp", "teaspoon"), "tbsp": ("tbsp", "tablespoon"), "fl oz": ("fl oz", "floz", "fluid ounce"),
    "cup": ("cup",), "pt": ("pt", "pint"), "qt": ("qt", "quart"), "gal": ("gal", "gallon"),
    "m/s": ("m/s", "mps", "meter per second", "metre per second"),
    "km/h": ("km/h", "kmh", "kph", "kmph", "kilometer per hour", "kilometre per hour"),
    "mph": ("mph", "mile per hour"), "kn": ("kn", "kt", "knot"), "ft/s": ("ft/s", "fps", "foot per second", "feet per second"),
    "ms": ("ms", "millisecond"), "s": ("s", "sec", "second"), "min": ("min", "minute"), "h": ("h", "hr", "hour"),
    "d": ("d", "day"), "wk": ("wk", "week"), "yr": ("yr", "year"),
    "bit": ("bit",), "PB": ("pb", "petabyte"),
    "C": ("c", "celsius", "centigrade"), "F": ("f", "fahrenheit"), "K": ("k", "kelvin"),
}
# Case-sensitive data spellings (b vs B, Mb vs MB), tried first.
_EXACT_ALIASES = {
    "B": "B", "b": "bit", "KB": "KB", "kB": "KB", "MB": "MB", "GB": "GB", "TB": "TB", "PB": "PB",
    "KiB": "KiB", "MiB": "MiB", "GiB": "GiB", "TiB": "TiB", "Kb": "Kb", "Mb": "Mb", "Gb": "Gb", "Tb": "Tb",
    "K": "K", "C": "C", "F": "F",
}
_DATA_WORDS = {
    "byte": "B", "bytes": "B", "kilobyte": "KB", "megabyte": "MB", "gigabyte": "GB", "terabyte": "TB",
    "kibibyte": "KiB", "mebibyte": "MiB", "gibibyte": "GiB", "tebibyte": "TiB",
    "kilobit": "Kb", "megabit": "Mb", "gigabit": "Gb", "terabit": "Tb",
    "kb": "KB", "mb": "MB", "gb": "GB", "tb": "TB", "kib": "KiB", "mib": "MiB", "gib": "GiB", "tib": "TiB",
}
_CURRENCY = frozenset({"usd", "eur", "gbp", "inr", "jpy", "cad", "aud", "chf", "cny", "aed", "sgd", "dollar", "euro",
                       "rupee", "yen", "$", "rs"})

_DIMENSION_OF = {unit: dim for dim, table in _UNITS.items() for unit in table}
_LOWER_LOOKUP: dict[str, str] = {}
for _canon, _names in _ALIASES.items():
    for _name in _names:
        _LOWER_LOOKUP.setdefault(_name.lower(), _canon)
_LOWER_LOOKUP.update(_DATA_WORDS)


def _unit(name) -> str:
    """The canonical unit for a user spelling; raises CalcError when unknown."""
    if not isinstance(name, str) or not name.strip():
        raise CalcError("a unit is required")
    text = re.sub(r"\s+", " ", name.replace("°", "").strip())
    if len(text) > MAX_UNIT_LEN:
        raise CalcError("unit name is too long")
    if text in _EXACT_ALIASES:
        return _EXACT_ALIASES[text]
    low = text.lower()
    if low in _CURRENCY:
        raise CalcError("currency conversion is not supported (it needs a live exchange rate)")
    for candidate in (low, low[:-1] if low.endswith("s") else low, low[:-2] if low.endswith("es") else low):
        if candidate in _LOWER_LOOKUP:
            return _LOWER_LOOKUP[candidate]
    shown = re.sub(r"[^\w .^/-]", "?", text)[:30]
    raise CalcError(f"unknown unit {shown!r}; supported: length, mass, temperature, volume, speed, time, data size")


def _number(value) -> int | float:
    if isinstance(value, bool) or value is None:
        raise CalcError("value must be a number")
    if isinstance(value, (int, float)):
        return _check(value)
    if isinstance(value, str):
        return safe_eval(value)
    raise CalcError("value must be a number")


def _to_kelvin(value: float, unit: str) -> float:
    if unit == "C":
        return value + 273.15
    if unit == "F":
        return (value - 32.0) * 5.0 / 9.0 + 273.15
    return value


def _from_kelvin(kelvin: float, unit: str) -> float:
    if unit == "C":
        return kelvin - 273.15
    if unit == "F":
        return (kelvin - 273.15) * 9.0 / 5.0 + 32.0
    return kelvin


def convert(value, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` between two units of the same kind; raises CalcError otherwise."""
    amount = float(_number(value))
    src, dst = _unit(from_unit), _unit(to_unit)
    dim_src, dim_dst = _DIMENSION_OF[src], _DIMENSION_OF[dst]
    if dim_src != dim_dst:
        raise CalcError(f"cannot convert {dim_src} ({src}) to {dim_dst} ({dst})")
    if dim_src == "temperature":
        kelvin = _to_kelvin(amount, src)
        if kelvin < -1e-9:
            raise CalcError("that is below absolute zero")
        result = _from_kelvin(max(kelvin, 0.0), dst)
    else:
        table = _UNITS[dim_src]
        result = amount * table[src] / table[dst]
    if not math.isfinite(result) or abs(result) > MAX_FLOAT:
        raise CalcError("result is out of range")
    return result


def convert_units(value=None, from_unit: str = "", to_unit: str = "") -> str:
    """Tool handler: ``100 C = 212 F`` or ``error: ...`` (never raises)."""
    try:
        amount = _number(value)
        result = convert(amount, from_unit, to_unit)
        return f"{format_number(amount)} {_unit(from_unit)} = {format_number(result)} {_unit(to_unit)}"
    except CalcError as exc:
        return f"error: {exc}"


# ---------------------------------------------------------------------------
# registration (tools.register_plugin_tools provider)
# ---------------------------------------------------------------------------


def register_tools(registry) -> None:
    """Plugin entry point: add the two read-only tools. Core tools of the same name win."""
    from .tool_spec import ToolSpec

    registry.register(ToolSpec(
        name="calculate",
        description=(
            "Exact arithmetic. Use it for any sum, percentage or power instead of doing it in your head. "
            "Supports + - * / // % ** ( ), pi, e, sqrt, abs, round, min, max, floor, ceil, sin, cos, tan, "
            "log, ln, log10, log2, exp, factorial, and '18% of 500'. Numbers only."
        ),
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. '(12.5 + 7.5) * 3' or '18% of 500'"}},
            "required": ["expression"],
        },
        handler=calculate,
        read_only=True,
    ))
    registry.register(ToolSpec(
        name="convert_units",
        description=(
            "Convert a number between units: length (mm cm m km in ft yd mi), mass (mg g kg t oz lb st), "
            "temperature (C F K), volume (ml l tsp tbsp cup pt qt gal), speed (m/s km/h mph kn), "
            "time (ms s min h d wk yr), data size (B KB MB GB TB KiB MiB GiB, bit Kb Mb Gb). "
            "Currency is NOT supported."
        ),
        parameters={
            "type": "object",
            "properties": {
                "value": {"type": "number", "description": "the amount to convert"},
                "from_unit": {"type": "string", "description": "e.g. 'km', 'lb', 'C', 'GB'"},
                "to_unit": {"type": "string", "description": "e.g. 'mi', 'kg', 'F', 'MB'"},
            },
            "required": ["value", "from_unit", "to_unit"],
        },
        handler=convert_units,
        read_only=True,
    ))
