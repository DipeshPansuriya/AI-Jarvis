"""Row 2386 W3: calculator + unit conversion tools (safe ast evaluator, read-only)."""

import math
import time

import pytest

from jarvis.tools import ToolRegistry, build_tool_registry
from jarvis.tools_calc import CalcError, calculate, convert, register_tools, safe_eval


# --------------------------------------------------------------------------
# calculator
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("1+2*3", 7),
        ("(1+2)*3", 9),
        ("2**10", 1024),
        ("2^10", 1024),
        ("-3 + +5", 2),
        ("10/4", 2.5),
        ("10//4", 2),
        ("10 % 4", 2),
        ("sqrt(144)", 12),
        ("abs(-3.5)", 3.5),
        ("round(2.567, 2)", 2.57),
        ("max(1, 5, 3) + min(4, 2)", 7),
        ("pi", math.pi),
        ("2*pi*10", 2 * math.pi * 10),
        ("sin(0)", 0),
        ("log10(1000)", 3),
        ("ln(e)", 1),
        ("factorial(10)", 3628800),
        ("1e3 + 1", 1001),
        ("3 × 4 ÷ 2", 6),
        ("18% of 500", 90),
        ("12.5 % of 80", 10),
        ("0.1 + 0.2", 0.30000000000000004),
    ],
)
def test_safe_eval_results(expr, expected):
    assert safe_eval(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('echo hi')",
        "__import__('os')",
        "open('/etc/passwd').read()",
        "().__class__.__bases__[0].__subclasses__()",
        "(lambda: 1)()",
        "[x for x in range(3)]",
        "x = 1",
        "a",
        "os.system('ls')",
        "eval('1+1')",
        "exec('1')",
        "compile('1','a','eval')",
        "getattr(1, 'real')",
        "'abc'",
        "'a' * 3",
        "b'x'",
        "1 if True else 2",
        "1 < 2",
        "True",
        "None",
        "1j",
        "[1,2][0]",
        "{1:2}",
        "sqrt.__call__(4)",
        "math.sqrt(4)",
        "sqrt(4)(5)",
        "print(1)",
        "input()",
        "~5",
        "5 & 3",
        "1 << 100",
        "lambda x: x",
        "f'{1}'",
        "(1).real",
        "--",
        "1 +",
        "",
        "   ",
    ],
)
def test_hostile_or_unsupported_expressions_are_refused(expr):
    with pytest.raises(CalcError):
        safe_eval(expr)


def test_no_eval_or_exec_in_the_module_source():
    import ast
    import inspect

    from jarvis import tools_calc

    tree = ast.parse(inspect.getsource(tools_calc))
    banned = {"eval", "exec", "compile", "__import__", "open", "getattr", "setattr", "globals", "locals", "vars"}
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    called |= {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
               and n.func.attr in {"eval", "exec"}}
    assert not (called & banned), called & banned


@pytest.mark.parametrize("expr", ["9**9**9", "(9**9)**(9**9)", "10**100000", "2**4097", "99999999999**99999", "9.0**9**9"])
def test_huge_powers_are_refused_quickly(expr):
    start = time.monotonic()
    with pytest.raises(CalcError):
        safe_eval(expr)
    assert time.monotonic() - start < 1.0


def test_huge_products_and_factorials_are_refused_quickly():
    start = time.monotonic()
    with pytest.raises(CalcError):
        safe_eval("factorial(1000000)")
    with pytest.raises(CalcError):
        safe_eval("factorial(100000000000)")
    with pytest.raises(CalcError):
        safe_eval("(" + "9" * 100 + ")*" * 0 + "9" * 150 + "*" + "9" * 150 + "*" + "9" * 150)
    assert time.monotonic() - start < 1.0


def test_repeated_multiplication_cannot_grow_without_bound():
    expr = "*".join(["999999999999999999999999999999"] * 6)  # 6 x 30 digits is fine; the length cap bites later
    assert safe_eval(expr) > 0
    with pytest.raises(CalcError):
        safe_eval("*".join(["9" * 28] * 20))  # over the expression-length cap


@pytest.mark.parametrize("expr", ["1/0", "1//0", "1%0", "sqrt(-1)", "log(0)", "log(-5)", "1e999", "1e308*10", "asin(2)", "float('inf')"])
def test_math_errors_become_calc_errors_not_crashes(expr):
    with pytest.raises(CalcError):
        safe_eval(expr)


def test_long_strings_and_deep_nesting_are_refused_quickly():
    start = time.monotonic()
    for expr in ["1+" * 5000 + "1", "(" * 5000 + "1" + ")" * 5000, "9" * 100000, "a" * 100000, "-" * 3000 + "1", "sqrt(" * 300 + "4" + ")" * 300]:
        with pytest.raises(CalcError):
            safe_eval(expr)
    assert time.monotonic() - start < 1.0


def test_non_string_input_is_refused():
    for bad in (None, 5, ["1+1"], {"a": 1}, b"1+1"):
        with pytest.raises(CalcError):
            safe_eval(bad)


def test_calculate_tool_text_formats():
    assert calculate("2+2") == "4"
    assert calculate("10/4") == "2.5"
    assert calculate("1/3").startswith("0.333333")
    assert calculate("2**100") == "1267650600228229401496703205376"
    assert calculate("factorial(20)") == "2432902008176640000"
    assert calculate("__import__('os')").startswith("error:")
    assert "error" in calculate("1/0")
    assert calculate("") .startswith("error:")


def test_error_text_never_echoes_a_huge_input():
    out = calculate("a" * 5000)
    assert len(out) < 300


# --------------------------------------------------------------------------
# unit conversion
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,src,dst,expected",
    [
        (1, "km", "m", 1000),
        (1, "mile", "km", 1.609344),
        (12, "in", "cm", 30.48),
        (5, "ft", "m", 1.524),
        (1, "kg", "lb", 2.2046226218),
        (16, "oz", "g", 453.59237),
        (1, "stone", "kg", 6.35029318),
        (1, "gal", "l", 3.785411784),
        (500, "ml", "cup", 2.113376),
        (1, "tbsp", "tsp", 3),
        (100, "km/h", "mph", 62.1371192),
        (10, "m/s", "km/h", 36),
        (1, "knot", "km/h", 1.852),
        (90, "min", "h", 1.5),
        (2, "days", "hours", 48),
        (1, "week", "days", 7),
        (1, "GB", "MB", 1000),
        (1, "GiB", "MiB", 1024),
        (8, "Mb", "MB", 1),
        (1, "TB", "GB", 1000),
        (100, "C", "F", 212),
        (32, "F", "C", 0),
        (0, "C", "K", 273.15),
        (-40, "C", "F", -40),
        (300, "K", "C", 26.85),
        (1, "kilometers", "meters", 1000),
        (1, "Kilogram", "Grams", 1000),
        (100, "°C", "°F", 212),
    ],
)
def test_conversions(value, src, dst, expected):
    assert convert(value, src, dst) == pytest.approx(expected, rel=1e-6, abs=1e-9)


def test_value_can_be_a_numeric_string_or_simple_expression():
    assert convert("1/2", "km", "m") == pytest.approx(500)
    assert convert("2.5", "kg", "g") == pytest.approx(2500)


@pytest.mark.parametrize(
    "value,src,dst",
    [
        (1, "kg", "m"),  # different dimensions
        (1, "C", "kg"),
        (1, "parsec", "m"),  # unknown unit
        (1, "usd", "eur"),  # currency is NOT included
        (1, "m", "inr"),
        (-300, "C", "K"),  # below absolute zero
        (-1, "K", "C"),
        (float("nan"), "m", "km"),
        (float("inf"), "m", "km"),
        (1e300, "km", "mm"),  # result overflows the number limit
        ("__import__('os')", "m", "km"),
        (1, "", "m"),
        (1, "m", ""),
        (1, "m" * 500, "km"),
        (True, "m", "km"),
        (None, "m", "km"),
    ],
)
def test_bad_conversions_are_refused(value, src, dst):
    with pytest.raises(CalcError):
        convert(value, src, dst)


def test_currency_error_says_so():
    with pytest.raises(CalcError, match="currency"):
        convert(1, "usd", "eur")


# --------------------------------------------------------------------------
# registration
# --------------------------------------------------------------------------


def test_register_tools_adds_two_read_only_tools():
    reg = ToolRegistry()
    register_tools(reg)
    assert set(reg.names()) == {"calculate", "convert_units"}
    for name in reg.names():
        assert reg._specs[name].read_only is True
    assert reg.execute("calculate", {"expression": "6*7"}) == "42"
    assert reg.execute("convert_units", {"value": 100, "from_unit": "C", "to_unit": "F"}).startswith("100 C = 212")
    assert reg.execute("calculate", {"expression": "__import__('os')"}).startswith("error:")
    assert reg.execute("convert_units", {"value": 1, "from_unit": "usd", "to_unit": "eur"}).startswith("error:")


def test_tools_ignore_extra_or_missing_arguments_safely():
    reg = ToolRegistry()
    register_tools(reg)
    assert "error" in reg.execute("calculate", {}).lower()
    assert "error" in reg.execute("convert_units", {"value": 1}).lower()


def test_default_registry_includes_the_calc_tools_through_the_plugin_hook():
    reg = build_tool_registry({}, app_cfg={})
    assert {"calculate", "convert_units"} <= set(reg.names())
    assert reg._specs["calculate"].read_only and reg._specs["convert_units"].read_only


def test_a_core_tool_named_calculate_would_win_over_the_plugin():
    from jarvis.tools import ToolSpec, register_plugin_tools

    reg = ToolRegistry()
    reg.register(ToolSpec(name="calculate", description="core", parameters={"type": "object", "properties": {}}, handler=lambda: "core"))
    register_plugin_tools(reg, "jarvis.tools_calc:register_tools")
    assert reg.execute("calculate", {}) == "core"


# ---- lane X1 (row 2394): row 27, round half up (not banker's rounding) ----


@pytest.mark.parametrize(
    "expr,expected",
    [
        ("round(2.5)", 3), ("round(3.5)", 4), ("round(0.5)", 1), ("round(1.5)", 2),
        ("round(-2.5)", -3), ("round(-0.5)", -1), ("round(2.4)", 2), ("round(2.6)", 3),
        ("round(2.675, 2)", 2.68), ("round(1.005, 2)", 1.01), ("round(0.125, 2)", 0.13),
        ("round(-2.675, 2)", -2.68), ("round(2.567, 2)", 2.57),
        ("round(1250, -2)", 1300), ("round(1234, -2)", 1200), ("round(-1250, -2)", -1300),
        ("round(7)", 7), ("round(12345678901234567890)", 12345678901234567890),
    ],
)
def test_round_is_half_up(expr, expected):
    assert safe_eval(expr) == expected


def test_round_keeps_odd_inputs_safe():
    assert calculate("round(2.5)") in ("3", "result: 3", "3.0") or "3" in calculate("round(2.5)")
    with pytest.raises(CalcError):
        safe_eval("round(1, 99)")
    with pytest.raises(CalcError):
        safe_eval("round(1, 1.5)")
