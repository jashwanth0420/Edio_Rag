"""SymPy-powered electronics calculator with textbook formula citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

SAFE_LOCALS: dict[str, Any] = {
    "I": sp.Symbol("I", real=True),
    "sqrt": sp.sqrt,
    "log": sp.log,
    "ln": sp.ln,
    "exp": sp.exp,
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "pi": sp.pi,
    "E": sp.E,
    "Abs": sp.Abs,
}


@dataclass(frozen=True)
class FormulaSpec:
    """Definition of a textbook electronics formula."""

    id: str
    name: str
    display_eq: str
    lhs_str: str
    rhs_str: str
    variables: dict[str, str]
    units: dict[str, str]
    source_title: str
    source_page: int
    source_section: str


FORMULAS: dict[str, FormulaSpec] = {
    "ohms_law": FormulaSpec(
        id="ohms_law",
        name="Ohm's Law",
        display_eq="V = I * R",
        lhs_str="V",
        rhs_str="I * R",
        variables={
            "V": "Voltage (V)",
            "I": "Current (A)",
            "R": "Resistance (Ω)",
        },
        units={"V": "V", "I": "A", "R": "Ω"},
        source_title="Electronics Reference Pack",
        source_page=1,
        source_section="Voltage, current and power",
    ),
    "power_vi": FormulaSpec(
        id="power_vi",
        name="Electrical Power (V × I)",
        display_eq="P = V * I",
        lhs_str="P",
        rhs_str="V * I",
        variables={
            "P": "Power (W)",
            "V": "Voltage (V)",
            "I": "Current (A)",
        },
        units={"P": "W", "V": "V", "I": "A"},
        source_title="DC Electrical Circuit Analysis (James M. Fiore)",
        source_page=39,
        source_section="2.5 Power and Efficiency",
    ),
    "power_vr": FormulaSpec(
        id="power_vr",
        name="Electrical Power (V² / R)",
        display_eq="P = V**2 / R",
        lhs_str="P",
        rhs_str="V**2 / R",
        variables={
            "P": "Power (W)",
            "V": "Voltage (V)",
            "R": "Resistance (Ω)",
        },
        units={"P": "W", "V": "V", "R": "Ω"},
        source_title="Electronics Reference Pack",
        source_page=1,
        source_section="Voltage, current and power",
    ),
    "voltage_divider": FormulaSpec(
        id="voltage_divider",
        name="Voltage Divider",
        display_eq="V_out = V_in * R2 / (R1 + R2)",
        lhs_str="V_out",
        rhs_str="V_in * R2 / (R1 + R2)",
        variables={
            "V_out": "Output Voltage (V)",
            "V_in": "Input Voltage (V)",
            "R1": "Top Resistor R1 (Ω)",
            "R2": "Bottom Resistor R2 (Ω)",
        },
        units={"V_out": "V", "V_in": "V", "R1": "Ω", "R2": "Ω"},
        source_title="Electronics Reference Pack",
        source_page=2,
        source_section="Resistor networks",
    ),
    "parallel_resistors": FormulaSpec(
        id="parallel_resistors",
        name="Two Resistors in Parallel",
        display_eq="R_eq = (R1 * R2) / (R1 + R2)",
        lhs_str="R_eq",
        rhs_str="(R1 * R2) / (R1 + R2)",
        variables={
            "R_eq": "Equivalent Resistance (Ω)",
            "R1": "Resistor R1 (Ω)",
            "R2": "Resistor R2 (Ω)",
        },
        units={"R_eq": "Ω", "R1": "Ω", "R2": "Ω"},
        source_title="Electronics Reference Pack",
        source_page=2,
        source_section="Resistor networks",
    ),
    "rc_time_constant": FormulaSpec(
        id="rc_time_constant",
        name="RC Time Constant",
        display_eq="tau = R * C",
        lhs_str="tau",
        rhs_str="R * C",
        variables={
            "tau": "Time Constant τ (s)",
            "R": "Resistance (Ω)",
            "C": "Capacitance (F)",
        },
        units={"tau": "s", "R": "Ω", "C": "F"},
        source_title="Electronics Reference Pack",
        source_page=4,
        source_section="Capacitors and RC timing",
    ),
    "led_resistor": FormulaSpec(
        id="led_resistor",
        name="LED Current-Limiting Resistor",
        display_eq="R = (V_s - V_f) / I_f",
        lhs_str="R",
        rhs_str="(V_s - V_f) / I_f",
        variables={
            "R": "Series Resistor (Ω)",
            "V_s": "Supply Voltage (V)",
            "V_f": "LED Forward Voltage (V)",
            "I_f": "Forward Current (A)",
        },
        units={"R": "Ω", "V_s": "V", "V_f": "V", "I_f": "A"},
        source_title="Electronics Reference Pack",
        source_page=5,
        source_section="Diodes and LEDs",
    ),
    "opamp_noninverting": FormulaSpec(
        id="opamp_noninverting",
        name="Non-Inverting Op-Amp Gain",
        display_eq="A_v = 1 + R_f / R_in",
        lhs_str="A_v",
        rhs_str="1 + R_f / R_in",
        variables={
            "A_v": "Voltage Gain (V/V)",
            "R_f": "Feedback Resistor Rf (Ω)",
            "R_in": "Input/Ground Resistor Rin (Ω)",
        },
        units={"A_v": "V/V", "R_f": "Ω", "R_in": "Ω"},
        source_title="Electronics Reference Pack",
        source_page=6,
        source_section="Operational amplifiers",
    ),
    "opamp_inverting": FormulaSpec(
        id="opamp_inverting",
        name="Inverting Op-Amp Gain",
        display_eq="A_v = -R_f / R_in",
        lhs_str="A_v",
        rhs_str="-R_f / R_in",
        variables={
            "A_v": "Voltage Gain (V/V)",
            "R_f": "Feedback Resistor Rf (Ω)",
            "R_in": "Input Resistor Rin (Ω)",
        },
        units={"A_v": "V/V", "R_f": "Ω", "R_in": "Ω"},
        source_title="Electronics Reference Pack",
        source_page=6,
        source_section="Operational amplifiers",
    ),
    "bjt_collector_current": FormulaSpec(
        id="bjt_collector_current",
        name="BJT Collector Current (Ic = β * Ib)",
        display_eq="I_C = beta * I_B",
        lhs_str="I_C",
        rhs_str="beta * I_B",
        variables={
            "I_C": "Collector Current (A)",
            "beta": "DC Current Gain β (unitless)",
            "I_B": "Base Current (A)",
        },
        units={"I_C": "A", "beta": "", "I_B": "A"},
        source_title="Semiconductor Devices: Theory and Application (James M. Fiore)",
        source_page=98,
        source_section="4.3 BJT Biasing / Current Gain",
    ),
}


def solve_formula(
    formula_id: str, solve_for: str, known_values: dict[str, float]
) -> dict[str, Any]:
    """Solve a textbook formula symbolically and numerically with SymPy."""
    if formula_id not in FORMULAS:
        raise ValueError(f"Unknown formula: {formula_id}")
    spec = FORMULAS[formula_id]
    if solve_for not in spec.variables:
        raise ValueError(f"Variable {solve_for} not in {formula_id}")

    sym_map = {name: sp.Symbol(name, real=True) for name in spec.variables}
    lhs = parse_expr(spec.lhs_str, local_dict=sym_map, transformations=TRANSFORMATIONS)
    rhs = parse_expr(spec.rhs_str, local_dict=sym_map, transformations=TRANSFORMATIONS)
    equation = sp.Eq(lhs, rhs)

    target_sym = sym_map[solve_for]
    symbolic_solutions = sp.solve(equation, target_sym)
    if not symbolic_solutions:
        raise ValueError(f"Could not solve {spec.display_eq} for {solve_for}")
    symbolic_expr = symbolic_solutions[0]

    subs_dict = {
        sym_map[k]: sp.Float(v) for k, v in known_values.items() if k != solve_for
    }
    substituted = symbolic_expr.subs(subs_dict)
    numeric_val = float(f"{float(sp.N(substituted, 10)):.10g}")

    unit = spec.units.get(solve_for, "")
    steps = [
        f"1. Textbook formula: `{spec.display_eq}`",
        f"2. Solve symbolically for `{solve_for}`: `{solve_for} = {symbolic_expr}`",
        "3. Substitute known values: "
        + ", ".join(f"{k} = {v:g} {spec.units.get(k, '')}".strip() for k, v in known_values.items() if k != solve_for),
        f"4. SymPy evaluated result: `{solve_for} = {numeric_val:.6g} {unit}`".strip(),
    ]

    return {
        "formula_name": spec.name,
        "solve_for": solve_for,
        "symbolic_expr": str(symbolic_expr),
        "result": numeric_val,
        "unit": unit,
        "steps": steps,
        "citation": f"{spec.source_title}, p. {spec.source_page} ({spec.source_section})",
    }


def evaluate_expression(expr_text: str) -> dict[str, Any]:
    """Evaluate a general math expression or solve a single-variable equation using SymPy."""
    cleaned = expr_text.strip()
    if not cleaned:
        raise ValueError("Empty expression.")

    if "=" in cleaned:
        parts = cleaned.split("=")
        if len(parts) != 2:
            raise ValueError("Only single '=' equations are supported.")
        lhs = parse_expr(parts[0], local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
        rhs = parse_expr(parts[1], local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
        eq = sp.Eq(lhs, rhs)
        free_syms = sorted(eq.free_symbols, key=lambda s: s.name)
        if len(free_syms) != 1:
            raise ValueError(
                f"Expected exactly 1 unknown variable in equation, found: {[s.name for s in free_syms]}"
            )
        target = free_syms[0]
        sols = sp.solve(eq, target)
        numeric_sols = [complex(sp.N(s)) if s.has(sp.I) else float(sp.N(s, 8)) for s in sols]
        return {
            "mode": "equation",
            "input": cleaned,
            "variable": target.name,
            "exact": [str(s) for s in sols],
            "numeric": [str(n) for n in numeric_sols],
            "steps": [
                f"1. Parsed equation: `{sp.pretty(eq, use_unicode=False)}`",
                f"2. Solved for `{target.name}`: `{', '.join(str(s) for s in sols)}`",
                f"3. Numeric value: `{', '.join(str(n) for n in numeric_sols)}`",
            ],
        }

    expr = parse_expr(cleaned, local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
    simplified = sp.simplify(expr)
    if expr.free_symbols:
        return {
            "mode": "symbolic",
            "input": cleaned,
            "exact": str(simplified),
            "numeric": str(simplified),
            "steps": [
                f"1. Parsed expression: `{expr}`",
                f"2. Simplified form: `{simplified}`",
            ],
        }

    numeric = float(sp.N(simplified, 8))
    return {
        "mode": "arithmetic",
        "input": cleaned,
        "exact": str(simplified),
        "numeric": f"{numeric:.6g}",
        "steps": [
            f"1. Parsed expression: `{expr}`",
            f"2. Exact value: `{simplified}`",
            f"3. Numeric value: `{numeric:.6g}`",
        ],
    }


def _parse_si_value(num_str: str, unit_prefix: str) -> float:
    """Convert a number with optional SI prefix (k, m, u, M, etc.) to base SI float."""
    val = float(num_str)
    multipliers = {
        "G": 1e9,
        "M": 1e6,
        "k": 1e3,
        "K": 1e3,
        "m": 1e-3,
        "u": 1e-6,
        "μ": 1e-6,
        "n": 1e-9,
        "p": 1e-12,
    }
    return val * multipliers.get(unit_prefix, 1.0)


def _format_si(value: float, unit: str) -> str:
    """Format a base-SI value with a readable engineering SI prefix when helpful."""
    if value == 0:
        return f"0 {unit}".strip()
    abs_v = abs(value)
    if abs_v >= 1e6:
        return f"{value / 1e6:.6g} M{unit}".strip()
    if abs_v >= 1e3:
        return f"{value / 1e3:.6g} k{unit}".strip()
    if abs_v >= 1:
        return f"{value:.6g} {unit}".strip()
    if abs_v >= 1e-3:
        return f"{value * 1e3:.6g} m{unit}".strip()
    if abs_v >= 1e-6:
        return f"{value * 1e6:.6g} μ{unit}".strip()
    return f"{value:.6g} {unit}".strip()


def try_solve_from_query(query: str) -> dict[str, Any] | None:
    """Detect numerical electronics problems (named or unit-based) and solve with SymPy."""
    q_low = query.lower()

    # Check explicit "calc:" prefix
    if q_low.startswith("calc:") or q_low.startswith("calculate:"):
        expr_part = query.split(":", 1)[1].strip()
        try:
            return evaluate_expression(expr_part)
        except Exception:
            return None

    # 1. Extract named assignments like V=12V, Vin=12V, R1=2kΩ, I=5mA, C=10uF
    assign_re = re.compile(
        r"\b(V_?(?:in|out|s|f)?|I_?(?:f|B|C)?|R_?(?:1|2|f|in|eq)?|P|C|tau|beta|A_?v)\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([GMkKmuμnp])?(?:ohms?|Ω|V|A|W|F|s)?",
        re.IGNORECASE,
    )
    found: dict[str, float] = {}
    used_spans: list[tuple[int, int]] = []
    for m in assign_re.finditer(query):
        var_raw, num_str, prefix = m.group(1), m.group(2), m.group(3)
        key_norm = var_raw.lower().replace("_", "")
        found[key_norm] = _parse_si_value(num_str, prefix or "")
        used_spans.append(m.span())

    # 2. Extract standalone unit-tagged values like "20V", "1.5kΩ", "10 ohm", "6mA", "10uF", "50mW"
    unit_re = re.compile(
        r"(?<![A-Za-z0-9_.=])([0-9]+(?:\.[0-9]+)?)\s*([GMkKmuμnp])?\s*(Ω|ohms?|V|volts?|A|amps?|W|watts?|F|farads?)\b",
        re.IGNORECASE,
    )
    unit_to_var = {
        "v": "v", "volt": "v", "volts": "v",
        "a": "i", "amp": "i", "amps": "i",
        "ω": "r", "ohm": "r", "ohms": "r",
        "w": "p", "watt": "p", "watts": "p",
        "f": "c", "farad": "c", "farads": "c",
    }
    standalone_r: list[float] = []
    for m in unit_re.finditer(query):
        if any(s <= m.start() < e or s < m.end() <= e for s, e in used_spans):
            continue
        num_str, prefix, unit_raw = m.group(1), m.group(2), m.group(3).lower()
        val = _parse_si_value(num_str, prefix or "")
        var_key = unit_to_var.get(unit_raw)
        if var_key == "r":
            standalone_r.append(val)
        if var_key and var_key not in found:
            found[var_key] = val

    if not found:
        return None

    # Voltage divider: Vin (or standalone V) + R1 + R2
    if ("vin" in found or "v" in found) and "r1" in found and "r2" in found:
        v_in = found.get("vin", found.get("v"))
        return solve_formula(
            "voltage_divider",
            "V_out",
            {"V_in": v_in, "R1": found["r1"], "R2": found["r2"]},
        )

    # Two parallel resistors: R1 + R2 (or two standalone R values with "parallel")
    if "r1" in found and "r2" in found and "parallel" in q_low:
        return solve_formula(
            "parallel_resistors",
            "R_eq",
            {"R1": found["r1"], "R2": found["r2"]},
        )
    if len(standalone_r) >= 2 and "parallel" in q_low:
        return solve_formula(
            "parallel_resistors",
            "R_eq",
            {"R1": standalone_r[0], "R2": standalone_r[1]},
        )

    # RC time constant: R and C
    if "r" in found and "c" in found:
        return solve_formula(
            "rc_time_constant",
            "tau",
            {"R": found["r"], "C": found["c"]},
        )

    # LED current-limiting resistor
    if "vs" in found and "vf" in found and "if" in found:
        return solve_formula(
            "led_resistor",
            "R",
            {"V_s": found["vs"], "V_f": found["vf"], "I_f": found["if"]},
        )

    # BJT collector current
    if "beta" in found and "ib" in found:
        return solve_formula(
            "bjt_collector_current",
            "I_C",
            {"beta": found["beta"], "I_B": found["ib"]},
        )

    # Voltage & Resistance given -> compute Current (Ohm's Law) and Power (V*I / V^2/R)
    if "v" in found and "r" in found and "i" not in found:
        ohm_res = solve_formula("ohms_law", "I", {"V": found["v"], "R": found["r"]})
        pow_res = solve_formula("power_vr", "P", {"V": found["v"], "R": found["r"]})
        i_str = _format_si(ohm_res["result"], "A")
        p_str = _format_si(pow_res["result"], "W")
        ohm_res["steps"].extend(
            [
                f"5. Formatted Current: `I = {i_str}`",
                f"6. Electrical Power (`P = V^2 / R`): `P = {pow_res['result']:.6g} W` (`{p_str}`)",
            ]
        )
        ohm_res["power_result"] = pow_res["result"]
        ohm_res["power_formatted"] = p_str
        if pow_res["citation"] != ohm_res["citation"]:
            ohm_res["citation"] = f"{ohm_res['citation']}; {pow_res['citation']}"
        return ohm_res

    if "v" in found and "i" in found and "power" in q_low:
        return solve_formula("power_vi", "P", {"V": found["v"], "I": found["i"]})
    if "i" in found and "r" in found and "v" not in found:
        return solve_formula("ohms_law", "V", {"I": found["i"], "R": found["r"]})
    if "v" in found and "i" in found and "r" not in found:
        return solve_formula("ohms_law", "R", {"V": found["v"], "I": found["i"]})
    if "p" in found and "v" in found and "i" not in found:
        return solve_formula("power_vi", "I", {"P": found["p"], "V": found["v"]})
    if "p" in found and "i" in found and "v" not in found:
        return solve_formula("power_vi", "V", {"P": found["p"], "I": found["i"]})
    return None
