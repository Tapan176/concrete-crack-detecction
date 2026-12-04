"""Elastic, gross-section beam estimates used as reference lines on the dashboard.

These ignore reinforcement and cracked-section behaviour. They are not a design
check and are not a substitute for measured strain.
"""
from __future__ import annotations

import math


def load_from_pressure(pressure_bar: float, ram_diameter_mm: float) -> float:
    """Hydraulic jack load in kN."""
    area_m2 = math.pi * (ram_diameter_mm / 1000.0) ** 2 / 4.0
    return pressure_bar * 1e5 * area_m2 / 1000.0


def lever_arm_mm(load_config: str, span_mm: float, shear_span_mm: float | None) -> float:
    """k such that the maximum moment is M = P * k (P = total applied load)."""
    if load_config == "three_point":
        return span_mm / 4.0
    a = shear_span_mm if shear_span_mm else span_mm / 3.0
    return a / 2.0


def section_modulus_mm3(width_mm: float, depth_mm: float) -> float:
    return width_mm * depth_mm**2 / 6.0


def beam_reference(test: dict) -> dict | None:
    b, d, span = test.get("width_mm"), test.get("depth_mm"), test.get("span_mm")
    if not (b and d and span):
        return None
    k = lever_arm_mm(test["load_config"], span, test.get("shear_span_mm"))
    z = section_modulus_mm3(b, d)
    ref = {
        "section_modulus_mm3": z,
        "lever_arm_mm": k,
        "stress_mpa_per_kn": 1000.0 * k / z,
    }
    fck = test.get("fck_mpa")
    if fck:
        fcr = 0.7 * math.sqrt(fck)  # IS 456:2000 cl. 6.2.2
        ref.update(
            rupture_modulus_mpa=fcr,
            cracking_moment_knm=fcr * z / 1e6,
            cracking_load_kn=fcr * z / k / 1000.0,
        )
    return ref


def stiffness_kn_per_mm(pairs: list[tuple[float, float]]) -> float | None:
    """Least-squares slope of load vs deflection up to 40 % of peak load.

    pairs are (deflection_mm, load_kn) in time order.
    """
    if len(pairs) < 3:
        return None
    peak_i = max(range(len(pairs)), key=lambda i: pairs[i][1])
    peak = pairs[peak_i][1]
    seg = [p for p in pairs[: peak_i + 1] if p[1] <= 0.4 * peak]
    if len(seg) < 3:
        return None
    mx = sum(d for d, _ in seg) / len(seg)
    my = sum(p for _, p in seg) / len(seg)
    sxx = sum((d - mx) ** 2 for d, _ in seg)
    if sxx <= 1e-9:
        return None
    return sum((d - mx) * (p - my) for d, p in seg) / sxx


def toughness_joule(pairs: list[tuple[float, float]]) -> float | None:
    """Area under the load-deflection curve (kN*mm == J)."""
    if len(pairs) < 2:
        return None
    return sum((pairs[i][0] - pairs[i - 1][0]) * (pairs[i][1] + pairs[i - 1][1]) / 2 for i in range(1, len(pairs)))
